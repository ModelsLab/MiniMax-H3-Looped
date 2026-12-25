"""Per-step Attention Controller & Exclusive Self-Attention (XSA) for Looped-H3.

Key research findings implemented here:
  1. Dense-Early / Sol-Late Schedule (`["dense", "dense", "sol", "sol"]`):
     On 5s 768p clips (~40k tokens), sparse top-k Sol-Attn drops critical `<Picture 1..N>`
     and cross-frame reference tokens when Q/K projections are noisy on steps 0..1. Running
     exact dense SDPA on noisy planning steps 0..1 and Sol-Attn on crisp detail steps 2..3
     dramatically reduces perceptual drift and camera zoom while matching or beating runtime.
  2. Automatic Hardware Fallback:
     CuTe SM100 Sol-Attn requires NVIDIA Blackwell (compute capability >= 10.0). On H100,
     H200, A100, L40S, or consumer RTX GPUs, requests for `"sol"` or `"dense_early"`
     gracefully fall back to exact dense Flash/SDPA attention without crashing.
  3. Exclusive Self-Attention (`XSA`, arXiv:2603.09078) on recurrent passes (`r >= 1`):
     Optional 0-parameter self-value orthogonal projection `z_i = y_i - proj_{v_i}(y_i)`
     to suppress self-attention collapse during deeper recurrent refinement.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Sequence

import torch


def is_blackwell_cuda(device: torch.device | str | None = None) -> bool:
    """Return True if CUDA device has compute capability >= 10.0 (NVIDIA Blackwell SM100)."""
    if not torch.cuda.is_available():
        return False
    dev = torch.device(device) if device is not None else torch.device("cuda")
    try:
        major, _ = torch.cuda.get_device_capability(dev)
        return major >= 10
    except Exception:
        return False


class AttentionController:
    """Manages fast per-step switching between exact dense SDPA and LakonLab CuTe SM100 Sol-Attn."""

    def __init__(self, transformer: torch.nn.Module, *, allow_sol: bool | None = None) -> None:
        from lakonlab.models.architectures.diffusers.attention import (
            default_attention_backend,
            set_attention_backends,
        )

        self.transformer = transformer
        self._current_mode: str | None = None
        self._dense_backend = default_attention_backend("dense")
        self._short_backend = default_attention_backend("short")

        # Record clean dense processors first
        set_attention_backends(transformer, backend=self._dense_backend)
        self._dense_procs = [blk.attn.processor for blk in transformer.transformer_blocks]

        # Build Sol-Attn processors only when hardware & LakonLab support SM100 Sol-Attn
        use_sol = is_blackwell_cuda() if allow_sol is None else bool(allow_sol)
        self.sol_available = False
        self._sol_procs = None
        if use_sol:
            try:
                from lakonlab.models.architectures.diffusers.minimax_h3 import MiniMaxH3SolAttnProcessor

                self._sol_procs = [
                    blk.attn.processor if i < 2 else MiniMaxH3SolAttnProcessor()
                    for i, blk in enumerate(transformer.transformer_blocks)
                ]
                self.sol_available = True
            except Exception:
                self.sol_available = False
                self._sol_procs = None

    def set_mode(self, mode: str) -> str:
        """Switch transformer blocks between `'dense'` and `'sol'` (falls back to `'dense'` if SM100 unavailable)."""
        from lakonlab.models.architectures.diffusers.attention import set_attention_backends

        resolved = "sol" if (mode == "sol" and self.sol_available and self._sol_procs is not None) else "dense"
        if resolved == self._current_mode:
            return resolved

        tr = self.transformer
        if resolved == "sol":
            set_attention_backends(tr, backend=self._dense_backend)
            for i, blk in enumerate(tr.transformer_blocks):
                blk.attn.set_processor(self._sol_procs[i])
                if i >= 2:
                    blk.attn.set_attention_backend(self._short_backend)
        else:
            for i, blk in enumerate(tr.transformer_blocks):
                blk.attn.set_processor(self._dense_procs[i])
            set_attention_backends(tr, backend=self._dense_backend)

        self._current_mode = resolved
        return resolved

    def resolve_schedule(
        self,
        schedule: str | Sequence[str],
        num_steps: int,
        *,
        step_loops: Sequence[int] | None = None,
        use_xsa: bool = False,
    ) -> list[str]:
        """Resolve a named schedule (`'dense_early'`, `'dense'`, `'sol'`) or explicit per-step list."""
        if isinstance(schedule, str):
            s = schedule.lower().strip()
            if s == "dense_early":
                modes = ["dense" if k < min(2, num_steps) else "sol" for k in range(num_steps)]
            elif s == "dense":
                modes = ["dense"] * num_steps
            elif s == "sol":
                modes = ["sol"] * num_steps
            else:
                raise ValueError(f"Unknown attn_schedule={schedule!r}; expected 'dense_early', 'dense', or 'sol'")
        else:
            modes = list(schedule)
            if len(modes) != num_steps:
                raise ValueError(f"attn_schedule length {len(modes)} != num_steps {num_steps}")

        out: list[str] = []
        for k, m in enumerate(modes):
            # XSA intercepts dense dispatch_attention_fn (Sol-Attn fuses softmax in CuTe kernel)
            if use_xsa and step_loops is not None and int(step_loops[k]) >= 2:
                out.append("dense")
            elif m == "sol" and not self.sol_available:
                out.append("dense")
            else:
                out.append(m)
        return out


@contextmanager
def xsa_context(*, enabled: bool):
    """0-parameter Exclusive Self-Attention (XSA, arXiv:2603.09078) on dense attention dispatch:

        z_i = y_i - ((y_i^T v_i) / ||v_i||^2) * v_i

    Exact no-op when `enabled=False`.
    """
    if not enabled:
        yield
        return

    from diffusers.models import attention_dispatch as df_attn_disp
    from diffusers.models.transformers import transformer_minimax_h3 as df_tmh3
    from lakonlab.models.architectures.diffusers import minimax_h3 as ll_mh3

    orig_d = df_attn_disp.dispatch_attention_fn
    orig_m = getattr(ll_mh3, "dispatch_attention_fn", None)
    orig_t = getattr(df_tmh3, "dispatch_attention_fn", None)

    def _xsa_dispatch(query, key, value, *args, **kwargs):
        out = orig_d(query, key, value, *args, **kwargs)
        if out.shape == value.shape and out.ndim == 4:
            v_f = value.float()
            o_f = out.float()
            v_norm2 = v_f.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-6)
            proj = ((o_f * v_f).sum(dim=-1, keepdim=True) / v_norm2) * v_f
            out = (o_f - proj).to(out.dtype)
        return out

    df_attn_disp.dispatch_attention_fn = _xsa_dispatch
    if orig_m is not None:
        ll_mh3.dispatch_attention_fn = _xsa_dispatch
    if orig_t is not None:
        df_tmh3.dispatch_attention_fn = _xsa_dispatch
    try:
        yield
    finally:
        df_attn_disp.dispatch_attention_fn = orig_d
        if orig_m is not None:
            ll_mh3.dispatch_attention_fn = orig_m
        if orig_t is not None:
            df_tmh3.dispatch_attention_fn = orig_t
