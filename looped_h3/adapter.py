"""Looped-H3 v2.1 (`ModelsLab/MiniMax-H3-Looped`) Recurrent-Depth Adapter for MiniMax-H3.

Partitions MiniMax-H3's 50 DiT blocks into:
  - Prelude:     blocks [0, 22)   (runs 1x)
  - Looped Core: blocks [22, 38)  (runs R=3 times on high-noise planning steps 0..1 -> 82 effective layers!)
  - Coda:        blocks [38, 50)  (runs 1x)

Components (~45.4M params = 87 MB BF16):
  - `core_lora` (rank-16 on Q/K/V/Out + FFN across Core [22..38)) with per-pass learned scale `lora_pass_scale`
  - `recur_lora` (rank-8 on Q/K/V/Out across Core [22..38), active on recurrent passes r >= 1)
  - `ram_blocks` (rank-32 Residual Attention Modulation on all tokens) + `audio_ram_blocks` (rank-16 dedicated Audio RAM)
  - Video-Only Gated Exclusive Self-Attention (`xsa_gate_logits`, leaves audio & text tokens untouched)
  - In-Distribution Re-Entry AnchorMix (`reentry_mix_logits`) + RMS norm matching + per-channel damped write-back
"""
from __future__ import annotations

import json
import math
import pathlib
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


def _infer_linear_dims(mod: nn.Module) -> tuple[int, int]:
    if hasattr(mod, "in_features") and hasattr(mod, "out_features"):
        return int(mod.in_features), int(mod.out_features)
    base = getattr(mod, "base_layer", None)
    if base is not None and hasattr(base, "in_features") and hasattr(base, "out_features"):
        return int(base.in_features), int(base.out_features)
    w = getattr(mod, "weight", None)
    if w is not None and w.ndim == 2:
        return int(w.shape[1]), int(w.shape[0])
    raise RuntimeError(f"Cannot infer linear dimensions for module {type(mod).__name__}")


class LoRALinearResidual(nn.Module):
    """Zero-initialized low-rank residual branch (never mutates base weights)."""

    def __init__(self, in_features: int, out_features: int, rank: int = 16, alpha: float = 16.0) -> None:
        super().__init__()
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.lora_a = nn.Linear(in_features, self.rank, bias=False)
        self.lora_b = nn.Linear(self.rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)


class HookedLoRASuite(nn.Module):
    """Zero-copy BF16 LoRA suite hooked cleanly onto the Looped Core DiT blocks."""

    def __init__(
        self,
        transformer: nn.Module,
        *,
        rank: int = 16,
        alpha: float = 16.0,
        include_mlp: bool = True,
        block_indices: tuple[int, ...] | list[int],
    ) -> None:
        super().__init__()
        self.block_indices = tuple(int(i) for i in block_indices)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.include_mlp = bool(include_mlp)
        self._enabled = False
        self._scale_tensor: torch.Tensor | float = 0.0
        self._handles: list[Any] = []
        self.branches = nn.ModuleDict()
        self._target_modules: list[tuple[str, nn.Module]] = []

        for idx in self.block_indices:
            blk = transformer.transformer_blocks[idx]
            candidates: list[tuple[str, nn.Module]] = [
                (f"b{idx}_to_q", blk.attn.to_q),
                (f"b{idx}_to_k", blk.attn.to_k),
                (f"b{idx}_to_v", blk.attn.to_v),
                (f"b{idx}_to_out", blk.attn.to_out[0]),
            ]
            if self.include_mlp:
                candidates.extend(
                    [
                        (f"b{idx}_ff_proj", blk.ff.net[0].proj),
                        (f"b{idx}_ff_out", blk.ff.net[2]),
                    ]
                )
            for name, mod in candidates:
                in_f, out_f = _infer_linear_dims(mod)
                self.branches[name] = LoRALinearResidual(in_f, out_f, rank=rank, alpha=alpha)
                self._target_modules.append((name, mod))

    def set_runtime(self, *, enabled: bool | None = None, scale: torch.Tensor | float | None = None) -> None:
        if enabled is not None:
            self._enabled = bool(enabled)
        if scale is not None:
            self._scale_tensor = scale

    def attach(self) -> list[Any]:
        self.detach()
        for name, mod in self._target_modules:
            branch = self.branches[name]

            def _make_post(br: LoRALinearResidual):
                def _post(_module, args, output):
                    if not self._enabled:
                        return output
                    sc = self._scale_tensor
                    if not isinstance(sc, torch.Tensor) and float(sc) == 0.0:
                        return output
                    x = args[0]
                    dt = x.dtype
                    wa = br.lora_a.weight if br.lora_a.weight.dtype == dt else br.lora_a.weight.to(dt)
                    wb = br.lora_b.weight if br.lora_b.weight.dtype == dt else br.lora_b.weight.to(dt)
                    h = F.linear(x, wa)
                    if isinstance(sc, torch.Tensor):
                        h = h * (sc.to(device=x.device, dtype=dt) * br.scale)
                    else:
                        h = h * (br.scale * float(sc))
                    return output + F.linear(h, wb)

                return _post

            self._handles.append(mod.register_forward_hook(_make_post(branch)))
        return self._handles

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


class ResidualAttentionModBlock(nn.Module):
    """Zero-initialized Residual Attention Modulation (RAM) driven by normalized loop delta."""

    def __init__(self, d_model: int = 5376, rank: int = 32, max_loops: int = 4, eta: float = 0.5) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.rank = int(rank)
        self.max_loops = int(max_loops)
        self.eta = float(eta)
        self.down = nn.Linear(self.d_model, self.rank, bias=False)
        self.up = nn.Linear(self.rank, 2 * self.d_model, bias=False)
        self.loop_bias = nn.Parameter(torch.zeros(self.max_loops, self.rank))
        nn.init.normal_(self.down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden_states: torch.Tensor, delta_normed: torch.Tensor, loop_idx: int) -> torch.Tensor:
        r_clamped = min(max(0, int(loop_idx)), self.max_loops - 1)
        dt = hidden_states.dtype
        wd = self.down.weight if self.down.weight.dtype == dt else self.down.weight.to(dt)
        wu = self.up.weight if self.up.weight.dtype == dt else self.up.weight.to(dt)
        lb = self.loop_bias[r_clamped]
        if lb.dtype != dt:
            lb = lb.to(dt)
        u = F.silu(F.linear(delta_normed.to(dt), wd) + lb.view(1, 1, -1))
        gb = self.eta * torch.tanh(F.linear(u, wu))
        gamma, beta = gb.chunk(2, dim=-1)
        return hidden_states * (1.0 + gamma) + beta


def _apply_video_only_xsa(
    out: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    video_mask_4d: torch.Tensor,
) -> torch.Tensor:
    """Video-Only Gated Exclusive Self-Attention (audio & text tokens 100% untouched)."""
    v_norm2 = torch.sum(value * value, dim=-1, keepdim=True, dtype=torch.float32).clamp_min(1e-6)
    dot_ov = torch.sum(out * value, dim=-1, keepdim=True, dtype=torch.float32)
    coeff = (dot_ov / v_norm2).to(out.dtype) * gate.to(device=out.device, dtype=out.dtype) * video_mask_4d
    return out - coeff * value


@contextmanager
def _video_only_gated_xsa_context(
    *,
    enabled: bool,
    gate_holder: list[torch.Tensor | None],
    video_mask_4d: torch.Tensor | None,
):
    if not enabled or video_mask_4d is None:
        yield
        return

    from diffusers.models import attention_dispatch as df_attn_disp
    from diffusers.models.transformers import transformer_minimax_h3 as df_tmh3
    from lakonlab.models.architectures.diffusers import minimax_h3 as ll_mh3

    orig_d = df_attn_disp.dispatch_attention_fn
    orig_m = getattr(ll_mh3, "dispatch_attention_fn", None)
    orig_t = getattr(df_tmh3, "dispatch_attention_fn", None)

    def _gated_xsa_dispatch(query, key, value, *args, **kwargs):
        out = orig_d(query, key, value, *args, **kwargs)
        g = gate_holder[0]
        if g is not None and out.shape == value.shape and out.ndim == 4 and out.shape[1] == video_mask_4d.shape[1]:
            return _apply_video_only_xsa(out, value, g, video_mask_4d)
        return out

    df_attn_disp.dispatch_attention_fn = _gated_xsa_dispatch
    if orig_m is not None:
        ll_mh3.dispatch_attention_fn = _gated_xsa_dispatch
    if orig_t is not None:
        df_tmh3.dispatch_attention_fn = _gated_xsa_dispatch
    try:
        yield
    finally:
        df_attn_disp.dispatch_attention_fn = orig_d
        if orig_m is not None:
            ll_mh3.dispatch_attention_fn = orig_m
        if orig_t is not None:
            df_tmh3.dispatch_attention_fn = orig_t


class LoopedH3V2Adapter(nn.Module):
    """Looped-H3 v2.1 Recurrent-Depth Adapter (~45.4M params = 87 MB BF16)."""

    def __init__(
        self,
        transformer: nn.Module,
        *,
        core_start: int = 22,
        core_end: int = 38,
        lora_rank: int = 16,
        lora_alpha: float = 16.0,
        recur_lora_rank: int = 8,
        recur_lora_alpha: float = 8.0,
        ram_rank: int = 32,
        audio_ram_rank: int = 16,
        ram_eta: float = 0.5,
        max_loops: int = 4,
        init_alpha: float = 0.15,
        init_xsa_logit: float = -2.0,
        include_mlp: bool = True,
        enable_gated_xsa: bool = True,
        hybrid_head: bool = True,
        default_loops: int = 3,
    ) -> None:
        super().__init__()
        num_blocks = len(transformer.transformer_blocks)
        if not (0 <= core_start < core_end <= num_blocks):
            raise ValueError(f"Invalid core span [{core_start}, {core_end}) for {num_blocks} blocks")

        self.num_blocks = num_blocks
        self.core_start = int(core_start)
        self.core_end = int(core_end)
        self.d_model = int(getattr(transformer.config, "hidden_size", 5376) if hasattr(transformer, "config") else 5376)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.recur_lora_rank = int(recur_lora_rank)
        self.recur_lora_alpha = float(recur_lora_alpha)
        self.ram_rank = int(ram_rank)
        self.audio_ram_rank = int(audio_ram_rank)
        self.ram_eta = float(ram_eta)
        self.max_loops = int(max_loops)
        self.init_alpha = float(init_alpha)
        self.init_xsa_logit = float(init_xsa_logit)
        self.include_mlp = bool(include_mlp)
        self.enable_gated_xsa = bool(enable_gated_xsa)
        self.hybrid_head = bool(hybrid_head)
        self.default_loops = int(default_loops)

        core_indices = tuple(range(self.core_start, self.core_end))
        self.core_lora = HookedLoRASuite(
            transformer,
            rank=self.lora_rank,
            alpha=self.lora_alpha,
            include_mlp=self.include_mlp,
            block_indices=core_indices,
        )
        self.recur_lora = (
            HookedLoRASuite(
                transformer,
                rank=self.recur_lora_rank,
                alpha=self.recur_lora_alpha,
                include_mlp=False,
                block_indices=core_indices,
            )
            if self.recur_lora_rank > 0
            else None
        )
        self.ram_blocks = nn.ModuleDict(
            {
                str(idx): ResidualAttentionModBlock(
                    d_model=self.d_model, rank=self.ram_rank, max_loops=self.max_loops, eta=self.ram_eta
                )
                for idx in core_indices
            }
        )
        self.audio_ram_blocks = nn.ModuleDict(
            {
                str(idx): ResidualAttentionModBlock(
                    d_model=self.d_model, rank=self.audio_ram_rank, max_loops=self.max_loops, eta=self.ram_eta
                )
                for idx in core_indices
            }
        )

        self.reentry_mix_logits = nn.Parameter(torch.zeros(self.max_loops))
        raw_init = math.atanh(max(-0.95, min(0.95, self.init_alpha)))
        self.loop_out_alpha = nn.Parameter(torch.full((self.max_loops, self.d_model), raw_init))
        self.audio_out_alpha = nn.Parameter(torch.full((self.max_loops,), raw_init))
        self.lora_pass_scale = nn.Parameter(torch.ones(self.max_loops))
        self.recur_pass_scale = nn.Parameter(torch.ones(self.max_loops))
        self.xsa_gate_logits = nn.Parameter(torch.full((len(core_indices),), float(self.init_xsa_logit)))

        self._runtime: dict[str, Any] = {
            "enabled": False,
            "num_loops": 1,
            "lora_scale_mult": 1.0,
            "alpha_mult": 1.0,
            "guidance_scale": 0.0,
            "audio_guidance_scale": 0.0,
            "use_gated_xsa": True,
            "attached_transformer": None,
            "orig_forward": None,
            "cached_text_embeds": None,
            "cached_rotary_emb": None,
        }

    def config_dict(self) -> dict[str, Any]:
        return {
            "architecture": "LoopedH3V2Adapter",
            "version": "2.1",
            "num_blocks": self.num_blocks,
            "core_start": self.core_start,
            "core_end": self.core_end,
            "d_model": self.d_model,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "recur_lora_rank": self.recur_lora_rank,
            "recur_lora_alpha": self.recur_lora_alpha,
            "ram_rank": self.ram_rank,
            "audio_ram_rank": self.audio_ram_rank,
            "ram_eta": self.ram_eta,
            "max_loops": self.max_loops,
            "init_alpha": self.init_alpha,
            "init_xsa_logit": self.init_xsa_logit,
            "include_mlp": self.include_mlp,
            "enable_gated_xsa": self.enable_gated_xsa,
            "hybrid_head": self.hybrid_head,
            "default_loops": self.default_loops,
            "recommended_attn_schedule": "dense_early",
            "recommended_audio_tail": "s1_12step_kv",
            "recommended_f0_pin_when_locked": "early_blend",
            "num_parameters": sum(p.numel() for p in self.parameters()),
        }

    def set_runtime(
        self,
        *,
        enabled: bool | None = None,
        num_loops: int | None = None,
        lora_scale_mult: float | None = None,
        alpha_mult: float | None = None,
        guidance_scale: float | None = None,
        audio_guidance_scale: float | None = None,
        use_gated_xsa: bool | None = None,
        cached_text_embeds: torch.Tensor | None = None,
        cached_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        clear_step_caches: bool = False,
    ) -> None:
        if enabled is not None:
            self._runtime["enabled"] = bool(enabled)
        if num_loops is not None:
            self._runtime["num_loops"] = max(1, min(self.max_loops, int(num_loops)))
        if lora_scale_mult is not None:
            self._runtime["lora_scale_mult"] = float(lora_scale_mult)
        if alpha_mult is not None:
            self._runtime["alpha_mult"] = float(alpha_mult)
        if guidance_scale is not None:
            self._runtime["guidance_scale"] = float(guidance_scale)
        if audio_guidance_scale is not None:
            self._runtime["audio_guidance_scale"] = float(audio_guidance_scale)
        if use_gated_xsa is not None:
            self._runtime["use_gated_xsa"] = bool(use_gated_xsa)
        if clear_step_caches:
            self._runtime["cached_text_embeds"] = None
            self._runtime["cached_rotary_emb"] = None
        if cached_text_embeds is not None:
            self._runtime["cached_text_embeds"] = cached_text_embeds
        if cached_rotary_emb is not None:
            self._runtime["cached_rotary_emb"] = cached_rotary_emb

    def save_pretrained(self, save_dir: str | pathlib.Path, *, dtype: torch.dtype = torch.bfloat16) -> pathlib.Path:
        save_dir = pathlib.Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "looped_h3_config.json").write_text(json.dumps(self.config_dict(), indent=2), encoding="utf-8")
        sd = {k: v.detach().cpu().to(dtype).contiguous() for k, v in self.state_dict().items()}
        save_file(sd, str(save_dir / "looped_h3_adapter.safetensors"))
        return save_dir

    @classmethod
    def from_pretrained(
        cls,
        transformer: nn.Module,
        repo_or_dir: str | pathlib.Path,
        *,
        subfolder: str | None = None,
        token: str | None = None,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "LoopedH3V2Adapter":
        """Load adapter weights from a local directory or HuggingFace repo (`ModelsLab/MiniMax-H3-Looped`)."""
        p = pathlib.Path(repo_or_dir)
        cfg_path: pathlib.Path | None = None
        wt_path: pathlib.Path | None = None

        if p.exists():
            for cand in ([p / subfolder] if subfolder else [p, p / "looped_adapter"]):
                if (cand / "looped_h3_config.json").exists() and (cand / "looped_h3_adapter.safetensors").exists():
                    cfg_path = cand / "looped_h3_config.json"
                    wt_path = cand / "looped_h3_adapter.safetensors"
                    break
        if cfg_path is None or wt_path is None:
            from huggingface_hub import hf_hub_download

            prefixes = [f"{subfolder}/"] if subfolder else ["looped_adapter/", ""]
            last_exc: Exception | None = None
            for pref in prefixes:
                try:
                    cfg_path = pathlib.Path(
                        hf_hub_download(str(repo_or_dir), f"{pref}looped_h3_config.json", token=token)
                    )
                    wt_path = pathlib.Path(
                        hf_hub_download(str(repo_or_dir), f"{pref}looped_h3_adapter.safetensors", token=token)
                    )
                    break
                except Exception as exc:
                    last_exc = exc
            if cfg_path is None or wt_path is None:
                raise FileNotFoundError(
                    f"Could not find looped_h3_adapter.safetensors in {repo_or_dir!r}"
                ) from last_exc

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        mod = cls(
            transformer,
            core_start=cfg["core_start"],
            core_end=cfg["core_end"],
            lora_rank=cfg["lora_rank"],
            lora_alpha=cfg["lora_alpha"],
            recur_lora_rank=cfg.get("recur_lora_rank", 8),
            recur_lora_alpha=cfg.get("recur_lora_alpha", 8.0),
            ram_rank=cfg["ram_rank"],
            audio_ram_rank=cfg.get("audio_ram_rank", 16),
            ram_eta=cfg["ram_eta"],
            max_loops=cfg["max_loops"],
            init_alpha=cfg["init_alpha"],
            init_xsa_logit=cfg.get("init_xsa_logit", -2.0),
            include_mlp=cfg["include_mlp"],
            enable_gated_xsa=cfg.get("enable_gated_xsa", True),
            hybrid_head=cfg.get("hybrid_head", True),
            default_loops=cfg.get("default_loops", 3),
        ).to(device=device, dtype=dtype)
        sd = load_file(str(wt_path))
        mod.load_state_dict({k: v.to(device=device, dtype=dtype) for k, v in sd.items()}, strict=True)
        return mod

    def attach(self, transformer: nn.Module) -> None:
        self.detach()
        self._runtime["attached_transformer"] = transformer
        self._runtime["orig_forward"] = transformer.forward
        self.core_lora.attach()
        self.core_lora.set_runtime(enabled=False, scale=0.0)
        if self.recur_lora is not None:
            self.recur_lora.attach()
            self.recur_lora.set_runtime(enabled=False, scale=0.0)

        adapter = self

        def _looped_forward(
            hidden_states: torch.Tensor,
            audio_hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            timestep: torch.Tensor,
            timestep_indices: torch.Tensor,
            token_tags: torch.Tensor,
            position_ids: torch.Tensor,
            video_indices: torch.Tensor,
            audio_indices: torch.Tensor,
            text_indices: torch.Tensor,
            text_attention_kwargs: dict | None = None,
            attention_kwargs: dict | None = None,
            cache_mode: str | None = None,
            cache_config: dict | None = None,
            return_features: bool = False,
        ):
            rt = adapter._runtime
            if not rt["enabled"] or cache_mode is not None:
                adapter.core_lora.set_runtime(enabled=False, scale=0.0)
                if adapter.recur_lora is not None:
                    adapter.recur_lora.set_runtime(enabled=False, scale=0.0)
                return rt["orig_forward"](
                    hidden_states=hidden_states,
                    audio_hidden_states=audio_hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    timestep=timestep,
                    timestep_indices=timestep_indices,
                    token_tags=token_tags,
                    position_ids=position_ids,
                    video_indices=video_indices,
                    audio_indices=audio_indices,
                    text_indices=text_indices,
                    text_attention_kwargs=text_attention_kwargs,
                    attention_kwargs=attention_kwargs,
                    cache_mode=cache_mode,
                    cache_config=cache_config,
                    return_features=return_features,
                )

            return adapter._run_looped_transformer(
                transformer,
                hidden_states=hidden_states,
                audio_hidden_states=audio_hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                timestep=timestep,
                timestep_indices=timestep_indices,
                token_tags=token_tags,
                position_ids=position_ids,
                video_indices=video_indices,
                audio_indices=audio_indices,
                text_indices=text_indices,
                text_attention_kwargs=text_attention_kwargs,
                attention_kwargs=attention_kwargs,
            )

        transformer.forward = _looped_forward

    def detach(self) -> None:
        self.core_lora.detach()
        if self.recur_lora is not None:
            self.recur_lora.detach()
        tr_att = self._runtime.get("attached_transformer")
        orig_fwd = self._runtime.get("orig_forward")
        if tr_att is not None and orig_fwd is not None:
            tr_att.forward = orig_fwd
        self._runtime["attached_transformer"] = None
        self._runtime["orig_forward"] = None

    @torch.no_grad()
    def _run_looped_transformer(
        self,
        tr: nn.Module,
        *,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        text_attention_kwargs: dict | None,
        attention_kwargs: dict | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from diffusers.models.transformers.transformer_minimax_h3 import MINIMAX_H3_MODALITY_NUM

        rt = self._runtime
        num_loops = int(rt["num_loops"])
        lora_mult = float(rt["lora_scale_mult"])
        alpha_mult = float(rt["alpha_mult"])
        guidance_w = float(rt["guidance_scale"])
        aud_guidance_w = float(rt["audio_guidance_scale"])
        use_xsa = self.enable_gated_xsa and bool(rt["use_gated_xsa"])

        self.core_lora.set_runtime(enabled=False, scale=0.0)
        if self.recur_lora is not None:
            self.recur_lora.set_runtime(enabled=False, scale=0.0)

        sequence_length = int(position_ids.shape[0])
        rotary_emb = rt.get("cached_rotary_emb")
        if rotary_emb is None:
            rotary_emb = tr.rope(position_ids)
        text_embeds = rt.get("cached_text_embeds")
        if text_embeds is None:
            text_embeds = tr.token_refiner(
                tr.context_embedder(encoder_hidden_states), attention_kwargs=text_attention_kwargs
            )
        video_embeds = tr.proj_in(hidden_states)
        audio_embeds = tr.audio_proj_in(audio_hidden_states)

        h = text_embeds.new_zeros((text_embeds.shape[0], sequence_length, text_embeds.shape[-1]))
        h = h.index_copy(1, text_indices, text_embeds)
        h = h.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))
        h = h.index_copy(1, audio_indices, audio_embeds.to(text_embeds.dtype))
        del video_embeds, audio_embeds

        if getattr(tr.config, "adaln_rank", None) is None:
            temb = tr.time_embedder(tr.time_proj(timestep).type_as(h))
        else:
            temb = tr.time_embedder(timestep).type_as(h)
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags

        # 1. Prelude [0 .. core_start)
        for bi in range(0, self.core_start):
            h = tr.transformer_blocks[bi](h, temb, adaln_indices, rotary_emb, attention_kwargs)
        h_entry = h
        rms_entry = (
            torch.sum(h_entry * h_entry, dim=-1, keepdim=True, dtype=torch.float32)
            .div_(float(h_entry.shape[-1]))
            .add_(1e-6)
            .sqrt_()
        )

        video_mask_4d = None
        if use_xsa and num_loops >= 2:
            vm = torch.zeros(sequence_length, device=h_entry.device, dtype=h_entry.dtype)
            vm[video_indices] = 1.0
            video_mask_4d = vm.view(1, sequence_length, 1, 1)

        # 2. Looped Core [core_start .. core_end) x R
        h_loop_states: list[torch.Tensor] = []
        if lora_mult != 0.0:
            self.core_lora.set_runtime(enabled=True, scale=self.lora_pass_scale[0] * lora_mult)
        h_cur = h_entry
        for bi in range(self.core_start, self.core_end):
            h_cur = tr.transformer_blocks[bi](h_cur, temb, adaln_indices, rotary_emb, attention_kwargs)
        h_prev = h_entry
        h_loop_states.append(h_cur)

        outer_holder: list[torch.Tensor | None] = [None]
        with _video_only_gated_xsa_context(enabled=(use_xsa and num_loops >= 2), gate_holder=outer_holder, video_mask_4d=video_mask_4d):
            for r in range(1, num_loops):
                delta_prev = h_cur - h_prev
                delta_rms = (
                    torch.sum(delta_prev * delta_prev, dim=-1, keepdim=True, dtype=torch.float32)
                    .div_(float(delta_prev.shape[-1]))
                    .add_(1e-6)
                    .sqrt_()
                )
                delta_normed = delta_prev / delta_rms.to(delta_prev.dtype)

                mix_w = torch.sigmoid(self.reentry_mix_logits[r]).to(h_cur.dtype)
                h_in = h_entry + mix_w * (h_cur - h_entry)
                rms_in = (
                    torch.sum(h_in * h_in, dim=-1, keepdim=True, dtype=torch.float32)
                    .div_(float(h_in.shape[-1]))
                    .add_(1e-6)
                    .sqrt_()
                )
                h_in = h_in * (rms_entry / rms_in).to(h_entry.dtype)

                self.core_lora.set_runtime(
                    enabled=(lora_mult != 0.0), scale=(self.lora_pass_scale[r] * lora_mult if lora_mult != 0.0 else 0.0)
                )
                if self.recur_lora is not None:
                    self.recur_lora.set_runtime(
                        enabled=(lora_mult != 0.0),
                        scale=(self.recur_pass_scale[r] * lora_mult if lora_mult != 0.0 else 0.0),
                    )

                h_run = h_in
                for offset, bi in enumerate(range(self.core_start, self.core_end)):
                    h_run = self.ram_blocks[str(bi)](h_run, delta_normed, r)
                    aud_h = h_run.index_select(1, audio_indices)
                    aud_dn = delta_normed.index_select(1, audio_indices)
                    h_run = h_run.index_copy(1, audio_indices, self.audio_ram_blocks[str(bi)](aud_h, aud_dn, r))
                    outer_holder[0] = torch.sigmoid(self.xsa_gate_logits[offset]) if use_xsa else None
                    h_run = tr.transformer_blocks[bi](h_run, temb, adaln_indices, rotary_emb, attention_kwargs)
                outer_holder[0] = None

                delta_core = h_run - h_in
                alpha_v = (torch.tanh(self.loop_out_alpha[r]) * alpha_mult).view(1, 1, -1).to(h_cur.dtype)
                h_next = h_cur + alpha_v * delta_core
                alpha_a = (torch.tanh(self.audio_out_alpha[r]) * alpha_mult).to(h_cur.dtype)
                h_aud_next = h_cur.index_select(1, audio_indices) + alpha_a * delta_core.index_select(1, audio_indices)
                h_next = h_next.index_copy(1, audio_indices, h_aud_next)

                h_prev = h_cur
                h_cur = h_next
                h_loop_states.append(h_cur)

        self.core_lora.set_runtime(enabled=False, scale=0.0)
        if self.recur_lora is not None:
            self.recur_lora.set_runtime(enabled=False, scale=0.0)

        def _coda(hs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            hc = hs
            for bi in range(self.core_end, self.num_blocks):
                hc = tr.transformer_blocks[bi](hc, temb, adaln_indices, rotary_emb, attention_kwargs)
            norm_h = tr.norm_out(hc, temb, timestep_indices)
            return (
                tr.proj_out(norm_h.index_select(1, video_indices)),
                tr.audio_proj_out(norm_h.index_select(1, audio_indices)),
            )

        if guidance_w != 0.0 and num_loops >= 2:
            v1, a1 = _coda(h_loop_states[0])
            vr, ar = _coda(h_loop_states[-1])
            return (
                vr + guidance_w * (vr - v1),
                ar + aud_guidance_w * (ar - a1) if aud_guidance_w != 0.0 else ar,
            )
        return _coda(h_loop_states[-1])


# Backwards-compatible alias
LoopedH3Adapter = LoopedH3V2Adapter
