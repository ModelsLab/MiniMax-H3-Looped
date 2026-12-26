"""High-level public inference pipeline for Looped-H3 v2.1 (`ModelsLab/MiniMax-H3-Looped`).

Hero configuration (default):
  - Single unified HuggingFace checkpoint: `LoopedH3Pipeline.from_pretrained("ModelsLab/MiniMax-H3-Looped")`
  - Phase 1 (Video + Macro Audio, 4 steps):
      * Steps 0-1 (sigma in [1.0, 0.90]): Native Singularity V3 + `LoopedH3V2Adapter` (`R=3`, Core [22..38),
        82 effective layers, Video-Only Gated XSA, Audio RAM, Dense cuDNN SDPA)
      * Steps 2-3 (sigma <= 0.667): Frozen crisp `pi-H3 1.5` (Sol-Attn, R=1)
      * Auto `Early-Blend F0-Pin` (`sigma=0.22` on step 3) when `lock_first_frame=True` (unpinned otherwise)
  - Phase 2 (Zero-Copy Video/Text KV-Cached Native Singularity Audio Tail):
      * Freezes finished clean video at `v_sigma=0.0`, rewinds ONLY audio to Step 1 (`a_sigma=0.692`, 0% pi-H3 audio)
      * Pass 0 caches frozen Video+Text `(K_vt, V_vt)` once in pre-allocated contiguous buffers
      * Passes 1..11 run ONLY the ~414 audio tokens writing in-place to the tail slice (eliminating 550x torch.cat!)
      * Delivers `-48 to -60 dB` studio silence floor (matching/beating 28-step Teacher) in ~4s overhead!
"""
from __future__ import annotations

import inspect
import pathlib
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

from .adapter import LoopedH3V2Adapter
from .attention import AttentionController
from .modeling_utils import (
    UNIFIED_HF_REPO,
    EmptyRefs,
    enable_tf32,
    ensure_unified_checkpoint,
    fix_vae_rmsnorm_dtype,
    load_singularity_v3_transformer_ref,
    patch_ref2va_t2v_and_vae,
    trim_text_encoder,
)

U_PIH3_4STEP: tuple[float, ...] = (1.0, 5.0 / 7.0, 3.0 / 7.0, 1.0 / 7.0, 0.0)


def shift_sigma(u: float, shift: float) -> float:
    """Bit-exact FP32 match to LakonLab `FlowEulerODEScheduler.set_timesteps` sigma shift."""
    t = torch.tensor(float(u), dtype=torch.float32)
    s = float(shift)
    return float(((s * t) / (1.0 + (s - 1.0) * t)).item())


def frames_to_u8(video_tensor: torch.Tensor) -> np.ndarray:
    v = video_tensor.detach().float().cpu()
    if v.ndim == 5:
        v = v[0]
    if v.shape[0] == 3 and v.shape[-1] != 3:
        v = v.permute(1, 2, 3, 0)
    elif v.shape[1] == 3 and v.shape[-1] != 3:
        v = v.permute(0, 2, 3, 1)
    if float(v.min()) < -0.05:
        v = (v + 1.0) * 0.5
    return np.round(v.clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)


def _audio_to_stereo_f32(audio_raw: Any) -> np.ndarray | None:
    if audio_raw is None:
        return None
    if isinstance(audio_raw, (list, tuple)):
        if not audio_raw:
            return None
        audio_raw = audio_raw[0]
    if isinstance(audio_raw, torch.Tensor):
        a = audio_raw.detach().float().cpu().numpy()
    else:
        a = np.asarray(audio_raw, dtype=np.float32)
    a = np.squeeze(a)
    if a.ndim == 1:
        a = np.stack([a, a], axis=-1)
    elif a.ndim == 2 and a.shape[0] == 2 and a.shape[1] != 2:
        a = a.T
    return np.clip(a.astype(np.float32, copy=False), -1.0, 1.0)


def encode_video_mp4(
    frames_u8: np.ndarray,
    out_mp4: str | pathlib.Path,
    *,
    audio_f32: np.ndarray | None = None,
    sampling_rate: int = 32000,
    fps: int = 24,
    crf: int = 18,
) -> pathlib.Path:
    """Encode uint8 RGB frames `[T, H, W, 3]` + optional stereo float32 audio into H.264 + AAC MP4."""
    out_mp4 = pathlib.Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    _, h, w, _ = frames_u8.shape
    tmp_wav: pathlib.Path | None = None
    try:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        ]
        if audio_f32 is not None and audio_f32.shape[0] > 0:
            tmp_wav = out_mp4.with_suffix(".tmp.wav")
            sf.write(str(tmp_wav), audio_f32, int(sampling_rate), subtype="PCM_16")
            cmd += ["-i", str(tmp_wav)]
        cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", str(crf), "-pix_fmt", "yuv420p"]
        if tmp_wav is not None:
            cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd += ["-movflags", "+faststart", str(out_mp4)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        proc.stdin.write(np.ascontiguousarray(frames_u8).tobytes())
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc} while writing {out_mp4}")
    finally:
        if tmp_wav is not None:
            tmp_wav.unlink(missing_ok=True)
    return out_mp4


def _slice_rotary(rotary_emb: tuple[torch.Tensor, torch.Tensor], idx: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = rotary_emb
    dim_s = 0 if cos.shape[0] == seq_len else 1
    return (cos.index_select(dim_s, idx), sin.index_select(dim_s, idx))


def _project_qkv(attn, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if getattr(attn, "fused_projections", False):
        q, k, v = attn.to_qkv(hidden_states).chunk(3, dim=-1)
    else:
        q = attn.to_q(hidden_states)
        k = attn.to_k(hidden_states)
        v = attn.to_v(hidden_states)
    q = attn.norm_q(q.unflatten(-1, (attn.heads, -1)))
    k = attn.norm_k(k.unflatten(-1, (attn.heads, -1)))
    v = v.unflatten(-1, (attn.heads, -1))
    return q, k, v


@torch.no_grad()
def _fill_vt_kv_cache_and_step(
    tr,
    *,
    lat_in: torch.Tensor,
    aud_in: torch.Tensor,
    text_embeds: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    uniq_t: torch.Tensor,
    t_idx: torch.Tensor,
    token_tags: torch.Tensor,
    video_indices: torch.Tensor,
    audio_indices: torch.Tensor,
    text_indices: torch.Tensor,
    non_audio_indices: torch.Tensor,
    nca: int,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], tuple[torch.Tensor, torch.Tensor], int]:
    """Run Pass 0 at `v_sigma=0.0` and pre-allocate `[1, H, N_vt + N_a, D]` zero-copy KV buffers!"""
    from diffusers.models.transformers.transformer_minimax_h3 import MINIMAX_H3_MODALITY_NUM, _apply_rotary_emb

    seq_len = int(non_audio_indices.numel() + audio_indices.numel())
    n_vt = int(non_audio_indices.numel())
    rotary_aud = _slice_rotary(rotary_emb, audio_indices, seq_len)

    video_embeds = tr.proj_in(lat_in)
    audio_embeds = tr.audio_proj_in(aud_in)
    h = text_embeds.new_zeros((text_embeds.shape[0], seq_len, text_embeds.shape[-1]))
    h = h.index_copy(1, text_indices, text_embeds)
    h = h.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))
    h = h.index_copy(1, audio_indices, audio_embeds.to(text_embeds.dtype))
    del video_embeds, audio_embeds

    timestep = 1.0 - uniq_t
    if getattr(tr.config, "adaln_rank", None) is None:
        temb = tr.time_embedder(tr.time_proj(timestep).type_as(h))
    else:
        temb = tr.time_embedder(timestep).type_as(h)
    adaln_indices = t_idx * MINIMAX_H3_MODALITY_NUM + token_tags

    kv_bufs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for block in tr.transformer_blocks:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(temb)
        norm_h = block.norm1(h) * (1 + scale_msa[adaln_indices]) + shift_msa[adaln_indices]

        attn = block.attn
        q, k, v = _project_qkv(attn, norm_h)
        q = _apply_rotary_emb(q, *rotary_emb)
        k = _apply_rotary_emb(k, *rotary_emb)

        # Pre-allocate BHSD buffer `[1, H, N_vt + N_a, D]` so audio steps write only the ~414 tail tokens!
        k_vt_bhsd = k.index_select(1, non_audio_indices).transpose(1, 2)
        v_vt_bhsd = v.index_select(1, non_audio_indices).transpose(1, 2)
        k_buf = k.new_empty((k.shape[0], k.shape[2], seq_len, k.shape[3]))
        v_buf = v.new_empty((v.shape[0], v.shape[2], seq_len, v.shape[3]))
        k_buf[:, :, :n_vt, :] = k_vt_bhsd
        v_buf[:, :, :n_vt, :] = v_vt_bhsd
        kv_bufs.append((k_buf, v_buf))

        attn_out = (
            F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            .transpose(1, 2)
            .flatten(2, 3)
            .type_as(q)
        )
        attn_out = attn.to_out[1](attn.to_out[0](attn_out))
        h = h + gate_msa[adaln_indices] * attn_out

        norm_h2 = block.norm2(h) * (1 + scale_mlp[adaln_indices]) + shift_mlp[adaln_indices]
        h = h + gate_mlp[adaln_indices] * block.ff(norm_h2)

    norm_out = tr.norm_out(h, temb, t_idx)
    a_out = tr.audio_proj_out(norm_out.index_select(1, audio_indices))
    return a_out[0, nca:].float(), kv_bufs, rotary_aud, n_vt


@torch.no_grad()
def _audio_only_kv_step(
    tr,
    *,
    aud_in: torch.Tensor,
    a_cur: float,
    nca: int,
    token_tags_a: torch.Tensor,
    kv_bufs: list[tuple[torch.Tensor, torch.Tensor]],
    n_vt: int,
    rotary_aud: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Zero-copy Audio-Only DiT step (~414 tokens writing in-place to `kv_buf[:, :, n_vt:, :]`)."""
    from diffusers.models.transformers.transformer_minimax_h3 import MINIMAX_H3_MODALITY_NUM, _apply_rotary_emb

    device = aud_in.device
    h_a = tr.audio_proj_in(aud_in).to(torch.bfloat16)
    s_a = h_a.shape[1]

    if nca > 0:
        uniq_t = torch.tensor([0.0, float(a_cur)], device=device, dtype=torch.float32)
        t_idx_a = torch.cat(
            [torch.zeros(nca, device=device, dtype=torch.long), torch.ones(s_a - nca, device=device, dtype=torch.long)]
        )
    else:
        uniq_t = torch.tensor([float(a_cur)], device=device, dtype=torch.float32)
        t_idx_a = torch.zeros(s_a, device=device, dtype=torch.long)

    timestep = 1.0 - uniq_t
    if getattr(tr.config, "adaln_rank", None) is None:
        temb = tr.time_embedder(tr.time_proj(timestep).type_as(h_a))
    else:
        temb = tr.time_embedder(timestep).type_as(h_a)
    adaln_indices_a = t_idx_a * MINIMAX_H3_MODALITY_NUM + token_tags_a

    for bi, block in enumerate(tr.transformer_blocks):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(temb)
        norm_a = block.norm1(h_a) * (1 + scale_msa[adaln_indices_a]) + shift_msa[adaln_indices_a]

        attn = block.attn
        q_a, k_a, v_a = _project_qkv(attn, norm_a)
        q_a = _apply_rotary_emb(q_a, *rotary_aud)
        k_a = _apply_rotary_emb(k_a, *rotary_aud)

        k_buf, v_buf = kv_bufs[bi]
        k_buf[:, :, n_vt:, :] = k_a.transpose(1, 2)
        v_buf[:, :, n_vt:, :] = v_a.transpose(1, 2)

        attn_out = (
            F.scaled_dot_product_attention(q_a.transpose(1, 2), k_buf, v_buf)
            .transpose(1, 2)
            .flatten(2, 3)
            .type_as(q_a)
        )
        attn_out = attn.to_out[1](attn.to_out[0](attn_out))
        h_a = h_a + gate_msa[adaln_indices_a] * attn_out

        norm_a2 = block.norm2(h_a) * (1 + scale_mlp[adaln_indices_a]) + shift_mlp[adaln_indices_a]
        h_a = h_a + gate_mlp[adaln_indices_a] * block.ff(norm_a2)

    norm_out_a = tr.norm_out(h_a, temb, t_idx_a)
    return tr.audio_proj_out(norm_out_a)[0, nca:].float()


@dataclass
class LoopedH3Output:
    """Container returned by `LoopedH3Pipeline.__call__`."""

    frames_u8: np.ndarray
    audio_f32: np.ndarray | None
    sampling_rate: int
    gen_seconds: float
    denoise_seconds: float
    audio_tail_seconds: float
    attn_schedule_resolved: list[str]
    loops_per_step: list[int]
    f0_pin_resolved: str

    def save_mp4(self, out_path: str | pathlib.Path, *, fps: int = 24, crf: int = 18) -> pathlib.Path:
        return encode_video_mp4(
            self.frames_u8,
            out_path,
            audio_f32=self.audio_f32,
            sampling_rate=self.sampling_rate,
            fps=fps,
            crf=crf,
        )


class LoopedH3Pipeline:
    """Standalone single-checkpoint inference pipeline for `ModelsLab/MiniMax-H3-Looped` (v2.1 Hero)."""

    def __init__(
        self,
        pipe: Any,
        adapter: LoopedH3V2Adapter | None,
        attn_controller: AttentionController,
        non_lora_base: dict[str, torch.Tensor],
        non_lora_pih3: dict[str, torch.Tensor],
    ) -> None:
        self.pipe = pipe
        self.adapter = adapter
        self.attn_controller = attn_controller
        self._non_lora_base = non_lora_base
        self._non_lora_pih3 = non_lora_pih3
        self._pih3_enabled: bool | None = None

    @classmethod
    def from_pretrained(
        cls,
        repo_id_or_dir: str | pathlib.Path = UNIFIED_HF_REPO,
        *,
        local_dir: str | pathlib.Path | None = None,
        device: str = "cuda",
        allow_sol_attn: bool | None = None,
        token: str | None = None,
        load_looped_adapter: bool = True,
    ) -> "LoopedH3Pipeline":
        """Load the full unified `ModelsLab/MiniMax-H3-Looped` single-repo checkpoint onto GPU."""
        from diffusers import ComponentsManager
        from lakonlab.models.architectures.diffusers.pretrained import AutoencoderKLMiniMaxH3
        from lakonlab.models.diffusions.schedulers import FlowEulerODEScheduler
        from lakonlab.pipelines.pipeline_minimax_h3 import MiniMaxH3BlocksMod
        from lakonlab.pipelines.utils import load_lakonlab_adapter

        enable_tf32()
        paths = ensure_unified_checkpoint(repo_id_or_dir, local_dir=local_dir, token=token)
        model_dir = paths["model_dir"]
        sing_file = paths["singularity_file"]
        aligned_dir = paths["aligned_pih3_dir"]
        adapter_dir = paths["looped_adapter_dir"]

        manager = ComponentsManager()
        pipe = MiniMaxH3BlocksMod().init_pipeline(str(model_dir), components_manager=manager)
        vae_spec = pipe.get_component_spec("vae")
        vae_spec.type_hint = AutoencoderKLMiniMaxH3
        pipe.update_components(vae=vae_spec.load(dtype=torch.float16, local_files_only=True))
        pipe.load_components(
            names=["text_encoder", "tokenizer", "processor", "audio_vae"],
            dtype=torch.bfloat16,
            trust_remote_code=True,
            local_files_only=True,
        )
        tr_ref = load_singularity_v3_transformer_ref(model_dir, sing_file, device=device, dtype=torch.bfloat16)
        pipe.update_components(transformer_ref=tr_ref)
        trim_text_encoder(pipe.text_encoder)

        # Snapshot base vs pi-H3 non-LoRA keys so Native Singularity <-> pi-H3 1.5 toggles in <1ms
        aligned_st = aligned_dir / "diffusion_pytorch_model.safetensors"
        with safe_open(str(aligned_st), framework="pt", device="cpu") as sf_handle:
            non_lora_keys = [k.removeprefix("transformer_ref.") for k in sf_handle.keys() if "lora" not in k]
        base_sd = pipe.transformer_ref.state_dict()
        base_snap = {}
        for k in non_lora_keys:
            src_k = k if k in base_sd else (k.replace(".linear.bias", ".folded_bias") if k.endswith(".linear.bias") else k)
            if src_k in base_sd:
                base_snap[k] = base_sd[src_k].detach().to(device=device).clone()

        load_lakonlab_adapter(pipe, str(aligned_dir), target_module_name="transformer_ref", local_files_only=True)
        pipe.transformer_ref.requires_grad_(False).to(device)
        pih3_sd = pipe.transformer_ref.state_dict()
        non_lora_base = {k: v for k, v in base_snap.items() if k in pih3_sd}
        non_lora_pih3 = {k: pih3_sd[k].detach().clone() for k in non_lora_base}

        pipe.update_components(
            scheduler=FlowEulerODEScheduler(num_train_timesteps=1, shift=12.0, max_raw_t=1.0, final_step_size_scale=0.5),
            audio_scheduler=FlowEulerODEScheduler(num_train_timesteps=1, shift=3.0, max_raw_t=1.0, final_step_size_scale=0.5),
        )
        pipe.text_encoder.requires_grad_(False).to(device)
        pipe.vae.to(device)
        pipe.audio_vae.to(device)
        pipe.to(device)
        pipe.register_to_config(reference_image_short_edge=768)
        fix_vae_rmsnorm_dtype(pipe.vae)
        patch_ref2va_t2v_and_vae()

        attn_controller = AttentionController(pipe.transformer_ref, allow_sol=allow_sol_attn)

        adapter = None
        if load_looped_adapter:
            adapter = LoopedH3V2Adapter.from_pretrained(
                pipe.transformer_ref, adapter_dir, device=device, dtype=torch.bfloat16
            )
            adapter.eval()
            adapter.attach(pipe.transformer_ref)

        inst = cls(pipe, adapter, attn_controller, non_lora_base, non_lora_pih3)
        inst._set_pih3_mode(True)
        return inst

    def _set_pih3_mode(self, enabled: bool) -> None:
        if self._pih3_enabled is enabled:
            return
        tr = self.pipe.transformer_ref
        src = self._non_lora_pih3 if enabled else self._non_lora_base
        sd = tr.state_dict()
        with torch.no_grad():
            for k, t in src.items():
                sd[k].copy_(t)
        if enabled:
            tr.enable_adapters()
        else:
            tr.disable_adapters()
        self._pih3_enabled = enabled

    @torch.no_grad()
    def _encode_still_f0_rows(self, still_path: str | pathlib.Path, height: int, width: int) -> torch.Tensor:
        from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents
        from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition

        dev = self.pipe._execution_device
        im = Image.open(still_path).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        ref_u8 = np.asarray(im, dtype=np.uint8)
        pixels = torch.from_numpy(ref_u8.copy()).to(device=dev).permute(2, 0, 1)[None, :, None]
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
            z_norm = encode_vae_condition(
                self.pipe.vae,
                pixels,
                self.pipe.pixel_mean,
                self.pipe.pixel_std,
                encode_seed=int(getattr(self.pipe, "keyframe_encode_seed", 42)),
            )
        rows = patchify_video_latents(z_norm.to(device=dev, dtype=torch.float32), self.pipe.patch_size)
        return (rows[0] if rows.ndim == 3 else rows).detach().float()

    @torch.no_grad()
    def __call__(
        self,
        prompt: str,
        *,
        still_image: str | pathlib.Path | None = None,
        extra_references: Sequence[str | pathlib.Path] = (),
        height: int = 768,
        width: int = 1344,
        num_frames: int = 124,
        seed: int = 42,
        loops: int | None = None,
        lock_first_frame: bool = False,
        f0_pin: str = "auto",  # "auto" | "early_blend" | "hard" | "none"
        early_blend_sigma: float = 0.22,
        audio_tail: str = "s1_12step_kv",  # "s1_12step_kv" | "none"
        audio_tail_steps: int = 12,
        attn_schedule: str | Sequence[str] = "dense_early",
        guidance_scale: float = 0.0,
        audio_guidance_scale: float = 0.0,
        disable_looped_adapter: bool = False,
        grain_stabilize: bool = True,
        grain_strength: float = 0.85,
    ) -> LoopedH3Output:
        """Generate synchronized 24 fps video + studio-clean 32 kHz stereo audio with Looped-H3 v2.1 Hero."""
        from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference
        from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep
        from lakonlab.pipelines import pipeline_minimax_h3 as lmh3
        from torch.nn.attention import SDPBackend, sdpa_kernel

        u_schedule = list(U_PIH3_4STEP)
        n_steps = len(u_schedule) - 1

        use_adapter = (self.adapter is not None) and (not disable_looped_adapter)
        r_budget = int(loops if loops is not None else (self.adapter.default_loops if use_adapter else 1))

        # Auto-route Early-Blend F0-Pin ONLY when lock_first_frame=True (or explicit f0_pin)
        if f0_pin == "auto":
            resolved_f0_pin = "early_blend" if (lock_first_frame and still_image is not None) else "none"
        else:
            resolved_f0_pin = f0_pin

        pih3_flags = [False, False, True, True] if use_adapter else [True, True, True, True]
        step_loops = [r_budget, r_budget, 1, 1] if use_adapter else [1, 1, 1, 1]
        step_lora_mults = [1.0, 1.0, 0.0, 0.0] if use_adapter else [0.0, 0.0, 0.0, 0.0]
        resolved_attn = self.attn_controller.resolve_schedule(
            attn_schedule, n_steps, step_loops=step_loops, use_xsa=use_adapter
        )

        image_paths: list[pathlib.Path] = []
        full_prompt = prompt
        if still_image is not None:
            image_paths.append(pathlib.Path(still_image))
            if "<Picture 1>" not in full_prompt:
                full_prompt = f"<Picture 1> is the first frame of [Shot 1]. {full_prompt}"
        image_paths.extend(pathlib.Path(p) for p in extra_references)

        z_still_f0 = None
        if resolved_f0_pin in ("hard", "early_blend") and still_image is not None:
            z_still_f0 = self._encode_still_f0_rows(still_image, height, width)

        refs = [MiniMaxH3ImageReference.from_file(str(p)) for p in image_paths] if image_paths else EmptyRefs()
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        captured: dict[str, Any] = {"denoise_s": 0.0, "audio_tail_s": 0.0}
        orig_loop_call = lmh3.MiniMaxH3Ref2VADenoiseStepMod.__call__
        owner = self

        def _custom_denoise_loop(step_self, components, state):
            t_den0 = time.perf_counter()
            device = components._execution_device
            block_state = step_self.get_block_state(state)
            tr = getattr(components, "transformer_ref")
            latents = block_state.latents
            audio_latents = block_state.audio_latents
            ncv = int(getattr(block_state, "num_condition_video_rows", None) or state.get("num_condition_video_rows") or 0)
            nca = int(getattr(block_state, "num_condition_audio_rows", None) or state.get("num_condition_audio_rows") or 0)
            prompt_embeds = block_state.prompt_embeds
            video_indices = state.get("video_indices").to(device)
            audio_indices = state.get("audio_indices").to(device)
            text_indices = state.get("text_indices").to(device)
            text_len = int(text_indices.numel())
            kf_aug = float(components.keyframe_noise_aug)
            base_attn_kwargs = dict(getattr(block_state, "attention_kwargs", None) or {})

            _, ph, pw = components.patch_size
            rpf = (int(state.get("latent_height")) // ph) * (int(state.get("latent_width")) // pw)

            fwd_ref = owner.adapter._runtime.get("orig_forward") if owner.adapter is not None else None
            sig_params = inspect.signature(fwd_ref or type(tr).forward).parameters
            dif = getattr(block_state, "denoiser_input_fields", None) or {}
            layout_kwargs = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in dif.items() if k in sig_params
            }
            for k in ("video_indices", "audio_indices", "text_indices", "token_tags", "position_ids"):
                if k in sig_params and k not in layout_kwargs:
                    val = state.get(k)
                    if val is not None:
                        layout_kwargs[k] = val.to(device) if isinstance(val, torch.Tensor) else val

            cond_v = latents[:ncv].detach().float()
            cur_v = latents[ncv:].detach().float().clone()
            cond_a = audio_latents[:nca].detach().float()
            cur_a = audio_latents[nca:].detach().float().clone()

            eps_f0 = cur_v[:rpf].clone()
            has_pin = (z_still_f0 is not None) and (resolved_f0_pin in ("hard", "early_blend"))
            z_f0_dev = z_still_f0.to(device) if has_pin else None
            if has_pin:
                cur_v[:rpf] = 0.999 * z_f0_dev + 0.001 * eps_f0

            base_sol_prefix = int(prompt_embeds.shape[1] + ncv + cond_a.shape[0] + cur_a.shape[0])
            v_f0_rows = video_indices[ncv : ncv + rpf].to(device)

            # Precompute Native Singularity RoPE + refined text embeds ONCE (reused across Steps 0-1 + KV Audio Tail!)
            owner._set_pih3_mode(False)
            rotary_cached = tr.rope(layout_kwargs["position_ids"])
            text_embeds_native = tr.token_refiner(
                tr.context_embedder(prompt_embeds.to(torch.bfloat16)), attention_kwargs=None
            )

            last_out = None
            a_after_step1 = None

            with sdpa_kernel(
                [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION],
                set_priority=True,
            ):
                for k in range(n_steps):
                    u_cur, u_nxt = float(u_schedule[k]), float(u_schedule[k + 1])
                    v_cur, v_nxt = shift_sigma(u_cur, 12.0), shift_sigma(u_nxt, 12.0)
                    a_cur, a_nxt = shift_sigma(u_cur, 3.0), shift_sigma(u_nxt, 3.0)

                    owner.attn_controller.set_mode(resolved_attn[k])
                    owner._set_pih3_mode(bool(pih3_flags[k]))

                    if owner.adapter is not None:
                        n_loops_k = int(step_loops[k])
                        lm_k = float(step_lora_mults[k])
                        active_k = use_adapter and ((n_loops_k >= 2) or (lm_k != 0.0))
                        owner.adapter.set_runtime(
                            enabled=active_k,
                            num_loops=max(1, n_loops_k),
                            lora_scale_mult=lm_k,
                            alpha_mult=1.0,
                            guidance_scale=float(guidance_scale) if active_k else 0.0,
                            audio_guidance_scale=float(audio_guidance_scale) if active_k else 0.0,
                            use_gated_xsa=(active_k and n_loops_k >= 2),
                            cached_text_embeds=text_embeds_native if (active_k and not pih3_flags[k]) else None,
                            cached_rotary_emb=rotary_cached if active_k else None,
                        )

                    uniq_t, t_idx = MiniMaxH3SetTimestepsStep.build_row_timesteps(
                        video_indices, audio_indices, ncv, nca, text_len, v_cur, a_cur, min(v_cur, 1.0 - kf_aug), 0.0
                    )
                    uniq_t, t_idx = uniq_t.to(device), t_idx.to(device)

                    f0_pinned_this_step = False
                    f0_custom_dt: float | None = None
                    if has_pin:
                        if resolved_f0_pin == "hard" or (resolved_f0_pin == "early_blend" and k < 3):
                            f0_pinned_this_step = True
                        elif resolved_f0_pin == "early_blend" and k == 3:
                            sb = float(early_blend_sigma)
                            cur_v[:rpf] = (1.0 - sb) * z_f0_dev + sb * eps_f0
                            row_t = uniq_t[t_idx].clone()
                            row_t[v_f0_rows] = sb
                            uniq_t, t_idx = torch.unique(row_t, sorted=True, return_inverse=True)
                            f0_custom_dt = sb

                    if f0_pinned_this_step:
                        row_t = uniq_t[t_idx].clone()
                        row_t[v_f0_rows] = min(v_cur, 0.001)
                        uniq_t, t_idx = torch.unique(row_t, sorted=True, return_inverse=True)

                    sol_prefix = torch.tensor(base_sol_prefix + (rpf if f0_pinned_this_step else 0), device="cpu")
                    lat_in = torch.cat([cond_v, cur_v], dim=0)[None].to(torch.bfloat16)
                    aud_in = torch.cat([cond_a, cur_a], dim=0)[None].to(torch.bfloat16)
                    out = tr(
                        hidden_states=lat_in,
                        audio_hidden_states=aud_in,
                        encoder_hidden_states=prompt_embeds.to(torch.bfloat16),
                        timestep=1.0 - uniq_t,
                        timestep_indices=t_idx,
                        text_attention_kwargs=None,
                        attention_kwargs=dict(base_attn_kwargs, sol_prefix=sol_prefix),
                        return_features=False,
                        **layout_kwargs,
                    )
                    last_out = out
                    v_pred = out[0][0, ncv:].float()
                    a_pred = out[1][0, nca:].float()
                    dv = (v_cur - v_nxt) * v_pred
                    da = (a_cur - a_nxt) * a_pred
                    if f0_pinned_this_step:
                        dv[:rpf] = 0.0
                    elif f0_custom_dt is not None:
                        dv[:rpf] = float(f0_custom_dt) * v_pred[:rpf]
                    cur_v = cur_v + dv
                    cur_a = cur_a + da
                    if k == 1:
                        a_after_step1 = cur_a.clone()

                if owner.adapter is not None:
                    owner.adapter.set_runtime(enabled=False, num_loops=1, lora_scale_mult=0.0, clear_step_caches=True)

                # Phase 2: Video/Text KV-Cached Native Singularity Audio Tail (v2.1!)
                t_a0 = time.perf_counter()
                if audio_tail == "s1_12step_kv" and a_after_step1 is not None and not disable_looped_adapter:
                    owner._set_pih3_mode(False)
                    cur_a = a_after_step1.clone()
                    n_at = max(4, int(audio_tail_steps))
                    u_start = 3.0 / 7.0
                    a_sigmas = [shift_sigma(u_start * float(n_at - i) / float(n_at), 3.0) for i in range(n_at + 1)]
                    lat_clean = torch.cat([cond_v, cur_v], dim=0)[None].to(torch.bfloat16)
                    seq_len = int(layout_kwargs["position_ids"].shape[0])
                    mask_vt = torch.ones(seq_len, device=device, dtype=torch.bool)
                    mask_vt[audio_indices] = False
                    non_audio_indices = torch.nonzero(mask_vt, as_tuple=False).squeeze(-1)
                    token_tags_a = layout_kwargs["token_tags"].index_select(0, audio_indices)

                    a0, a1 = a_sigmas[0], a_sigmas[1]
                    uniq_t0, t_idx0 = MiniMaxH3SetTimestepsStep.build_row_timesteps(
                        video_indices, audio_indices, ncv, nca, text_len, 0.0, a0, 0.0, 0.0
                    )
                    uniq_t0, t_idx0 = uniq_t0.to(device), t_idx0.to(device)
                    aud_in0 = torch.cat([cond_a, cur_a], dim=0)[None].to(torch.bfloat16)
                    a_pred0, kv_bufs, rotary_aud, n_vt = _fill_vt_kv_cache_and_step(
                        tr,
                        lat_in=lat_clean,
                        aud_in=aud_in0,
                        text_embeds=text_embeds_native,
                        rotary_emb=rotary_cached,
                        uniq_t=uniq_t0,
                        t_idx=t_idx0,
                        token_tags=layout_kwargs["token_tags"],
                        video_indices=video_indices,
                        audio_indices=audio_indices,
                        text_indices=text_indices,
                        non_audio_indices=non_audio_indices,
                        nca=nca,
                    )
                    cur_a = cur_a + (a0 - a1) * a_pred0
                    for si in range(1, len(a_sigmas) - 1):
                        ac, an = a_sigmas[si], a_sigmas[si + 1]
                        aud_in_s = torch.cat([cond_a, cur_a], dim=0)[None].to(torch.bfloat16)
                        a_pred_s = _audio_only_kv_step(
                            tr,
                            aud_in=aud_in_s,
                            a_cur=ac,
                            nca=nca,
                            token_tags_a=token_tags_a,
                            kv_bufs=kv_bufs,
                            n_vt=n_vt,
                            rotary_aud=rotary_aud,
                        )
                        cur_a = cur_a + (ac - an) * a_pred_s
                    del kv_bufs
                captured["audio_tail_s"] = round(time.perf_counter() - t_a0, 3)

            latents[ncv:] = cur_v.to(latents.dtype)
            audio_latents[nca:] = cur_a.to(audio_latents.dtype)
            block_state.latents = latents
            block_state.audio_latents = audio_latents
            block_state.noise_pred = (-last_out[0]) if last_out is not None else None
            block_state.audio_noise_pred = (-last_out[1]) if last_out is not None else None
            block_state.features = None
            block_state.dwd_head = None
            step_self.set_block_state(state, block_state)
            captured["denoise_s"] = round(time.perf_counter() - t_den0, 3)
            return components, state

        lmh3.MiniMaxH3Ref2VADenoiseStepMod.__call__ = _custom_denoise_loop
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            out = self.pipe(
                prompt=full_prompt,
                references=refs,
                height=height,
                width=width,
                num_frames=num_frames,
                num_inference_steps=n_steps,
                generator=gen,
                output_type="pt",
                output=["videos", "audio", "sampling_rate"],
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        finally:
            lmh3.MiniMaxH3Ref2VADenoiseStepMod.__call__ = orig_loop_call
            if self.adapter is not None:
                self.adapter.set_runtime(enabled=False, num_loops=1, lora_scale_mult=0.0, clear_step_caches=True)

        sr_raw = out.get("sampling_rate")
        sr = int(sr_raw[0] if isinstance(sr_raw, (list, tuple)) else (sr_raw or 32000))
        vids = out["videos"]
        if grain_stabilize and isinstance(vids, torch.Tensor) and vids.ndim == 5:
            from .postprocess import temporal_hf_grain_stabilize_chunked

            vids = temporal_hf_grain_stabilize_chunked(vids, strength=float(grain_strength))
        return LoopedH3Output(
            frames_u8=frames_to_u8(vids[0]),
            audio_f32=_audio_to_stereo_f32(out.get("audio")),
            sampling_rate=sr,
            gen_seconds=round(dt, 3),
            denoise_seconds=float(captured.get("denoise_s", 0.0)),
            audio_tail_seconds=float(captured.get("audio_tail_s", 0.0)),
            attn_schedule_resolved=resolved_attn,
            loops_per_step=step_loops,
            f0_pin_resolved=resolved_f0_pin,
        )
