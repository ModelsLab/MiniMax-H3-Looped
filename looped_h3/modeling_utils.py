"""Single-checkpoint hydration, Singularity V3 loader, and runtime helpers for `ModelsLab/MiniMax-H3-Looped`.

Supports ONE-REPO unified loading from HuggingFace (`ModelsLab/MiniMax-H3-Looped`) where the
full Singularity V3 base DiT, VAE, Audio VAE, Qwen3-VL text encoder, pre-aligned `pi-H3 1.5`
Steps 2-3 delta, and `Looped-H3 v2.1` recurrent core adapter all live in a single clean directory.
"""
from __future__ import annotations

import gc
import json
import os
import pathlib
import shutil
import time
from typing import Any

import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from safetensors import safe_open

UNIFIED_HF_REPO = "ModelsLab/MiniMax-H3-Looped"
SINGULARITY_V3_FILENAME = "Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors"
KEEP_QWEN_LAYERS = 51  # MiniMax-H3 reads Qwen3-VL hidden_states[50]; layers 51..63 + lm_head are unused

_SINGULARITY_DIRECT_MAP: dict[str, str] = {
    "model.diffusion_model.adaln_t_table": "time_embedder.table",
    "model.diffusion_model.video_patch_proj.weight": "proj_in.weight",
    "model.diffusion_model.video_patch_proj.bias": "proj_in.bias",
    "model.diffusion_model.audio_patch_proj.weight": "audio_proj_in.weight",
    "model.diffusion_model.audio_patch_proj.bias": "audio_proj_in.bias",
    "model.diffusion_model.condition_proj.weight": "context_embedder.weight",
    "model.diffusion_model.condition_proj.bias": "context_embedder.bias",
    "model.diffusion_model.final_layer.norm.weight": "norm_out.norm.weight",
    "model.diffusion_model.final_layer.adaln_proj.linear.weight": "norm_out.linear.weight",
    "model.diffusion_model.final_layer.adaln_proj.linear.bias": "norm_out.folded_bias",
    "model.diffusion_model.final_layer.video_out.weight": "proj_out.weight",
    "model.diffusion_model.final_layer.video_out.bias": "proj_out.bias",
    "model.diffusion_model.final_layer.audio_out.weight": "audio_proj_out.weight",
    "model.diffusion_model.final_layer.audio_out.bias": "audio_proj_out.bias",
    "model.diffusion_model.token_refiner.final_norm.weight": "token_refiner.final_norm.weight",
}


class EmptyRefs(list):
    """Truthy empty list so Diffusers `MiniMaxH3AutoBeforeEncodeStep` routes text-only prompts to `ref2va`."""

    def __bool__(self) -> bool:
        return True


def enable_tf32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False


def trim_text_encoder(text_encoder: nn.Module) -> None:
    """Drop unused Qwen3-VL layers 51..63 and `lm_head` to save ~10 GB VRAM and ~20% conditioning latency."""
    model = getattr(text_encoder, "model", text_encoder)
    language = getattr(model, "language_model", None)
    if language is not None and hasattr(language, "layers") and len(language.layers) > KEEP_QWEN_LAYERS:
        language.layers = language.layers[:KEEP_QWEN_LAYERS]
        for cfg in (getattr(text_encoder, "config", None), getattr(language, "config", None)):
            if cfg is not None and hasattr(cfg, "text_config"):
                cfg.text_config.num_hidden_layers = KEEP_QWEN_LAYERS
            elif cfg is not None and hasattr(cfg, "num_hidden_layers"):
                cfg.num_hidden_layers = KEEP_QWEN_LAYERS
    if getattr(text_encoder, "lm_head", None) is not None and not isinstance(text_encoder.lm_head, nn.Identity):
        text_encoder.lm_head = nn.Identity()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def fix_vae_rmsnorm_dtype(vae: nn.Module) -> None:
    """Promote 1D VAE RMSNorm weights to float32 so `F.rms_norm` uses fused CUDA kernels."""
    for m in vae.modules():
        if "rmsnorm" in type(m).__name__.lower() or isinstance(m, nn.RMSNorm):
            for attr in ("weight", "bias"):
                p = getattr(m, attr, None)
                if isinstance(p, nn.Parameter) and p.dtype != torch.float32:
                    p.data = p.data.float()


def patch_ref2va_t2v_and_vae() -> None:
    """Install minimal patches for: (1) text-only T2V through `ref2va`, (2) FP16 Video VAE decode stability."""
    from diffusers.modular_pipelines.minimax_h3 import before_encoder as be
    from lakonlab.pipelines import pipeline_minimax_h3 as lmh3

    if not getattr(lmh3.MiniMaxH3PrepareConditionLatentsStepMod, "_looped_h3_t2v_patched", False):
        orig_setup = be.MiniMaxH3Ref2VASetupStep.__call__

        @torch.no_grad()
        def _setup_patched(self, components, state):
            block_state = self.get_block_state(state)
            refs = block_state.references
            if isinstance(refs, EmptyRefs) and len(refs) == 0:
                from diffusers.modular_pipelines.minimax_h3.before_encoder import (
                    align_num_frames,
                    resolve_canvas_size,
                )

                multiple = components.canvas_multiple
                if block_state.height is None or block_state.width is None:
                    block_state.height, block_state.width = resolve_canvas_size(
                        16, 9, multiple, components.config.canvas_short_edge, components.config.canvas_max_pixels
                    )
                block_state.num_frames = align_num_frames(
                    block_state.num_frames, components.vae_frames_per_chunk, components.vae_latents_per_chunk
                )
                block_state.normalized_references = []
                self.set_block_state(state, block_state)
                return components, state
            return orig_setup(self, components, state)

        be.MiniMaxH3Ref2VASetupStep.__call__ = _setup_patched

        orig_cond = lmh3.MiniMaxH3PrepareConditionLatentsStepMod.__call__

        @torch.no_grad()
        def _cond_patched(self, components, state):
            block_state = self.get_block_state(state)
            if not block_state.condition_latents:
                device = components._execution_device
                pt, ph, pw = components.patch_size
                latent_ch = getattr(components.transformer_ref.config, "in_channels", 24)
                block_state.condition_rows = torch.empty(
                    (0, latent_ch * pt * ph * pw), device=device, dtype=torch.float32
                )
                self.set_block_state(state, block_state)
                return components, state
            return orig_cond(self, components, state)

        lmh3.MiniMaxH3PrepareConditionLatentsStepMod.__call__ = _cond_patched
        lmh3.MiniMaxH3PrepareConditionLatentsStepMod._looped_h3_t2v_patched = True

    if not getattr(lmh3.MiniMaxH3VideoDecodeStepMod, "_looped_h3_vae_patched", False):
        orig_dec = lmh3.MiniMaxH3VideoDecodeStepMod.__call__

        @torch.no_grad()
        def _dec_patched(self, components, state):
            device = components._execution_device
            with torch.autocast(device_type=device.type, dtype=components.vae.dtype, enabled=(device.type == "cuda")):
                return orig_dec(self, components, state)

        lmh3.MiniMaxH3VideoDecodeStepMod.__call__ = _dec_patched
        lmh3.MiniMaxH3VideoDecodeStepMod._looped_h3_vae_patched = True


def _rewrite_modular_index_to_local(model_dir: pathlib.Path) -> None:
    """Point every component in `modular_model_index.json` to `model_dir` so offline local loads need zero network."""
    idx_path = model_dir / "modular_model_index.json"
    if not idx_path.exists():
        return
    data = json.loads(idx_path.read_text(encoding="utf-8"))
    changed = False
    for _comp, spec in data.items():
        if isinstance(spec, list) and len(spec) >= 3 and isinstance(spec[2], dict):
            sub = spec[2].get("subfolder")
            if sub and (model_dir / sub).exists():
                if spec[2].get("pretrained_model_name_or_path") != str(model_dir):
                    spec[2]["pretrained_model_name_or_path"] = str(model_dir)
                    changed = True
    if changed:
        idx_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _is_unified_checkpoint_dir(d: pathlib.Path) -> bool:
    return (
        (d / "modular_model_index.json").exists()
        and (d / "transformer_ref" / SINGULARITY_V3_FILENAME).exists()
        and (d / "pih3_step23_aligned" / "diffusion_pytorch_model.safetensors").exists()
        and (d / "looped_adapter" / "looped_h3_adapter.safetensors").exists()
    )


def ensure_unified_checkpoint(
    repo_id_or_dir: str | pathlib.Path = UNIFIED_HF_REPO,
    *,
    local_dir: str | pathlib.Path | None = None,
    token: str | None = None,
) -> dict[str, pathlib.Path]:
    """Resolve or download the unified single-checkpoint `ModelsLab/MiniMax-H3-Looped` repository."""
    p = pathlib.Path(repo_id_or_dir)
    if p.exists() and _is_unified_checkpoint_dir(p):
        root = p.resolve()
    else:
        target = pathlib.Path(local_dir) if local_dir is not None else pathlib.Path("./models/MiniMax-H3-Looped")
        if not _is_unified_checkpoint_dir(target):
            target.mkdir(parents=True, exist_ok=True)
            print(f"[Looped-H3] Downloading unified single checkpoint {repo_id_or_dir} -> {target} ...", flush=True)
            snapshot_download(
                str(repo_id_or_dir),
                local_dir=str(target),
                token=token,
                ignore_patterns=["samples/*", "*.mp4"],
                max_workers=8,
            )
        root = target.resolve()

    _rewrite_modular_index_to_local(root)
    return {
        "model_dir": root,
        "singularity_file": root / "transformer_ref" / SINGULARITY_V3_FILENAME,
        "aligned_pih3_dir": root / "pih3_step23_aligned",
        "looped_adapter_dir": root / "looped_adapter",
    }


@torch.no_grad()
def load_singularity_v3_transformer_ref(
    model_dir: pathlib.Path,
    singularity_safetensors: pathlib.Path,
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """Stream-load Singularity V3 INT8 ConvRot-256 directly onto GPU BF16 `MiniMaxH3PrunedTransformer3DModel`."""
    from accelerate import init_empty_weights
    from diffusers import AutoModel
    from lakonlab.ops.quant.quant import dequantize_int8

    t0 = time.perf_counter()
    dev = torch.device(device)
    with init_empty_weights():
        tr = AutoModel.from_config(
            str(model_dir), subfolder="transformer_ref", trust_remote_code=True, local_files_only=True
        )

    sd_gpu: dict[str, torch.Tensor] = {}
    meta_file = model_dir / "transformer_ref" / "adaln_basis_meta.safetensors"
    if meta_file.exists():
        with safe_open(str(meta_file), framework="pt", device="cpu") as f:
            for k in f.keys():
                sd_gpu[k] = f.get_tensor(k).to(device=dev, dtype=dtype).contiguous()
    else:
        idx_file = model_dir / "transformer_ref" / "diffusion_pytorch_model.safetensors.index.json"
        if idx_file.exists():
            rf_wm = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
            meta_by_file: dict[str, list[str]] = {}
            for k in ("adaln_basis", "adaln_mean"):
                if k in rf_wm:
                    meta_by_file.setdefault(rf_wm[k], []).append(k)
            for fname, ks in meta_by_file.items():
                with safe_open(str(model_dir / "transformer_ref" / fname), framework="pt", device="cpu") as f:
                    for k in ks:
                        sd_gpu[k] = f.get_tensor(k).to(device=dev, dtype=dtype).contiguous()

    with safe_open(str(singularity_safetensors), framework="pt", device="cpu") as f:
        all_keys = set(f.keys())

        def _deq(prefix: str) -> torch.Tensor:
            w = f.get_tensor(f"{prefix}.weight")
            s_key = f"{prefix}.weight_scale"
            cq_key = f"{prefix}.comfy_quant"
            if s_key in all_keys and w.dtype == torch.int8:
                sc = f.get_tensor(s_key).squeeze(-1)
                gs = 1
                if cq_key in all_keys:
                    cq = json.loads(bytes(f.get_tensor(cq_key).tolist()).decode("utf-8"))
                    if cq.get("convrot"):
                        gs = int(cq.get("convrot_groupsize", 256))
                return dequantize_int8(w.to(dev, non_blocking=True), sc.to(dev, non_blocking=True), dtype, group_size=gs)
            return w.to(device=dev, dtype=dtype, non_blocking=True)

        for sk, dk in _SINGULARITY_DIRECT_MAP.items():
            if sk in all_keys:
                sd_gpu[dk] = f.get_tensor(sk).to(device=dev, dtype=dtype, non_blocking=True).contiguous()

        for i in range(len(tr.token_refiner.refiner_blocks)):
            sp = f"model.diffusion_model.token_refiner.blocks.{i}"
            dp = f"token_refiner.refiner_blocks.{i}"
            sd_gpu[f"{dp}.norm1.weight"] = f.get_tensor(f"{sp}.norm1.weight").to(dev, dtype=dtype).contiguous()
            sd_gpu[f"{dp}.norm2.weight"] = f.get_tensor(f"{sp}.norm2.weight").to(dev, dtype=dtype).contiguous()
            sd_gpu[f"{dp}.attn.norm_q.weight"] = f.get_tensor(f"{sp}.attn.q_norm.weight").to(dev, dtype=dtype).contiguous()
            sd_gpu[f"{dp}.attn.norm_k.weight"] = f.get_tensor(f"{sp}.attn.k_norm.weight").to(dev, dtype=dtype).contiguous()
            q, k, v = _deq(f"{sp}.attn.qkv_proj").chunk(3, dim=0)
            sd_gpu[f"{dp}.attn.to_q.weight"] = q.contiguous()
            sd_gpu[f"{dp}.attn.to_k.weight"] = k.contiguous()
            sd_gpu[f"{dp}.attn.to_v.weight"] = v.contiguous()
            sd_gpu[f"{dp}.attn.to_out.0.weight"] = _deq(f"{sp}.attn.out_proj").contiguous()
            fc1 = _deq(f"{sp}.mlp.fc1")
            half = fc1.shape[0] // 2
            sd_gpu[f"{dp}.ff.net.0.proj.weight"] = torch.cat([fc1[half:], fc1[:half]], dim=0).contiguous()
            sd_gpu[f"{dp}.ff.net.2.weight"] = _deq(f"{sp}.mlp.fc2").contiguous()

        for i in range(len(tr.transformer_blocks)):
            sp = f"model.diffusion_model.blocks.{i}"
            dp = f"transformer_blocks.{i}"
            sd_gpu[f"{dp}.norm1.weight"] = f.get_tensor(f"{sp}.norm1.weight").to(dev, dtype=dtype).contiguous()
            sd_gpu[f"{dp}.norm2.weight"] = f.get_tensor(f"{sp}.norm2.weight").to(dev, dtype=dtype).contiguous()
            sd_gpu[f"{dp}.attn.norm_q.weight"] = f.get_tensor(f"{sp}.attn.q_norm.weight").to(dev, dtype=dtype).contiguous()
            sd_gpu[f"{dp}.attn.norm_k.weight"] = f.get_tensor(f"{sp}.attn.k_norm.weight").to(dev, dtype=dtype).contiguous()
            sd_gpu[f"{dp}.adaln_proj.linear.weight"] = (
                f.get_tensor(f"{sp}.adaln_proj.linear.weight").to(dev, dtype=dtype).contiguous()
            )
            sd_gpu[f"{dp}.adaln_proj.folded_bias"] = (
                f.get_tensor(f"{sp}.adaln_proj.linear.bias").to(dev, dtype=dtype).contiguous()
            )
            q, k, v = _deq(f"{sp}.attn.qkv_proj").chunk(3, dim=0)
            sd_gpu[f"{dp}.attn.to_q.weight"] = q.contiguous()
            sd_gpu[f"{dp}.attn.to_k.weight"] = k.contiguous()
            sd_gpu[f"{dp}.attn.to_v.weight"] = v.contiguous()
            sd_gpu[f"{dp}.attn.to_out.0.weight"] = _deq(f"{sp}.attn.out_proj").contiguous()
            fc1 = _deq(f"{sp}.mlp.fc1")
            half = fc1.shape[0] // 2
            sd_gpu[f"{dp}.ff.net.0.proj.weight"] = torch.cat([fc1[half:], fc1[:half]], dim=0).contiguous()
            sd_gpu[f"{dp}.ff.net.2.weight"] = _deq(f"{sp}.mlp.fc2").contiguous()

    tr.load_state_dict(sd_gpu, strict=True, assign=True)
    del sd_gpu
    rope_cls = type(tr.rope)
    tr.rope = rope_cls(
        rope_freq_dim=int(getattr(tr.config, "rope_freq_dim", 16)),
        rope_theta=float(getattr(tr.config, "rope_theta", 10000.0)),
    ).to(dev)
    tr.requires_grad_(False).eval()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
    gc.collect()
    print(f"[Looped-H3] Loaded Singularity V3 transformer_ref in {time.perf_counter() - t0:.1f}s", flush=True)
    return tr
