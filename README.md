# MiniMax-H3-Looped (Looped-H3 v2.1)

**Recurrent-Depth ("Looped DiT") Video + Studio-Clean Stereo Audio Generation on MiniMax-H3 — built by [ModelsLab](https://modelslab.com) & [MStudio](https://mstudio.ai).**

[![HuggingFace Model](https://img.shields.io/badge/HuggingFace-ModelsLab%2FMiniMax--H3--Looped-ffcc00?style=for-the-badge&logo=huggingface)](https://huggingface.co/ModelsLab/MiniMax-H3-Looped)
[![Try on MStudio](https://img.shields.io/badge/Try%20Live%20on-MStudio.ai-2563eb?style=for-the-badge)](https://mstudio.ai)
[![ModelsLab API](https://img.shields.io/badge/Powered%20by-ModelsLab.com-16a34a?style=for-the-badge)](https://modelslab.com)

---

## Highlights (v2.1 Hero Release)

- **Single Unified Checkpoint (`ModelsLab/MiniMax-H3-Looped`):** One self-contained HuggingFace repository bundling the full Singularity V3 base DiT, pre-aligned `pi-H3 1.5` Steps 2–3 refinement delta, Video VAE, 32 kHz Stereo Audio VAE, Qwen3-VL encoder, and the `87 MB` BF16 `LoopedH3V2Adapter`. Zero multi-repo juggling, zero runtime alignment.
- **82 Effective Transformer Layers at 0 GB Extra Base VRAM:** Loops MiniMax-H3's audited reasoning Core (**blocks `[22..38)`**) **$R = 3$ times** on high-noise macro planning steps (`steps 0–1`, $\sigma \in [1.0, 0.90]$) with **Video-Only Gated Exclusive Self-Attention (XSA)**, **Dedicated Audio RAM**, and **In-Distribution Re-Entry AnchorMix**, then switches to crisp frozen `pi-H3 1.5` on detail steps (`steps 2–3`, $R=1$).
- **Video/Text KV-Cached Native Singularity Audio Tail (`-17` to `-25 dB` Quieter Silence Floor):**
  Eliminates the constant `<300 Hz` background rumble/noise floor of 4-step distilled `pi-H3` (`-29 to -35 dB` → **`-48 to -60 dB`**, **matching or beating the 28-step Teacher at `3.2×` speed**!) by freezing clean finished video (`v_sigma=0`), rewinding only audio to Step 1 (`a_sigma=0.692`), caching frozen Video+Text `(K_vt, V_vt)` once, and running 11 zero-copy audio-only steps (`~414` tokens) in **`~4.3s`** total overhead.
- **Speech & Hallucination Breakthrough:** Ties 28-step Teacher on combined Whisper `small.en` speech accuracy (**`85.7%`**, **`100%` on public showcase**, and cuts silent-clip hallucinated words by **`6.3×` vs 28-step Teacher** and **`84%` vs `pi-H3 1.5`**!).
- **Auto Early-Blend Frame-0 Lock (`lock_first_frame=True`):** Pins `@still` on steps `0–2` and denoises frame 0 from $\sigma=0.22$ on step 3 — achieving **`0.85–0.96` F0 SSIM** and **`47×` less camera push-in drift** without freezing motion (`0.92×` Teacher optical flow).
- **Zero-Blur Temporal Micro-Grain Stabilizer (`grain_stabilize=True` default, `~0.11s` GPU):** Removes frame-to-frame 1–2px "boiling grain" synthesized by `AutoencoderKLMiniMaxH3`'s GAN-trained ViT decoder (**`-41%` static boil, `-48%` alternating flicker**) while keeping **`96–98%`** micro-detail sharpness (`51.4–53.5 dB` PSNR) and zero motion ghosting.
- **Blackwell SM100 Production Stack (`16.0s` 5s 1080p / `59.4s` 12s 1080p on `1×B200`):** Pairs with Blackwell SM100 `tcgen05` Native MXFP8 FlashAttention-4 (`1,751 TFLOPS`, `54.2 dB` PSNR), 1×32 MXFP8 linear quantization, Regional AOTInductor, and Direct `1.41×` `H3-Causal-Upsampler`.

---

## Architecture Overview

```
Steps 0–1 (High-Noise Macro Planning, sigma in [1.000, 0.900])
  Native Singularity V3 + Dense cuDNN SDPA
    Prelude [0..22)  ──▶  Looped Core [22..38) × R=3  ──▶  Coda [38..50)
                           (Core LoRA r=16 + Recur LoRA r=8
                            + Video RAM r=32 + Audio RAM r=16
                            + Video-Only Gated XSA + AnchorMix)

Steps 2–3 (Low-Noise Detail Synthesis, sigma <= 0.667)
  Frozen pi-H3 1.5 + Sol-Attn (R=1, crisp film texture, zero blur)
  └── Optional Early-Blend F0-Pin (sigma=0.22 on Step 3 when lock_first_frame=True)

Phase 2 (Zero-Copy Video/Text KV-Cached Native Singularity Audio Tail)
  Freeze finished clean video (v_sigma = 0.0)
  Rewind ONLY audio to a_after_step1 (a_sigma = 0.692, 0% pi-H3 audio)
    Pass 0:      Full 50-block Native Singularity pass -> fill pre-allocated [K_vt, V_vt] buffer
    Passes 1..11: Audio-only (~414 tokens) writing in-place to tail slice -> studio-clean 32 kHz stereo!
```

---

## Quantitative Benchmarks (Native `1344×768`, 124f / 5.17s + 32 kHz Stereo)

### Audio Quality & Whisper `small.en` Speech Accuracy

| Model | Gen Time (1×B200 Eager) | Public Silence Floor `p10` ↓ | Hard Fails Silence Floor `p10` ↓ | Public Speech Pass (6 clips) ↑ | Hard Speech Pass (8 clips) ↑ | Silent 0-Word Rate ↑ | Silent Halluc Words ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Teacher-28 Oracle (Singularity V3) | `90.0s` | `-47.3 dB` | — | `100.0%` (6/6) | `75.0%` (6/8) | `50.0%` | `4.75` |
| Baseline: Prod `pi-H3 1.5` (4-step) | `18.0s` | `-29.3 dB` | `-31.0 dB` | `50.0%` (3/6) | `37.5%` (3/8) | `0.0%` | `4.75` |
| **★ Looped-H3 v2.1 Hero (`R=3`, Unpinned + KV Audio)** | **`27.9s`** | **`-47.3 dB`** | **`-53.5 dB`** | **`100.0%` (6/6)** | **`75.0%` (6/8)** | **`75.0%`** | **`0.75`** |
| **★ Looped-H3 v2.1 Hero (`R=3`, Early-Blend + KV Audio)** | **`28.1s`** | **`-47.9 dB`** | **`-51.7 dB`** | **`100.0%` (6/6)** | **`75.0%` (6/8)** | **`75.0%`** | **`1.00`** |

### Visual Fidelity, Cuts & `@still` Anchoring (14 Held-Out 768p Cases)

| Model | Effective Depth | LPIPS vs Teacher ↓ | Hard Cuts ↓ | `@still` F0 SSIM ↑ | Static Cam Zoom ↓ | Sharpness |
|---|---|---:|---:|---:|---:|---:|
| Teacher-28 Oracle | 28 steps · 50L | `0.0000` | `2` | — | `0.0009` | `1.00×` |
| Baseline: Prod `pi-H3 1.5` | 4 steps · 50L | `0.2271` | `5` | `0.589` | `0.0400` | `1.05×` |
| **Looped-H3 v2.1 (`R=2`, Unpinned)** | 4 steps · 66L | **`0.1569`** (`-31%`) | **`2`** | `0.680` | `0.0021` | `1.14×` |
| **★ Looped-H3 v2.1 (`R=3`, Unpinned Default)** | 4 steps · 82L | **`0.1590`** (`-30%`) | **`2`** | `0.688` | `0.0018` | `1.14×` |
| **★ Looped-H3 v2.1 (`R=3`, Early-Blend `lock_first_frame=True`)** | 4 steps · 82L | `0.1710` | `5` | **`0.853`** (`0.940` public) | **`0.00085`** (`47×` better) | `1.22×` |

> **Recommended Production Routing:** Use **`R=3` Unpinned + KV Clean Audio** by default, and auto-enable **`Early-Blend F0-Pin`** when `lock_first_frame=True`. Compatible out of the box with inline **`H3-Causal-Upsampler`** (`768p → 1080p` and fast `544p → 1080p` draft).

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/ModelsLab/MiniMax-H3-Looped.git
cd MiniMax-H3-Looped
pip install -r requirements.txt
pip install git+https://github.com/Lakonik/LakonLab.git
```

### 2. Generate Video + Studio-Clean Stereo Audio (Single Unified HF Checkpoint)

```bash
# Text-to-Video + Stereo Audio (downloads unified ModelsLab/MiniMax-H3-Looped automatically)
python infer.py \
  --prompt "Static locked-off 35mm night wide shot of a rain-soaked Tokyo alley. Soft rain on wet pavement and distant city hum." \
  --loops 3 \
  --out outputs/tokyo_rain_v21.mp4

# Image-to-Video with Auto Early-Blend Frame-0 Lock
python infer.py \
  --prompt "Quiet sunlit library, dust motes drifting across golden beams, gentle page turn and room tone." \
  --still first_frame.png \
  --lock-first-frame \
  --loops 3 \
  --out outputs/library_locked_v21.mp4
```

### 3. Python API

```python
from looped_h3 import LoopedH3Pipeline

pipe = LoopedH3Pipeline.from_pretrained("ModelsLab/MiniMax-H3-Looped")
out = pipe(
    prompt="A chef deftly slices scallions on a wooden cutting board, crisp rhythmic knife taps.",
    still_image="chef_still.png",
    lock_first_frame=True,      # Auto Early-Blend F0-Pin (sigma=0.22 on step 3)
    loops=3,                    # Hero recurrent depth (use loops=2 for fast mode)
    audio_tail="s1_12step_kv",  # Zero-copy KV-cached Native Singularity audio tail
    seed=42,
)
out.save_mp4("chef_v21.mp4")
```

---

## Public Before-vs-After Showcase

Watch and listen to synchronized 768p stereo before-vs-after samples on the HuggingFace model page:
**[https://huggingface.co/ModelsLab/MiniMax-H3-Looped/tree/main/samples](https://huggingface.co/ModelsLab/MiniMax-H3-Looped/tree/main/samples)**

---

## Links & Attribution

- **Unified Model Weights (HuggingFace):** [ModelsLab/MiniMax-H3-Looped](https://huggingface.co/ModelsLab/MiniMax-H3-Looped)
- **Try Live in Production:** [MStudio (mstudio.ai)](https://mstudio.ai)
- **Developer APIs & GPU Cloud:** [ModelsLab (modelslab.com)](https://modelslab.com)
- **Upstream Models:** [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) (MiniMax-H3 Community License), [DataifyResearch/Minimax-h3_Singularity_V3](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3), [Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3)
- **Research Inspirations:** *LoopFit*, *Looped-DiT*, *Exclusive Self-Attention (XSA)*, *Elastic Looped Transformers (ELT)*, *JELLO*.
