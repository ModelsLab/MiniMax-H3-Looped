"""Command-line interface for Looped-H3 v2.1 (`ModelsLab/MiniMax-H3-Looped`)."""
from __future__ import annotations

import argparse
import pathlib

from .pipeline import LoopedH3Pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synchronized Audio+Video clips with Looped-H3 v2.1 (Hero)")
    ap.add_argument("--prompt", type=str, required=True, help="Scene & audio prompt")
    ap.add_argument("--still", type=pathlib.Path, default=None, help="Optional first-frame reference image (<Picture 1>)")
    ap.add_argument("--refs", type=pathlib.Path, nargs="*", default=[], help="Optional extra reference images")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("outputs/looped_h3_v21.mp4"), help="Output MP4 path")
    ap.add_argument(
        "--model",
        type=str,
        default="ModelsLab/MiniMax-H3-Looped",
        help="Unified HuggingFace repo ID or local directory (`ModelsLab/MiniMax-H3-Looped`)",
    )
    ap.add_argument("--local-dir", type=pathlib.Path, default=None, help="Optional local cache directory")
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--num-frames", type=int, default=124, help="124 frames = 5.17s @ 24 fps (17n+5 grid)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--loops", type=int, default=3, choices=[1, 2, 3, 4], help="Recurrent passes on steps 0..1 (default: 3)")
    ap.add_argument("--lock-first-frame", action="store_true", help="Auto-enable Early-Blend F0-Pin to lock @still frame 0")
    ap.add_argument("--f0-pin", type=str, default="auto", choices=["auto", "early_blend", "hard", "none"])
    ap.add_argument("--audio-tail", type=str, default="s1_12step_kv", choices=["s1_12step_kv", "none"])
    ap.add_argument("--audio-tail-steps", type=int, default=12)
    ap.add_argument("--attn-schedule", type=str, default="dense_early", choices=["dense_early", "dense", "sol"])
    ap.add_argument("--no-grain-stabilize", action="store_true", help="Disable zero-blur temporal HF micro-grain stabilizer")
    ap.add_argument("--grain-strength", type=float, default=0.85, help="Temporal HF grain stabilizer strength [0..1] (default: 0.85)")
    ap.add_argument("--baseline", action="store_true", help="Disable Looped-H3 v2.1 (run baseline 4-step pi-H3 1.5)")
    args = ap.parse_args()

    pipe = LoopedH3Pipeline.from_pretrained(
        args.model,
        local_dir=args.local_dir,
        load_looped_adapter=(not args.baseline),
    )
    res = pipe(
        prompt=args.prompt,
        still_image=args.still,
        extra_references=args.refs,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        seed=args.seed,
        loops=args.loops,
        lock_first_frame=args.lock_first_frame,
        f0_pin=args.f0_pin,
        audio_tail=args.audio_tail,
        audio_tail_steps=args.audio_tail_steps,
        attn_schedule=args.attn_schedule,
        disable_looped_adapter=args.baseline,
        grain_stabilize=(not args.no_grain_stabilize),
        grain_strength=args.grain_strength,
    )
    out_p = res.save_mp4(args.out)
    print(
        f"[Looped-H3 v2.1] Saved {out_p} in {res.gen_seconds:.1f}s "
        f"(denoise={res.denoise_seconds:.1f}s, audio_tail={res.audio_tail_seconds:.1f}s, "
        f"loops={res.loops_per_step}, f0_pin={res.f0_pin_resolved}, attn={res.attn_schedule_resolved})"
    )


if __name__ == "__main__":
    main()
