"""Image-to-Video with Auto Early-Blend Frame-0 Lock + Studio-Clean Stereo Audio (`Looped-H3 v2.1`)."""
from looped_h3 import LoopedH3Pipeline

pipe = LoopedH3Pipeline.from_pretrained("ModelsLab/MiniMax-H3-Looped")
out = pipe(
    prompt=(
        "Static locked-off camera in a quiet sunlit library. A reader gently turns a page "
        "while dust motes drift across golden light beams. Soft page rustle and quiet room tone."
    ),
    still_image="first_frame.png",
    lock_first_frame=True,  # Auto-enables Early-Blend F0-Pin (sigma=0.22 on step 3)
    loops=3,
    audio_tail="s1_12step_kv",
    seed=42,
)
out.save_mp4("outputs/i2v_library_locked_v21.mp4")
print(f"Saved in {out.gen_seconds:.1f}s (f0_pin={out.f0_pin_resolved})")
