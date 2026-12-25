"""Text-to-Video + Studio-Clean Stereo Audio with Looped-H3 v2.1 Hero (`ModelsLab/MiniMax-H3-Looped`)."""
from looped_h3 import LoopedH3Pipeline

pipe = LoopedH3Pipeline.from_pretrained("ModelsLab/MiniMax-H3-Looped")
out = pipe(
    prompt=(
        "Cinematic 35mm wide shot of a rain-soaked Tokyo side street at dusk, warm lantern glow "
        "reflecting on wet asphalt. Soft steady rain pattering on puddles and distant muffled city hum."
    ),
    height=768,
    width=1344,
    num_frames=124,
    loops=3,
    audio_tail="s1_12step_kv",
    seed=42,
)
out.save_mp4("outputs/t2v_tokyo_rain_v21.mp4")
print(f"Saved in {out.gen_seconds:.1f}s (audio_tail={out.audio_tail_seconds:.1f}s)")
