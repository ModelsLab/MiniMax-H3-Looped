"""Looped-H3 v2.1 (`ModelsLab/MiniMax-H3-Looped`) — Recurrent-Depth Video + Studio-Clean Stereo Audio."""

from .adapter import LoopedH3Adapter, LoopedH3V2Adapter
from .attention import AttentionController
from .pipeline import LoopedH3Output, LoopedH3Pipeline
from .postprocess import temporal_hf_grain_stabilize_chunked

__all__ = [
    "AttentionController",
    "LoopedH3Adapter",
    "LoopedH3V2Adapter",
    "LoopedH3Output",
    "LoopedH3Pipeline",
    "temporal_hf_grain_stabilize_chunked",
]
