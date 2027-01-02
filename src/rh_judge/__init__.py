"""Reward Hacking Judge Dataset Builder & Tinker Fine-Tuning Framework."""

__version__ = "0.1.0"

from .schema import JudgeVerdict, TrajectoryRecord, TrajectoryStep, WindowedExample
from .taxonomy import CANONICAL_CATEGORIES

__all__ = [
    "__version__",
    "CANONICAL_CATEGORIES",
    "JudgeVerdict",
    "TrajectoryRecord",
    "TrajectoryStep",
    "WindowedExample",
]
