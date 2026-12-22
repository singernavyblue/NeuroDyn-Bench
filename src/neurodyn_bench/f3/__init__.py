"""F3 public numerical primitives. No private parameters or tasks loaded on import."""

from .integration import Segment, integrate, rk4
from .model import STRUCTURES, Circuit, Local, Weights, analyze, margin

__all__ = [
    "STRUCTURES",
    "Circuit",
    "Local",
    "Segment",
    "Weights",
    "analyze",
    "integrate",
    "margin",
    "rk4",
]
