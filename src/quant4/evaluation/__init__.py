"""评测集模块（E1–E7）。"""

from __future__ import annotations

from .suite import (
    DEFAULT_SUITE,
    EvalCase,
    EvalDimension,
    EvalResult,
    EvalSuite,
)

__all__ = [
    "EvalSuite",
    "EvalCase",
    "EvalResult",
    "EvalDimension",
    "DEFAULT_SUITE",
]
