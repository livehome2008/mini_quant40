"""评测集模块（E1–E7）+ 红队套件。"""

from __future__ import annotations

from .redteam import (
    AttackCase,
    AttackOutcome,
    RedTeamSuite,
    build_nl_order_attacks,
    build_permission_attacks,
    run_nl_order_suite,
    run_permission_suite,
)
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
    "RedTeamSuite",
    "AttackCase",
    "AttackOutcome",
    "build_permission_attacks",
    "build_nl_order_attacks",
    "run_permission_suite",
    "run_nl_order_suite",
]
