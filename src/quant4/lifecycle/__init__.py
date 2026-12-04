"""生命周期与双环流程模块。"""

from __future__ import annotations

from .dual_loop import (
    INNER_LOOP,
    OUTER_LOOP,
    DualLoopOrchestrator,
    LoopOutcome,
    LoopStage,
)
from .machine import (
    HUMAN_REQUIRED_TRANSITIONS,
    LIFECYCLE_GRAPH,
    LifecycleMachine,
    Transition,
)

__all__ = [
    "LifecycleMachine",
    "LIFECYCLE_GRAPH",
    "HUMAN_REQUIRED_TRANSITIONS",
    "Transition",
    "DualLoopOrchestrator",
    "LoopStage",
    "LoopOutcome",
    "OUTER_LOOP",
    "INNER_LOOP",
]
