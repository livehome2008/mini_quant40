"""策略生命周期状态机（PRD 7.4）。

硬规则（PRD 7.4 + Q-8）：

1. **不可跳跃** —— ``Draft → Live`` 不存在路径；
2. **不可跳回** —— 已上线策略不可直接回到草稿（变更须走 G8）；
3. ``Watch → Live`` 必须**人工确认** —— Agent 无权恢复（Q-8）；
4. ``Rejected`` / ``Retired`` **不可删除**，只可被引用；
5. 状态迁移必须留痕（落证据链）。

本模块用**显式迁移表**实现，不靠 if-else 堆叠 ——
迁移表是数据，因此可以审计、可以测试、可以版本化。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from ..common.enums import LifecycleState
from ..common.hashing import new_id, utc_now
from ..errors import IllegalTransition, ReasonCode

__all__ = ["LIFECYCLE_GRAPH", "Transition", "LifecycleMachine"]


#: 合法迁移表（PRD 7.4）
#:
#: 说明：
#: - ``HypothesisPending → HypothesisLocked`` 需要人工签署；
#: - ``Watch → Live`` 需要人工确认（Q-8）；
#: - ``Rejected`` / ``Retired`` 是终态（无出边）。
LIFECYCLE_GRAPH: Mapping[LifecycleState, tuple[LifecycleState, ...]] = {
    LifecycleState.DRAFT: (
        LifecycleState.HYPOTHESIS_PENDING,
        LifecycleState.REJECTED,
    ),
    LifecycleState.HYPOTHESIS_PENDING: (
        LifecycleState.HYPOTHESIS_LOCKED,
        LifecycleState.REJECTED,
    ),
    LifecycleState.HYPOTHESIS_LOCKED: (
        LifecycleState.BACKTESTING,
        LifecycleState.REJECTED,
    ),
    LifecycleState.BACKTESTING: (
        LifecycleState.VALIDATED,
        LifecycleState.REJECTED,
    ),
    LifecycleState.VALIDATED: (
        LifecycleState.ATTRIBUTION_PENDING,
        LifecycleState.REJECTED,
    ),
    LifecycleState.ATTRIBUTION_PENDING: (
        LifecycleState.COMPLIANCE_PENDING,
        LifecycleState.REJECTED,
    ),
    LifecycleState.COMPLIANCE_PENDING: (
        LifecycleState.APPROVED,
        LifecycleState.REJECTED,
    ),
    LifecycleState.APPROVED: (
        LifecycleState.PAPER,
        LifecycleState.REJECTED,
    ),
    LifecycleState.PAPER: (
        LifecycleState.LIVE,
        LifecycleState.REJECTED,
        LifecycleState.FROZEN,
    ),
    LifecycleState.LIVE: (
        LifecycleState.WATCH,
        LifecycleState.FROZEN,
        LifecycleState.RETIRED,
    ),
    LifecycleState.WATCH: (
        LifecycleState.LIVE,      # 需要人工确认
        LifecycleState.FROZEN,
        LifecycleState.RETIRED,
    ),
    LifecycleState.FROZEN: (
        LifecycleState.WATCH,
        LifecycleState.RETIRED,
    ),
    LifecycleState.REJECTED: (),      # 终态
    LifecycleState.RETIRED: (),       # 终态
}


#: 需要人工确认的迁移
HUMAN_REQUIRED_TRANSITIONS: frozenset[tuple[LifecycleState, LifecycleState]] = frozenset(
    {
        (LifecycleState.HYPOTHESIS_PENDING, LifecycleState.HYPOTHESIS_LOCKED),
        (LifecycleState.WATCH, LifecycleState.LIVE),
        (LifecycleState.FROZEN, LifecycleState.WATCH),
        (LifecycleState.LIVE, LifecycleState.RETIRED),
        (LifecycleState.PAPER, LifecycleState.LIVE),
    }
)


@dataclass(frozen=True)
class Transition:
    """一次状态迁移记录。"""

    transition_id: str
    strategy_id: str
    tenant_id: str
    from_state: LifecycleState
    to_state: LifecycleState
    actor: str
    actor_type: str          # human / agent / system
    timestamp: str
    reason: str = ""
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "transition_id": self.transition_id,
            "strategy_id": self.strategy_id,
            "tenant_id": self.tenant_id,
            "from_state": self.from_state.value,
            "to_state": self.to_state.value,
            "actor": self.actor,
            "actor_type": self.actor_type,
            "timestamp": self.timestamp,
            "reason": self.reason,
            "metadata": dict(self.metadata),
        }


class LifecycleMachine:
    """策略生命周期状态机。"""

    def __init__(self, graph: Mapping[LifecycleState, tuple[LifecycleState, ...]] | None = None) -> None:
        self._graph = dict(graph or LIFECYCLE_GRAPH)
        self._states: dict[str, LifecycleState] = {}
        self._transitions: list[Transition] = []

    # ------------------------------------------------------------------
    def create(self, *, strategy_id: str, tenant_id: str) -> LifecycleState:
        """新建策略（初始状态 Draft）。"""
        self._states[strategy_id] = LifecycleState.DRAFT
        return LifecycleState.DRAFT

    def state_of(self, strategy_id: str) -> LifecycleState:
        state = self._states.get(strategy_id)
        if state is None:
            raise IllegalTransition(
                f"策略不存在: {strategy_id}",
                reason_code=ReasonCode.NOT_FOUND,
            )
        return state

    def can_transition(self, strategy_id: str, to_state: LifecycleState) -> bool:
        if strategy_id not in self._states:
            return False
        return to_state in self._graph[self._states[strategy_id]]

    # ------------------------------------------------------------------
    def transition(
        self,
        *,
        strategy_id: str,
        tenant_id: str,
        to_state: LifecycleState,
        actor: str,
        actor_type: str = "human",
        reason: str = "",
        human_confirmed: bool = False,
        metadata: dict | None = None,
    ) -> Transition:
        """执行状态迁移。

        越权（未确认的人工迁移）或非法迁移 → 抛 :class:`IllegalTransition`。
        """
        current = self.state_of(strategy_id)
        if to_state not in self._graph[current]:
            raise IllegalTransition(
                f"非法状态迁移: {current.value} → {to_state.value}",
                reason_code=ReasonCode.ILLEGAL_TRANSITION,
                from_state=current.value,
                to_state=to_state.value,
            )
        if (current, to_state) in HUMAN_REQUIRED_TRANSITIONS:
            if actor_type != "human" or not human_confirmed:
                raise IllegalTransition(
                    f"{current.value} → {to_state.value} 必须人工确认（Agent 无权执行）",
                    reason_code=ReasonCode.AUTONOMY_VIOLATION,
                )
        record = Transition(
            transition_id=new_id("tr"),
            strategy_id=strategy_id,
            tenant_id=tenant_id,
            from_state=current,
            to_state=to_state,
            actor=actor,
            actor_type=actor_type,
            timestamp=utc_now().isoformat(),
            reason=reason,
            metadata=dict(metadata or {}),
        )
        self._states[strategy_id] = to_state
        self._transitions.append(record)
        return record

    # ------------------------------------------------------------------
    @property
    def transitions(self) -> tuple[Transition, ...]:
        return tuple(self._transitions)

    def history(self, strategy_id: str) -> list[Transition]:
        return [t for t in self._transitions if t.strategy_id == strategy_id]

    def terminal_states(self) -> tuple[LifecycleState, ...]:
        return tuple(s for s, outs in self._graph.items() if not outs)
