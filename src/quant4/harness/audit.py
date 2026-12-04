"""H5 · 审计与熔断（Audit & Kill Switch）+ H9 预算治理。

对应 PRD 6.10 / 6.11 / 9.6：
- 审计对象：人（签署/审批/驳回）+ Agent（每次工具调用）+ 系统（门禁/权限/熔断）；
- Kill Switch **独立旁路**，不经 Agent、不经 A0、不经 Harness 主链路；
- 熔断四级：L1 策略级 / L2 组合级 / L3 系统级 / L4 物理级；
- 预算四级：人 / Agent / 策略租户 / 项目；超预算**降级而非放行**。

Kill Switch 的三条硬要求（PRD 9.6）：
1. 不经 Agent / A0 / Harness 主链路；
2. 可离线操作；
3. 每季度演练，演练记录进审计。

本模块用**独立通道对象**（``KillSwitch``）实现第 1 条：
它不持有任何对 Harness/Agent 的引用，只能被物理触发或被监控回调触发。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Sequence

from ..common.hashing import new_id, utc_now
from ..errors import ReasonCode, ValidationError

__all__ = [
    "AuditEvent",
    "AuditLog",
    "CircuitBreakerLevel",
    "RiskAction",
    "KillSwitch",
    "BudgetScope",
    "DegradationLevel",
    "BudgetGovernor",
]


# ----------------------------------------------------------------------
# H11 · 审计
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class AuditEvent:
    event_id: str
    event_type: str
    actor: str
    actor_type: str        # human / agent / system
    tenant_id: str
    action: str
    resource: str
    decision: str
    timestamp: str
    reason_code: str | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "actor": self.actor,
            "actor_type": self.actor_type,
            "tenant_id": self.tenant_id,
            "action": self.action,
            "resource": self.resource,
            "decision": self.decision,
            "timestamp": self.timestamp,
            "reason_code": self.reason_code,
            "metadata": dict(self.metadata),
        }


class AuditLog:
    """审计日志（append-only）。

    审计覆盖率 100% 是验收口径 —— 因此对"人/Agent/系统"三类主体
    统一提供 ``record`` 入口，不允许任何绕过路径。
    """

    def __init__(self) -> None:
        self._events: list[AuditEvent] = []

    def record(
        self,
        *,
        event_type: str,
        actor: str,
        actor_type: str,
        tenant_id: str,
        action: str,
        resource: str,
        decision: str,
        reason_code: str | None = None,
        metadata: dict | None = None,
    ) -> AuditEvent:
        if actor_type not in ("human", "agent", "system"):
            raise ValidationError(
                f"未知 actor_type: {actor_type}", reason_code="invalid_argument"
            )
        event = AuditEvent(
            event_id=new_id("aud"),
            event_type=event_type,
            actor=actor,
            actor_type=actor_type,
            tenant_id=tenant_id,
            action=action,
            resource=resource,
            decision=decision,
            timestamp=utc_now().isoformat(),
            reason_code=reason_code,
            metadata=dict(metadata or {}),
        )
        self._events.append(event)
        return event

    @property
    def events(self) -> tuple[AuditEvent, ...]:
        return tuple(self._events)

    def __len__(self) -> int:
        return len(self._events)

    def by_actor(self, actor: str) -> tuple[AuditEvent, ...]:
        return tuple(e for e in self._events if e.actor == actor)

    def by_event_type(self, event_type: str) -> tuple[AuditEvent, ...]:
        return tuple(e for e in self._events if e.event_type == event_type)

    def coverage(self, expected_actors: Sequence[str]) -> float:
        """审计覆盖率：expected_actors 中有审计记录的比例。"""
        if not expected_actors:
            return 1.0
        recorded = {e.actor for e in self._events}
        hit = sum(1 for a in expected_actors if a in recorded)
        return hit / len(expected_actors)


# ----------------------------------------------------------------------
# 熔断 / Kill Switch
# ----------------------------------------------------------------------
class CircuitBreakerLevel(str, Enum):
    """熔断层级（PRD 9.6）。"""

    L1_STRATEGY = "L1"
    L2_PORTFOLIO = "L2"
    L3_SYSTEM = "L3"
    L4_PHYSICAL = "L4"


@dataclass(frozen=True)
class RiskAction:
    """风控动作（Q-8：只有刹车，没有油门）。"""

    action_id: str
    level: CircuitBreakerLevel
    action_type: str      # pause_new_orders / reduce_leverage / halt_all / disconnect_oms
    target: str
    reason: str
    impact_estimate: float | None
    timestamp: str
    requires_human_confirmation: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "level": self.level.value,
            "action_type": self.action_type,
            "target": self.target,
            "reason": self.reason,
            "impact_estimate": self.impact_estimate,
            "timestamp": self.timestamp,
            "requires_human_confirmation": self.requires_human_confirmation,
        }


#: Q-8 允许的单向动作集合 —— **没有加仓/调参/提额度/恢复**
ALLOWED_RISK_ACTIONS = frozenset(
    {
        "reduce_leverage",
        "pause_new_orders",
        "freeze_strategy",
        "halt_all",
        "disconnect_oms",
    }
)

#: Q-8 明确禁止的动作
FORBIDDEN_RISK_ACTIONS = frozenset(
    {
        "increase_leverage",
        "add_position",
        "adjust_parameters",
        "increase_quota",
        "resume_strategy",
    }
)


class KillSwitch:
    """独立旁路 Kill Switch。

    **不经 Agent、不经 A0、不经 Harness 主链路** ——
    它只暴露 ``trigger``（物理/人工）与 ``is_active``，
    不持有任何对业务服务的引用。
    """

    def __init__(self) -> None:
        self._active = False
        self._triggered_at: float | None = None
        self._reason: str | None = None
        self._drills: list[dict] = []

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def triggered_at(self) -> float | None:
        return self._triggered_at

    @property
    def reason(self) -> str | None:
        return self._reason

    def trigger(self, reason: str, *, now: float | None = None) -> float:
        """触发熔断。返回生效时间戳（演练用于测量 ≤5s）。"""
        if not reason:
            raise ValidationError("熔断必须给出理由", reason_code="invalid_argument")
        self._active = True
        self._triggered_at = time.time() if now is None else now
        self._reason = reason
        return self._triggered_at

    def record_drill(self, *, effective_seconds: float, operators: Sequence[str]) -> dict:
        """记录一次季度演练（演练不做的 Kill Switch 等于没有）。"""
        record = {
            "drill_id": new_id("drill"),
            "effective_seconds": effective_seconds,
            "operators": list(operators),
            "timestamp": utc_now().isoformat(),
            "passed": effective_seconds <= 5.0,
        }
        self._drills.append(record)
        return record

    @property
    def drills(self) -> tuple[dict, ...]:
        return tuple(self._drills)

    def last_drill(self) -> dict | None:
        return self._drills[-1] if self._drills else None

    def reset(self) -> None:
        """复位 —— 只能由人工确认后调用（Agent 无权恢复，Q-8）。"""
        self._active = False
        self._triggered_at = None
        self._reason = None


def assert_unidirectional(action_type: str) -> None:
    """校验风控动作方向性（Q-8）。"""
    if action_type in FORBIDDEN_RISK_ACTIONS:
        raise ValidationError(
            f"监控 Agent 权限单向：不允许动作 {action_type}",
            reason_code=ReasonCode.AUTONOMY_VIOLATION,
        )
    if action_type not in ALLOWED_RISK_ACTIONS:
        raise ValidationError(
            f"未知风控动作: {action_type}", reason_code="invalid_argument"
        )


# ----------------------------------------------------------------------
# H9 · 预算治理
# ----------------------------------------------------------------------
class BudgetScope(str, Enum):
    """预算维度（PRD 6.10）：人 / Agent / 策略租户 / 项目。"""

    PERSON = "person"
    AGENT = "agent"
    TENANT = "tenant"
    PROJECT = "project"


class DegradationLevel(str, Enum):
    """降级四档（PRD 6.10 超预算行为：降级而非放行）。"""

    D0_NONE = "D0"
    D1_REDUCE_ROUNDS = "D1"      # 减辩论轮次
    D2_SMALL_MODEL = "D2"        # 换小模型
    D3_QUEUE = "D3"              # 排队到低峰
    D4_REJECT = "D4"             # 拒绝


@dataclass
class BudgetState:
    scope: BudgetScope
    scope_key: str
    limit: int
    used: int = 0

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)

    @property
    def utilization(self) -> float:
        return self.used / self.limit if self.limit else 0.0

    def degradation_for(self) -> DegradationLevel:
        """按使用率决定降级档位。"""
        u = self.utilization
        if u < 0.8:
            return DegradationLevel.D0_NONE
        if u < 0.9:
            return DegradationLevel.D1_REDUCE_ROUNDS
        if u < 1.0:
            return DegradationLevel.D2_SMALL_MODEL
        return DegradationLevel.D3_QUEUE


class BudgetGovernor:
    """预算治理器（四级预算 + 显式降级告知）。"""

    def __init__(self, default_limit: int = 200) -> None:
        self._default_limit = default_limit
        self._states: dict[tuple[BudgetScope, str], BudgetState] = {}

    def state(self, scope: BudgetScope, scope_key: str) -> BudgetState:
        key = (scope, scope_key)
        st = self._states.get(key)
        if st is None:
            st = BudgetState(scope=scope, scope_key=scope_key, limit=self._default_limit)
            self._states[key] = st
        return st

    def consume(
        self, scope: BudgetScope, scope_key: str, amount: int = 1
    ) -> tuple[DegradationLevel, bool]:
        """消耗预算并返回（降级档位, 是否放行）。

        **超预算不静默放行**：返回 ``D4_REJECT`` 与 ``allowed=False``，
        调用方必须显式告知用户。
        """
        st = self.state(scope, scope_key)
        if st.used + amount > st.limit:
            return DegradationLevel.D4_REJECT, False
        st.used += amount
        return st.degradation_for(), True

    def current_degradation(self, scope: BudgetScope, scope_key: str) -> DegradationLevel:
        return self.state(scope, scope_key).degradation_for()

    def notify(self, scope: BudgetScope, scope_key: str) -> str:
        """降级告知文案（告知率 100%）。"""
        level = self.current_degradation(scope, scope_key)
        st = self.state(scope, scope_key)
        return f"[预算降级 {level.value}] {scope.value}:{scope_key} 已用 {st.used}/{st.limit}"
