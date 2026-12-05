"""运维降级与容量演进（PRD 18.1 / 18.3）。

对应 PRD 的两处运维硬要求：

1. **降级预案是分级的，不是"全挂/全活"**（PRD 18.3）

   | 级别 | 触发 | 降级动作 |
   |---|---|---|
   | D1 | LLM 池负载 > 80% | 辩论轮次 3 → 2；非关键任务换小模型 |
   | D2 | 回测队列积压 > 2 h | 只保在线任务；全量重跑推迟到夜间 |
   | D3 | 门禁服务异常 | **fail-closed**：拒绝新动作；生产域已有策略继续运行 |
   | D4 | 数据源中断 | 停止新回测；监控用 T-1 数据并显式标注 as-of |
   | D5 | 生产域异常 | A5 触发 L3 熔断；Kill Switch 待命 |

2. **扩容的"不要改"清单**（PRD 18.1）

   容量可以横向扩，但**数据模型、门禁语义、隔离形态、账本结构**这四项
   一旦为了性能而妥协，治理就会**静默失效，而且失效时没有任何告警**。

   本模块把这份清单做成**可执行的守卫**：每次扩容都必须显式声明
   "没有改动这四项"，否则拒绝通过。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from ..common.hashing import utc_now
from ..errors import ReasonCode, ValidationError

__all__ = [
    "DegradationPlan",
    "DegradationPlanLevel",
    "DegradationTrigger",
    "DegradationAction",
    "DEGRADATION_PLANS",
    "apply_degradation",
    "CapacityLevel",
    "CapacityStage",
    "IMMUTABLE_ASPECTS",
    "CapacityGuard",
]


# ======================================================================
# 降级预案（PRD 18.3）
# ======================================================================
class DegradationPlanLevel(str, Enum):
    """降级级别 D1–D5。"""

    D1 = "D1"
    D2 = "D2"
    D3 = "D3"
    D4 = "D4"
    D5 = "D5"


@dataclass(frozen=True)
class DegradationTrigger:
    """触发条件（确定性可判定）。"""

    metric: str
    threshold: float
    comparison: str = "gt"     # gt / lt / lte

    def is_triggered(self, actual: float) -> bool:
        if self.comparison == "gt":
            return actual > self.threshold
        if self.comparison == "lt":
            return actual < self.threshold
        if self.comparison == "lte":
            return actual <= self.threshold
        raise ValidationError(
            f"未知的比较符: {self.comparison}", reason_code="invalid_argument"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "threshold": self.threshold,
            "comparison": self.comparison,
        }


@dataclass(frozen=True)
class DegradationAction:
    """降级动作。"""

    action: str
    #: 是否影响生产域已有策略（D3 明确不影响）
    affects_running_strategies: bool = False
    #: 是否需要显式告知用户（PRD 6.10：告知率 100%）
    requires_notification: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "affects_running_strategies": self.affects_running_strategies,
            "requires_notification": self.requires_notification,
        }


@dataclass(frozen=True)
class DegradationPlan:
    """一个降级预案。"""

    level: DegradationPlanLevel
    trigger: DegradationTrigger
    actions: tuple[DegradationAction, ...]
    description: str = ""

    def evaluate(self, actual: float) -> tuple[bool, list[DegradationAction]]:
        """判定是否触发，并返回应执行的动作。"""
        if self.trigger.is_triggered(actual):
            return True, list(self.actions)
        return False, []

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level.value,
            "trigger": self.trigger.to_dict(),
            "actions": [a.to_dict() for a in self.actions],
            "description": self.description,
        }


#: 降级预案表（PRD 18.3）—— 数据而非 if-else
DEGRADATION_PLANS: tuple[DegradationPlan, ...] = (
    DegradationPlan(
        level=DegradationPlanLevel.D1,
        trigger=DegradationTrigger(metric="llm_pool_load", threshold=0.80),
        actions=(
            DegradationAction(action="reduce_debate_rounds:3->2"),
            DegradationAction(action="switch_to_small_model_for_noncritical"),
        ),
        description="LLM 池负载 > 80%",
    ),
    DegradationPlan(
        level=DegradationPlanLevel.D2,
        trigger=DegradationTrigger(metric="backtest_queue_backlog_hours", threshold=2.0),
        actions=(
            DegradationAction(action="keep_online_tasks_only"),
            DegradationAction(action="defer_full_reruns_to_night"),
        ),
        description="回测队列积压 > 2h",
    ),
    DegradationPlan(
        level=DegradationPlanLevel.D3,
        trigger=DegradationTrigger(metric="gate_service_available", threshold=0.0, comparison="lte"),
        actions=(
            # fail-closed：拒绝新动作，但生产域已有策略继续运行
            DegradationAction(action="fail_closed:reject_new_actions"),
            DegradationAction(
                action="keep_running_prod_strategies",
                affects_running_strategies=False,
            ),
        ),
        description="门禁服务异常 → fail-closed",
    ),
    DegradationPlan(
        level=DegradationPlanLevel.D4,
        trigger=DegradationTrigger(metric="data_source_available", threshold=0.0, comparison="lte"),
        actions=(
            DegradationAction(action="stop_new_backtests"),
            DegradationAction(action="monitor_uses_t_minus_1_data_with_asof_label"),
        ),
        description="数据源中断",
    ),
    DegradationPlan(
        level=DegradationPlanLevel.D5,
        trigger=DegradationTrigger(metric="prod_domain_healthy", threshold=0.0, comparison="lte"),
        actions=(
            DegradationAction(action="trigger_L3_circuit_breaker", affects_running_strategies=True),
            DegradationAction(action="kill_switch_on_standby", affects_running_strategies=True),
        ),
        description="生产域异常",
    ),
)


def apply_degradation(
    metric: str,
    actual: float,
    *,
    plans: Sequence[DegradationPlan] = DEGRADATION_PLANS,
) -> dict[str, Any]:
    """按指标判定应触发的降级，并返回告知文案。

    **告知率 100%** —— 每次降级都必须返回可展示给用户的文案。
    """
    triggered: list[DegradationPlan] = []
    for plan in plans:
        if plan.trigger.metric != metric:
            continue
        fired, _ = plan.evaluate(actual)
        if fired:
            triggered.append(plan)
    if not triggered:
        return {"degraded": False, "levels": [], "actions": [], "notification": ""}

    levels = [p.level.value for p in triggered]
    actions: list[str] = []
    affects_running = False
    for plan in triggered:
        for action in plan.actions:
            actions.append(action.action)
            if action.affects_running_strategies:
                affects_running = True
    notification = (
        f"[系统降级 {'/'.join(levels)}] 指标 {metric}={actual} 触发降级预案；"
        f"已执行动作：{'; '.join(actions)}"
        + ("（生产域已有策略受影响）" if affects_running else "（生产域已有策略不受影响）")
    )
    return {
        "degraded": True,
        "levels": levels,
        "actions": actions,
        "affects_running_strategies": affects_running,
        "notification": notification,
    }


# ======================================================================
# 容量演进（PRD 18.1）
# ======================================================================
class CapacityLevel(str, Enum):
    """容量级别 L0–L4。"""

    PILOT = "L0"
    TEAM = "L1"
    COMPANY = "L2"
    MULTI_FAMILY = "L3"
    MULTI_ENTITY = "L4"


@dataclass(frozen=True)
class CapacityStage:
    """一个容量级别。"""

    level: CapacityLevel
    researchers: int
    backtests_per_day: int
    strategy_families: int
    trigger: str
    change: str
    #: **不要改什么** —— 本级绝对不能妥协的项
    do_not_change: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level.value,
            "researchers": self.researchers,
            "backtests_per_day": self.backtests_per_day,
            "strategy_families": self.strategy_families,
            "trigger": self.trigger,
            "change": self.change,
            "do_not_change": list(self.do_not_change),
        }


#: 四项不可妥协的东西（PRD 18.1）
IMMUTABLE_ASPECTS: tuple[str, ...] = (
    "data_model",          # 数据模型（五元组与 trial_index 必须在）
    "gate_semantics",      # 门禁语义（松紧可调，语义不能变）
    "isolation_topology",  # 隔离形态（物理隔离不能退化为逻辑）
    "ledger_structure",    # 账本结构（append-only 不可逆）
)

#: 容量演进矩阵（PRD 18.1）
CAPACITY_STAGES: tuple[CapacityStage, ...] = (
    CapacityStage(
        level=CapacityLevel.PILOT,
        researchers=5, backtests_per_day=50, strategy_families=1,
        trigger="起步",
        change="单机可跑（docker-compose）；门禁简化为 G0/G2/G3",
        do_not_change=("data_model",),
    ),
    CapacityStage(
        level=CapacityLevel.TEAM,
        researchers=20, backtests_per_day=300, strategy_families=2,
        trigger="试点通过",
        change="计算集群化；队列与优先级；缓存层",
        do_not_change=("data_model", "gate_semantics"),
    ),
    CapacityStage(
        level=CapacityLevel.COMPANY,
        researchers=50, backtests_per_day=600, strategy_families=4,
        trigger="团队验证",
        change="多租户；预算四级；看板",
        do_not_change=("data_model", "gate_semantics", "ledger_structure"),
    ),
    CapacityStage(
        level=CapacityLevel.MULTI_FAMILY,
        researchers=100, backtests_per_day=1500, strategy_families=8,
        trigger="业务扩张",
        change="分域部署扩容；归因流水线并行化；成本分账",
        do_not_change=IMMUTABLE_ASPECTS,
    ),
)


class CapacityGuard:
    """扩容守卫（PRD 18.1）。

    每次扩容都必须显式声明"没有改动这四项"，否则拒绝通过 ——
    **因为这类妥协会让治理静默失效，而且失效时没有任何告警。**
    """

    def __init__(self, *, stages: Sequence[CapacityStage] = CAPACITY_STAGES) -> None:
        self._stages = {s.level: s for s in stages}

    def stage(self, level: CapacityLevel) -> CapacityStage:
        stage = self._stages.get(level)
        if stage is None:
            raise ValidationError(
                f"未知容量级别: {level.value}", reason_code="invalid_argument"
            )
        return stage

    def assert_not_weakened(
        self,
        level: CapacityLevel,
        *,
        changed_aspects: Sequence[str] = (),
    ) -> None:
        """断言本次扩容没有触碰不可妥协项。"""
        stage = self.stage(level)
        forbidden = set(stage.do_not_change) & set(changed_aspects)
        if forbidden:
            raise ValidationError(
                f"扩容到 {level.value} 不得改动: {sorted(forbidden)}"
                "（PRD 18.1：妥协会让治理静默失效且无告警）",
                reason_code=ReasonCode.INVALID_ARGUMENT,
                level=level.value,
                forbidden=sorted(forbidden),
            )

    def next_stage(self, level: CapacityLevel) -> CapacityStage | None:
        order = [
            CapacityLevel.PILOT, CapacityLevel.TEAM,
            CapacityLevel.COMPANY, CapacityLevel.MULTI_FAMILY,
        ]
        try:
            idx = order.index(level)
        except ValueError:
            return None
        if idx + 1 >= len(order):
            return None
        return self._stages.get(order[idx + 1])

    @property
    def stages(self) -> tuple[CapacityStage, ...]:
        return tuple(self._stages.values())
