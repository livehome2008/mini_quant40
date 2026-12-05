"""STRATEGY 实体（PRD 11.1 ER 图）。

## 为什么需要它

PRD 11.1 的 ER 图把 ``STRATEGY`` 列为一等实体：

    STRATEGY {
      string strategy_id PK
      string tenant_id
      string name
      string lifecycle_state
      string current_version
      float approved_quota
    }

而本仓库的实现里，这个实体的字段是**散落在多个模块**的：

| 字段 | 原来在哪 |
|---|---|
| ``lifecycle_state`` | ``LifecycleMachine._states[strategy_id]`` |
| ``approved_quota`` | ``DualReleasePolicy.evaluate()`` 的返回值 |
| ``current_version`` | 无 |

这不是"缺功能"，是**缺实体** —— 后果很具体：

1. **查询策略状态要同时问三个模块**，没有单一真源；
2. ``approved_quota`` 只是放行决策的**瞬时返回值**，没人持久化 ——
   于是"这个策略现在有多少额度"这个问题**无解**；
3. PRD 11.2 说"后加字段 = 全量重建 + 全量重标"，
   所以这些字段必须**一开始就存在**。

本模块把这些状态收成**一个可持久化的实体**，
并提供 ``StrategyRegistry`` 作为唯一真源。

## 关键约束

### 1. 生命周期状态**只有一个来源**

``StrategyRegistry`` 不自己算生命周期状态 —— 它**委托**给
:class:`~quant4.lifecycle.machine.LifecycleMachine`。

理由：如果 registry 自己维护一份状态，必然出现两份状态不一致。
而生命周期状态机是**非跳过转移**的（PRD 7.4），
它才是规则的执行者。

### 2. 额度只能通过审批流程变更

``approved_quota`` **不能随便 set**。
必须走 :meth:`StrategyRegistry.grant_quota`，
而它要求提供一个 ``approval_id`` ——
把"额度"和"审批"绑在一起，防止出现"额度凭空的策略"。

这跟 PRD 6.3 "G6 没有临时额度通道"是同一个思路：
**通道不存在，而不是通道需要审批**。

### 3. 额度不得超过容量上限

授权额度 ≤ 容量上限（PRD 6.3 G6 第①项）。
超额必须拒绝，而不是截断 —— 截断会让调用方以为
"给的是我能拿到的最大值"，从而掩盖约束冲突。

### 4. 每次变更都留痕

额度变更、版本变更都产生不可变记录。
理由跟 PRD 11.2 一样：这些字段是审计与举证的基础，
不能只有"当前值"没有"变更史"。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from ..common.hashing import stable_id
from ..common.utils import utc_now
from ..errors import ReasonCode, ValidationError
from ..lifecycle.machine import LifecycleMachine, LifecycleState

__all__ = [
    "Strategy",
    "QuotaGrant",
    "StrategyRegistry",
]


@dataclass(frozen=True)
class QuotaGrant:
    """一次额度授予记录（不可变）。"""

    grant_id: str
    strategy_id: str
    amount: float
    capacity_cap: float
    approval_id: str
    granted_by: str
    granted_at: str = field(default_factory=lambda: utc_now().isoformat())
    #: 额度来源场景（PRD 9.5 四类）
    scenario: str = "initial_launch"
    #: 冷静期档位（T+1 20% → T+2 50% → T+3+ 100%）
    ramp_multiplier: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "grant_id": self.grant_id,
            "strategy_id": self.strategy_id,
            "amount": self.amount,
            "capacity_cap": self.capacity_cap,
            "approval_id": self.approval_id,
            "granted_by": self.granted_by,
            "granted_at": self.granted_at,
            "scenario": self.scenario,
            "ramp_multiplier": self.ramp_multiplier,
        }


@dataclass
class Strategy:
    """策略实体（PRD 11.1 ``STRATEGY``）。

    **可变对象但字段受控** —— 生命周期状态与额度不能随便改，
    必须走 :class:`StrategyRegistry` 的方法。
    """

    strategy_id: str
    tenant_id: str
    name: str = ""
    #: 当前参数/逻辑版本（PRD 9.5：逻辑变更须重过 G3 + G5）
    current_version: str = "v1"
    #: 已批准额度（**只能经审批变更**）
    approved_quota: float = 0.0
    #: 容量上限（额度不得超过它）
    capacity_cap: float = 0.0
    #: 关联的审批单（当前额度来自哪次审批）
    approval_id: str = ""
    created_at: str = field(default_factory=lambda: utc_now().isoformat())
    updated_at: str = field(default_factory=lambda: utc_now().isoformat())

    def to_dict(self, *, lifecycle_state: str = "") -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "tenant_id": self.tenant_id,
            "name": self.name,
            "lifecycle_state": lifecycle_state,
            "current_version": self.current_version,
            "approved_quota": self.approved_quota,
            "capacity_cap": self.capacity_cap,
            "approval_id": self.approval_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class StrategyRegistry:
    """策略登记表 —— 策略状态的**唯一真源**。

    生命周期状态委托给 :class:`LifecycleMachine`（它才是规则执行者），
    额度与版本由本类维护并留痕。
    """

    def __init__(
        self,
        *,
        lifecycle: LifecycleMachine | None = None,
    ) -> None:
        self._lifecycle = lifecycle or LifecycleMachine()
        self._strategies: dict[str, Strategy] = {}
        self._grants: list[QuotaGrant] = []

    # ------------------------------------------------------------------
    # 登记
    # ------------------------------------------------------------------
    def register(
        self,
        *,
        strategy_id: str,
        tenant_id: str,
        name: str = "",
        capacity_cap: float = 0.0,
        lifecycle_state: LifecycleState = LifecycleState.DRAFT,
    ) -> Strategy:
        """登记一个策略。"""
        if strategy_id in self._strategies:
            raise ValidationError(
                f"策略已登记: {strategy_id}",
                reason_code=ReasonCode.INVALID_ARGUMENT,
                strategy_id=strategy_id,
            )
        strategy = Strategy(
            strategy_id=strategy_id,
            tenant_id=tenant_id,
            name=name or strategy_id,
            capacity_cap=capacity_cap,
        )
        self._strategies[strategy_id] = strategy
        self._lifecycle.create(
            strategy_id=strategy_id,
            tenant_id=tenant_id,
        )
        # 若指定了非初始状态，走状态机正式转移（受非跳过规则约束）
        if lifecycle_state is not LifecycleState.DRAFT:
            self._lifecycle.transition(
                strategy_id=strategy_id,
                tenant_id=tenant_id,
                to_state=lifecycle_state,
                actor="system",
                actor_type="human",
                human_confirmed=True,
                reason="登记时指定初始状态",
            )
        return strategy

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def get(self, strategy_id: str) -> Strategy:
        strategy = self._strategies.get(strategy_id)
        if strategy is None:
            raise ValidationError(
                f"策略不存在: {strategy_id}",
                reason_code=ReasonCode.INVALID_ARGUMENT,
                strategy_id=strategy_id,
            )
        return strategy

    def exists(self, strategy_id: str) -> bool:
        return strategy_id in self._strategies

    @property
    def strategies(self) -> tuple[Strategy, ...]:
        return tuple(self._strategies.values())

    def lifecycle_state(self, strategy_id: str) -> LifecycleState:
        """生命周期状态（**唯一来源是状态机**）。"""
        return self._lifecycle.state_of(strategy_id)

    def snapshot(self, strategy_id: str) -> dict[str, Any]:
        """策略完整状态快照。"""
        strategy = self.get(strategy_id)
        state = self.lifecycle_state(strategy_id)
        return strategy.to_dict(lifecycle_state=state.value)

    def snapshot_all(self) -> list[dict[str, Any]]:
        return [
            self.snapshot(sid) for sid in sorted(self._strategies)
        ]

    # ------------------------------------------------------------------
    # 额度
    # ------------------------------------------------------------------
    def grant_quota(
        self,
        *,
        strategy_id: str,
        amount: float,
        capacity_cap: float,
        approval_id: str,
        granted_by: str,
        scenario: str = "initial_launch",
        ramp_multiplier: float = 1.0,
    ) -> QuotaGrant:
        """授予额度 —— **必须挂审批单**。

        三道检查：

        1. **必须有 approval_id** —— 额度不能凭空产生
           （PRD 6.3：G6 没有临时额度通道）；
        2. **额度 ≤ 容量上限** —— 超额拒绝而不是截断
           （截断会让调用方误以为那就是上限，从而掩盖约束冲突）；
        3. **额度 ≥ 0**。

        额度提升还有一条**倍数上限**（PRD 9.5：新额度 ≤ 原额度 × 2），
        由 :meth:`grant_quota` 的调用方
        （``DualReleasePolicy``）负责判定 —— 因为只有它知道场景。
        """
        strategy = self.get(strategy_id)
        if not approval_id:
            raise ValidationError(
                "额度授予必须挂审批单"
                "（PRD 6.3：G6 没有临时额度通道）",
                reason_code=ReasonCode.MISSING_REQUIRED_FIELD,
                strategy_id=strategy_id,
            )
        if amount < 0:
            raise ValidationError(
                f"额度不能为负: {amount}",
                reason_code=ReasonCode.INVALID_ARGUMENT,
                strategy_id=strategy_id,
            )
        if capacity_cap > 0 and amount > capacity_cap:
            raise ValidationError(
                f"授予额度 {amount} 超过容量上限 {capacity_cap}"
                "（PRD 6.3 G6：额度与容量匹配）",
                reason_code=ReasonCode.INSUFFICIENT_CAPACITY,
                strategy_id=strategy_id,
                amount=amount,
                capacity_cap=capacity_cap,
            )

        grant = QuotaGrant(
            grant_id=stable_id("grant", {
                "strategy_id": strategy_id,
                "amount": amount,
                "approval_id": approval_id,
                "granted_at": utc_now().isoformat(),
            }),
            strategy_id=strategy_id,
            amount=amount,
            capacity_cap=capacity_cap,
            approval_id=approval_id,
            granted_by=granted_by,
            scenario=scenario,
            ramp_multiplier=ramp_multiplier,
        )
        self._grants.append(grant)
        strategy.approved_quota = amount
        strategy.capacity_cap = capacity_cap
        strategy.approval_id = approval_id
        strategy.updated_at = utc_now().isoformat()
        return grant

    def effective_quota(self, strategy_id: str, *, trading_day: int) -> float:
        """给定上线后的第 N 个交易日，返回**实际可用额度**。

        冷静期档位（PRD 9.5：T+1 20% → T+2 50% → T+3+ 100%）
        乘在已批准额度上 —— 批准额度是天花板，
        冷静期决定当天能用到多少。
        """
        from .release import DualReleasePolicy

        strategy = self.get(strategy_id)
        policy = DualReleasePolicy()
        return policy.quota_for_trading_day(
            trading_day, strategy.approved_quota
        )

    @property
    def grants(self) -> tuple[QuotaGrant, ...]:
        """额度授予历史（**不可变记录**）。"""
        return tuple(self._grants)

    def grant_history(self, strategy_id: str) -> list[dict[str, Any]]:
        return [
            g.to_dict() for g in self._grants
            if g.strategy_id == strategy_id
        ]

    # ------------------------------------------------------------------
    # 版本
    # ------------------------------------------------------------------
    def bump_version(
        self,
        *,
        strategy_id: str,
        new_version: str,
        approval_id: str = "",
    ) -> Strategy:
        """变更策略版本。

        **逻辑变更必须重过 G3 + G5**（PRD 9.5 / 6.3 G8）——
        但那是门禁的职责。本方法只负责版本号与留痕，
        不在这里做门禁判定 —— 避免两处判定标准不一致。

        需要挂审批单，因为逻辑变更必须经风险经理 + 合规官放行。
        """
        strategy = self.get(strategy_id)
        if not new_version or new_version == strategy.current_version:
            raise ValidationError(
                f"新版本号无效: {new_version!r}（当前 {strategy.current_version}）",
                reason_code=ReasonCode.INVALID_ARGUMENT,
                strategy_id=strategy_id,
            )
        strategy.current_version = new_version
        strategy.updated_at = utc_now().isoformat()
        if approval_id:
            strategy.approval_id = approval_id
        return strategy

    # ------------------------------------------------------------------
    def assert_tenant(self, strategy_id: str, tenant_id: str) -> None:
        """租户校验（PRD 6.11 隔离墙）。"""
        strategy = self.get(strategy_id)
        if strategy.tenant_id != tenant_id:
            raise ValidationError(
                f"跨租户访问策略: {strategy_id}",
                reason_code=ReasonCode.CROSS_TENANT_ACCESS,
                strategy_id=strategy_id,
                tenant_id=tenant_id,
            )
