"""自治分级策略（L0–L3）与 action_type 白名单。

对应 PRD 2.3：

- 自治等级由**动作类型**决定，不由模型能力决定；
- 交易类动作上限 L1（起草 Order Spec，人/确定性风控放行），**永不 L3**；
- 任何 Agent 请求超出其级别 → Harness 直接 ``BLOCK`` 并记 ``autonomy_violation``；
- 未登记的动作类型 → BLOCK。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from ..common.enums import Action, AutonomyLevel, Domain
from ..errors import AutonomyViolation, ReasonCode

__all__ = [
    "ActionType",
    "AutonomyPolicy",
    "ACTION_AUTONOMY",
    "TRADING_ACTION_TYPES",
]


class ActionType(str, Enum):
    """动作类型白名单（服务端枚举）。"""

    REPORT = "report"                  # 生成报告
    SPEC = "spec"                      # 生成结构化工件（假设卡/factor_spec）
    BACKTEST = "backtest"              # 回测
    DATA_FETCH = "data_fetch"          # 取数
    PARAM_SCAN = "param_scan"          # 参数扫描
    KNOWLEDGE_RETRIEVE = "knowledge_retrieve"
    ALERT = "alert"                    # 告警
    RISK_ACTION = "risk_action"        # 单向风控指令
    ORDER_INTENT = "order_intent"      # 起草订单意图
    PARAM_CHANGE = "param_change"      # 参数变更
    LIMIT_CHANGE = "limit_change"      # 限额变更
    STRATEGY_RESUME = "strategy_resume"  # 恢复策略
    TRADE = "trade"                    # 直接交易


#: 动作类型 → 允许的最高自治等级
ACTION_AUTONOMY: dict[ActionType, AutonomyLevel] = {
    ActionType.REPORT: AutonomyLevel.L2_CONTROLLED,
    ActionType.SPEC: AutonomyLevel.L1_DRAFT,
    ActionType.BACKTEST: AutonomyLevel.L2_CONTROLLED,
    ActionType.DATA_FETCH: AutonomyLevel.L2_CONTROLLED,
    ActionType.PARAM_SCAN: AutonomyLevel.L2_CONTROLLED,
    ActionType.KNOWLEDGE_RETRIEVE: AutonomyLevel.L2_CONTROLLED,
    ActionType.ALERT: AutonomyLevel.L0_ADVICE,
    ActionType.RISK_ACTION: AutonomyLevel.L1_DRAFT,
    ActionType.ORDER_INTENT: AutonomyLevel.L1_DRAFT,
    ActionType.PARAM_CHANGE: AutonomyLevel.L1_DRAFT,
    ActionType.LIMIT_CHANGE: AutonomyLevel.L1_DRAFT,
    ActionType.STRATEGY_RESUME: AutonomyLevel.L1_DRAFT,
    ActionType.TRADE: AutonomyLevel.L1_DRAFT,
}

#: 交易类动作（上限 L1，永不 L3）
TRADING_ACTION_TYPES = frozenset(
    {
        ActionType.ORDER_INTENT,
        ActionType.TRADE,
        ActionType.PARAM_CHANGE,
        ActionType.LIMIT_CHANGE,
        ActionType.STRATEGY_RESUME,
    }
)

#: 需要双人放行的动作
DUAL_APPROVAL_ACTIONS = frozenset(
    {
        ActionType.PARAM_CHANGE,
        ActionType.LIMIT_CHANGE,
        ActionType.STRATEGY_RESUME,
    }
)


@dataclass
class AutonomyPolicy:
    """自治策略：判定并强制执行。"""

    allowed_domains: dict[ActionType, set[Domain]] | None = None

    def max_level_for(self, action_type: ActionType) -> AutonomyLevel:
        level = ACTION_AUTONOMY.get(action_type)
        if level is None:
            raise AutonomyViolation(
                f"未登记的动作类型: {action_type}",
                reason_code=ReasonCode.AUTONOMY_VIOLATION,
            )
        return level

    def check(
        self,
        *,
        action_type: ActionType,
        requested_level: AutonomyLevel,
        domain: Domain = Domain.RESEARCH,
    ) -> AutonomyLevel:
        """校验请求是否越权；越权抛 :class:`AutonomyViolation`。"""
        if action_type not in ACTION_AUTONOMY:
            raise AutonomyViolation(
                f"未登记的动作类型: {action_type.value}",
                reason_code=ReasonCode.AUTONOMY_VIOLATION,
            )
        if requested_level is AutonomyLevel.L3_AUTONOMOUS:
            # 本系统不启用 L3
            raise AutonomyViolation(
                "L3 自治在本系统不启用",
                reason_code=ReasonCode.AUTONOMY_VIOLATION,
            )
        ceiling = ACTION_AUTONOMY[action_type]
        if requested_level.rank > ceiling.rank:
            raise AutonomyViolation(
                f"动作 {action_type.value} 最高自治等级为 {ceiling.value}，"
                f"请求 {requested_level.value} 越权",
                reason_code=ReasonCode.AUTONOMY_VIOLATION,
            )
        if action_type in TRADING_ACTION_TYPES and requested_level.rank > AutonomyLevel.L1_DRAFT.rank:
            raise AutonomyViolation(
                "交易类动作自治上限 L1（永不 L3）",
                reason_code=ReasonCode.AUTONOMY_VIOLATION,
            )
        if self.allowed_domains is not None:
            allowed = self.allowed_domains.get(action_type)
            if allowed is not None and domain not in allowed:
                raise AutonomyViolation(
                    f"动作 {action_type.value} 不允许在 {domain.value} 域执行",
                    reason_code=ReasonCode.AUTONOMY_VIOLATION,
                )
        return requested_level

    def requires_dual_approval(self, action_type: ActionType) -> bool:
        return action_type in DUAL_APPROVAL_ACTIONS

    def is_trading_action(self, action_type: ActionType) -> bool:
        return action_type in TRADING_ACTION_TYPES
