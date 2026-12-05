"""H8 扩展 · 双人放行与时间锁（PRD 9.5）。

对应 PRD 9.5 的四类场景：

| 场景 | 要求 |
|---|---|
| 首次上线 | 投委会双人 + 合规官签字（三人三类角色） |
| 额度提升 | 双人（风险经理 + 投委会成员），且新额度 ≤ 原额度 × 2 |
| 参数变更 | 双人；**逻辑变更额外重过 G3 + G5** |
| 策略恢复 | 单人（交易主管）+ 系统强制冷却 30 min |

以及上线冷静期（PRD 9.5）：

    T+1 首日额度 = 目标 × 20%；T+2 起逐步放开
    （20% → 50% → 100%，每档需人工确认）

设计原则：**规则是数据，不是 if-else** —— 阈值表可审计、可测试、可版本化。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

from ..common.enums import Role
from ..common.hashing import new_id, utc_now
from ..errors import (
    IllegalTransition,
    ReasonCode,
    ValidationError,
)

__all__ = [
    "ReleaseScenario",
    "ReleaseDecision",
    "DualReleasePolicy",
    "QuotaRampStep",
    "CooldownWindow",
    "COOLDOWN_SECONDS",
    "QUOTA_RAMP_SCHEDULE",
    "MAX_QUOTA_MULTIPLIER",
]

#: 策略恢复强制冷却（PRD 9.5：30 min，防"手抖恢复"）
COOLDOWN_SECONDS = 30 * 60

#: 额度提升上限倍数（PRD 9.5：新额度 ≤ 原额度 × 2）
MAX_QUOTA_MULTIPLIER = 2.0

#: 上线冷静期档位（PRD 9.5：T+1 20% → T+2 50% → T+3+ 100%）
QUOTA_RAMP_SCHEDULE: tuple[tuple[int, float], ...] = (
    (1, 0.20),
    (2, 0.50),
    (3, 1.00),
)


class ReleaseScenario(str, Enum):
    """放行场景（PRD 9.5 四类）。"""

    INITIAL_LAUNCH = "initial_launch"
    QUOTA_INCREASE = "quota_increase"
    PARAMETER_CHANGE = "parameter_change"
    STRATEGY_RESUME = "strategy_resume"


@dataclass(frozen=True)
class ReleaseDecision:
    """一次放行判定结果。"""

    decision_id: str
    scenario: ReleaseScenario
    approved: bool
    reason_code: str | None
    detail: str
    gaps: list[str] = field(default_factory=list)
    approvers: list[str] = field(default_factory=list)
    roles: list[str] = field(default_factory=list)
    granted_quota: float | None = None
    quota_multiplier_cap: float | None = None
    cooldown_seconds: int | None = None
    ramp_schedule: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "decision_id": self.decision_id,
            "scenario": self.scenario.value,
            "approved": self.approved,
            "reason_code": self.reason_code,
            "detail": self.detail,
            "gaps": list(self.gaps),
            "approvers": list(self.approvers),
            "roles": list(self.roles),
            "granted_quota": self.granted_quota,
            "quota_multiplier_cap": self.quota_multiplier_cap,
            "cooldown_seconds": self.cooldown_seconds,
            "ramp_schedule": list(self.ramp_schedule),
        }


@dataclass(frozen=True)
class QuotaRampStep:
    """冷静期的一档。"""

    trading_day: int
    multiplier: float
    requires_manual_confirmation: bool = True

    def to_dict(self) -> dict:
        return {
            "trading_day": self.trading_day,
            "multiplier": self.multiplier,
            "requires_manual_confirmation": self.requires_manual_confirmation,
        }


@dataclass(frozen=True)
class CooldownWindow:
    """冷却窗口（策略恢复强制 30 min）。"""

    strategy_id: str
    requested_at: float
    eligible_at: float

    @property
    def seconds_remaining(self) -> float:
        from ..common.utils import utc_now

        return max(0.0, self.eligible_at - utc_now().timestamp())

    def is_elapsed(self) -> bool:
        return self.seconds_remaining <= 0.0


class DualReleasePolicy:
    """双人放行与时间锁策略（PRD 9.5）。

    **所有阈值来自模块级常量** —— 可审计、可测试、可版本化。
    """

    def __init__(
        self,
        *,
        ramp_schedule: Sequence[tuple[int, float]] = QUOTA_RAMP_SCHEDULE,
        cooldown_seconds: int = COOLDOWN_SECONDS,
        max_quota_multiplier: float = MAX_QUOTA_MULTIPLIER,
    ) -> None:
        self._ramp = tuple(ramp_schedule)
        self._cooldown_seconds = cooldown_seconds
        self._max_quota_multiplier = max_quota_multiplier
        self._cooldowns: dict[str, CooldownWindow] = {}

    # ------------------------------------------------------------------
    # 冷静期
    # ------------------------------------------------------------------
    def ramp_steps(self) -> list[QuotaRampStep]:
        return [
            QuotaRampStep(trading_day=day, multiplier=mult)
            for day, mult in self._ramp
        ]

    def quota_for_trading_day(self, trading_day: int, target_quota: float) -> float:
        """给定上线后的第 N 个交易日，返回允许的额度。"""
        multiplier = 0.0
        for day, mult in self._ramp:
            if trading_day >= day:
                multiplier = mult
        return target_quota * multiplier

    def next_ramp_step(self, trading_day: int) -> QuotaRampStep | None:
        """下一档（当前档已用完、需要人工确认才能放开时返回）。"""
        for step in self.ramp_steps():
            if step.trading_day > trading_day:
                return step
        return None

    # ------------------------------------------------------------------
    # 放行判定
    # ------------------------------------------------------------------
    def evaluate(
        self,
        *,
        scenario: ReleaseScenario,
        approvers: Sequence[str],
        approver_roles: Sequence[str],
        submitted_by: str | None = None,
        current_quota: float = 0.0,
        requested_quota: float = 0.0,
        logic_change: bool = False,
        re_g3_passed: bool = False,
        re_g5_passed: bool = False,
    ) -> ReleaseDecision:
        """按场景判定放行是否成立。"""
        gaps: list[str] = []
        approver_list = [a for a in approvers if a]
        roles = [r for r in approver_roles if r]
        reason_code: str | None = None

        # 通用：审批人不得自审、不得重复
        if submitted_by and submitted_by in approver_list:
            gaps.append("审批人不可自审（提交人 ≠ 审批人）")
        if len(set(approver_list)) != len(approver_list):
            gaps.append("同一审批人不可重复计数")

        granted_quota: float | None = None
        quota_cap: float | None = None
        cooldown: int | None = None
        ramp: list[dict] = []

        if scenario is ReleaseScenario.INITIAL_LAUNCH:
            # 投委会双人 + 合规官签字（三人三类角色）
            if len(approver_list) < 2:
                gaps.append("首次上线需要投委会双人放行")
            if not any(r == Role.INVESTMENT_COMMITTEE.value for r in roles):
                gaps.append("缺少投委会成员签字")
            if not any(r == Role.COMPLIANCE_OFFICER.value for r in roles):
                gaps.append("缺少合规官签字")
            ramp = [s.to_dict() for s in self.ramp_steps()]
        elif scenario is ReleaseScenario.QUOTA_INCREASE:
            # 双人（风险经理 + 投委会成员），新额度 ≤ 原额度 × 2
            if len(approver_list) < 2:
                gaps.append("额度提升需要双人放行")
            if not any(r == Role.RISK_MANAGER.value for r in roles):
                gaps.append("缺少风险经理签字")
            if not any(r == Role.INVESTMENT_COMMITTEE.value for r in roles):
                gaps.append("缺少投委会成员签字")
            quota_cap = current_quota * self._max_quota_multiplier
            if current_quota > 0 and requested_quota > quota_cap:
                gaps.append(
                    f"新额度 {requested_quota} 超过原额度 × {self._max_quota_multiplier:.0f} "
                    f"= {quota_cap}"
                )
            granted_quota = min(requested_quota, quota_cap) if quota_cap else requested_quota
        elif scenario is ReleaseScenario.PARAMETER_CHANGE:
            # 双人；逻辑变更额外重过 G3 + G5
            if len(approver_list) < 2:
                gaps.append("参数变更需要双人放行")
            if logic_change:
                if not re_g3_passed:
                    gaps.append("逻辑变更须重过 G3（过拟合门）")
                if not re_g5_passed:
                    gaps.append("逻辑变更须重过 G5（合规门）")
        elif scenario is ReleaseScenario.STRATEGY_RESUME:
            # 单人（交易主管）+ 强制冷却 30 min
            if len(approver_list) < 1:
                gaps.append("策略恢复需要至少一名交易主管确认")
            if not any(r == Role.TRADING_SUPERVISOR.value for r in roles):
                gaps.append("策略恢复必须由交易主管确认")
            cooldown = self._cooldown_seconds

        if gaps:
            reason_code = ReasonCode.AUTONOMY_VIOLATION.value
        return ReleaseDecision(
            decision_id=new_id("rel"),
            scenario=scenario,
            approved=not gaps,
            reason_code=reason_code,
            detail="；".join(gaps) if gaps else "放行条件全部满足",
            gaps=gaps,
            approvers=list(approver_list),
            roles=list(roles),
            granted_quota=granted_quota,
            quota_multiplier_cap=quota_cap,
            cooldown_seconds=cooldown,
            ramp_schedule=ramp,
        )

    # ------------------------------------------------------------------
    # 冷却窗口
    # ------------------------------------------------------------------
    def start_cooldown(self, *, strategy_id: str, requested_at: float) -> CooldownWindow:
        """登记一次恢复请求 → 开启强制冷却窗口。"""
        window = CooldownWindow(
            strategy_id=strategy_id,
            requested_at=requested_at,
            eligible_at=requested_at + self._cooldown_seconds,
        )
        self._cooldowns[strategy_id] = window
        return window

    def cooldown_for(self, strategy_id: str) -> CooldownWindow | None:
        return self._cooldowns.get(strategy_id)

    def assert_cooldown_elapsed(self, strategy_id: str) -> None:
        """冷却未走完 → 拒绝恢复（防"手抖恢复"，PRD 9.5）。"""
        window = self._cooldowns.get(strategy_id)
        if window is None:
            raise IllegalTransition(
                "恢复策略必须先经过冷却窗口登记",
                reason_code=ReasonCode.ILLEGAL_TRANSITION,
                strategy_id=strategy_id,
            )
        if not window.is_elapsed():
            raise IllegalTransition(
                f"冷却期未结束，还需 {window.seconds_remaining:.0f}s",
                reason_code=ReasonCode.AUTONOMY_VIOLATION,
                strategy_id=strategy_id,
                seconds_remaining=window.seconds_remaining,
            )
