"""A5 · 监控 Agent（Monitoring Agent）。

对应 PRD 5.5：

- 职责：实时监控策略健康度；触发分级告警；**提出风控动作**；生成归因线索；
- **权限单向（Q-8）**：监控 Agent **只能减速/减仓/暂停/冻结**，
  **绝不能**加仓、调整参数、提额度、恢复策略。
  这条在 :mod:`quant4.harness.audit` 里用 ``assert_unidirectional`` 强制执行；
- 告警分级 P0–P3：P0 立即人工介入 + Kill Switch 预置；P1 人工介入；
  P2 自动降额 + 通知；P3 记录；
- **明令禁止**：❌ 静默降级 ❌ 用"暂不处理"代替告警 ❌ 自行恢复策略
  ❌ 告警文案含自由文本指令（只允许模板化）。
"""

from __future__ import annotations

from ..common.hashing import stable_id
from ..domain.base import Artifact
from ..errors import ReasonCode, ValidationError
from ..harness.audit import assert_unidirectional
from .artifacts import Alert, RiskActionArtifact
from .base import BaseAgent, Task, TraceSpan
from .deviation_metrics import (
    DEVIATION_METRICS,
    DeviationCalculator,
    DeviationObservation,
)

__all__ = [
    "ALERT_LEVELS",
    "MONITORED_METRICS",
    "DEVIATION_METRICS",
    "MonitoringAgent",
    "DeviationCalculator",
    "DeviationObservation",
]

#: 告警分级（P0 最严重）
ALERT_LEVELS = ("P0", "P1", "P2", "P3")

#: 被监控的指标与阈值（PRD 5.5）
#:
#: **四类指标**（PRD 5.5）：
#: ① 偏离 → 见 :mod:`quant4.agents.deviation_metrics`
#: ② 衰减 → ``ic_decay`` / ``turnover_spike`` / ``win_rate`` / ``crowding``
#: ③ 执行 → ``slippage_ratio`` / ``fill_rate`` / ``impact_cost``
#: ④ 异常 → ``drawdown`` / ``daily_loss`` / ``concentration`` / ``liquidity_drop``
MONITORED_METRICS: dict[str, dict[str, float]] = {
    # ② 衰减
    "ic_decay": {"warn": 0.30, "critical": 0.50},
    "turnover_spike": {"warn": 2.0, "critical": 3.0},
    "win_rate_drop": {"warn": 0.15, "critical": 0.25},
    "crowding": {"warn": 0.70, "critical": 0.85},
    # ③ 执行
    "slippage_ratio": {"warn": 1.5, "critical": 2.0},
    "fill_rate_drop": {"warn": 0.20, "critical": 0.35},
    "impact_cost": {"warn": 0.003, "critical": 0.006},
    # ④ 异常
    "drawdown": {"warn": 0.05, "critical": 0.10},
    "daily_loss": {"warn": 0.02, "critical": 0.05},
    "concentration": {"warn": 0.15, "critical": 0.25},
    "liquidity_drop": {"warn": 0.30, "critical": 0.50},
}


class MonitoringAgent(BaseAgent):
    """A5 监控 Agent。"""

    agent_id = "agent:A5"

    def __init__(
        self,
        *,
        budget_limit: int = 1000,
        deviation_calculator: DeviationCalculator | None = None,
    ) -> None:
        super().__init__(budget_limit=budget_limit)
        self._deviation_calculator = deviation_calculator or DeviationCalculator()

    # ------------------------------------------------------------------
    @property
    def deviation_calculator(self) -> DeviationCalculator:
        return self._deviation_calculator

    # ------------------------------------------------------------------
    def classify(self, metric: str, actual: float) -> tuple[str, str]:
        """按指标与阈值定级。返回 ``(level, action_taken)``。"""
        thresholds = MONITORED_METRICS.get(metric)
        if thresholds is None:
            raise ValidationError(
                f"未登记的监控指标: {metric}", reason_code=ReasonCode.INVALID_ARGUMENT
            )
        if actual >= thresholds["critical"]:
            return "P0", "escalate_to_risk_manager"
        if actual >= thresholds["warn"]:
            return "P1", "notify_requester"
        return "P3", "record_only"

    # ------------------------------------------------------------------
    def build_alert(
        self,
        *,
        tenant_id: str,
        strategy_id: str,
        metric: str,
        actual: float,
    ) -> Alert:
        """生成分级告警。"""
        level, action = self.classify(metric, actual)
        thresholds = MONITORED_METRICS[metric]
        return Alert(
            tenant_id=tenant_id,
            alert_id=stable_id("alt", {"s": strategy_id, "m": metric, "v": actual}),
            strategy_id=strategy_id,
            level=level,
            metric=metric,
            actual=actual,
            threshold=thresholds["critical"],
            action_taken=action,
            message=f"[{level}] {metric}={actual:.4f} 超阈值",
        )

    # ------------------------------------------------------------------
    def monitor_deviation(
        self,
        *,
        tenant_id: str,
        strategy_id: str,
        deviation_type: str,
        target: float,
        actual: float,
        subject: str = "",
    ) -> Alert:
        """偏离类指标告警（PRD 5.5 ①）。

        **偏离是独立的一类指标**，不是"衰减"的子集 ——
        ②③④ 描述的是已经发生的结果（滞后的），
        ① 偏离描述的是**现在的状态与预期的差距**（当期就能看出来）。

        对盘中风控来说，这个区别很关键：
        净值跳变了才知道亏了，行业超配了才知道风险暴露偏了。
        """
        observation = self._deviation_calculator.observe(
            deviation_type=deviation_type,
            target=target,
            actual=actual,
            subject=subject,
        )
        return self._deviation_alert(
            tenant_id=tenant_id,
            strategy_id=strategy_id,
            observation=observation,
        )

    # ------------------------------------------------------------------
    def monitor_positions(
        self,
        *,
        tenant_id: str,
        strategy_id: str,
        target_weights: dict[str, float],
        actual_weights: dict[str, float],
    ) -> list[Alert]:
        """逐标的偏离告警。"""
        observations = self._deviation_calculator.observe_positions(
            target_weights=target_weights,
            actual_weights=actual_weights,
        )
        return [
            self._deviation_alert(
                tenant_id=tenant_id,
                strategy_id=strategy_id,
                observation=obs,
            )
            for obs in observations
            if obs.level != "P3"
        ]

    # ------------------------------------------------------------------
    def monitor_industries(
        self,
        *,
        tenant_id: str,
        strategy_id: str,
        target_industry_weights: dict[str, float],
        actual_industry_weights: dict[str, float],
        benchmark_weights: dict[str, float] | None = None,
    ) -> list[Alert]:
        """行业偏离告警（相对基准）。"""
        observations = self._deviation_calculator.observe_industries(
            target_industry_weights=target_industry_weights,
            actual_industry_weights=actual_industry_weights,
            benchmark_weights=benchmark_weights,
        )
        return [
            self._deviation_alert(
                tenant_id=tenant_id,
                strategy_id=strategy_id,
                observation=obs,
            )
            for obs in observations
            if obs.level != "P3"
        ]

    # ------------------------------------------------------------------
    def _deviation_alert(
        self,
        *,
        tenant_id: str,
        strategy_id: str,
        observation: DeviationObservation,
    ) -> Alert:
        """把偏离观测转成告警。

        **只报 P0/P1** —— P3 是"已记录"，不打扰人
        （PRD 5.5：监控误报 ≤15%，打扰多了会疲劳）。
        """
        thresholds = DEVIATION_METRICS[observation.deviation_type]
        message = (
            f"[{observation.level}] {observation.deviation_type} "
            f"{observation.subject}: 目标 {observation.target:.4f} "
            f"实际 {observation.actual:.4f} 偏离 {observation.deviation:.2%}"
        )
        if observation.zero_target_breach:
            message += "（突破禁投池：目标为 0 却有持仓）"
        return Alert(
            tenant_id=tenant_id,
            alert_id=observation.observation_id,
            strategy_id=strategy_id,
            level=observation.level,
            metric=observation.deviation_type,
            actual=observation.deviation,
            threshold=thresholds["critical"],
            action_taken=observation.suggested_action,
            message=message,
        )

    # ------------------------------------------------------------------
    def propose_risk_action(
        self,
        *,
        tenant_id: str,
        action_type: str,
        target: str,
        reason: str,
        level: str = "L1",
        impact_estimate: float | None = None,
    ) -> RiskActionArtifact:
        """提出风控动作 —— **方向性被强制**（只有刹车，没有油门）。"""
        assert_unidirectional(action_type)
        return RiskActionArtifact(
            tenant_id=tenant_id,
            # action_id 必须覆盖理由与等级 —— 否则针对同一目标同一动作类型的
            # 多次提案会共用一个 ID，审计链上就分不清"哪一次提案被批准了"
            # （PRD 5.0 幂等契约要求内容不同则 ID 不同）。
            action_id=stable_id(
                "risk",
                {
                    "t": target,
                    "a": action_type,
                    "l": level,
                    "r": reason,
                    "i": impact_estimate,
                },
            ),
            level=level,
            action_type=action_type,
            target=target,
            reason=reason,
            impact_estimate=impact_estimate,
            requires_human_confirmation=True,
        )

    # ------------------------------------------------------------------
    def _run(self, task: Task, spans: list[TraceSpan]) -> Artifact:
        payload = task.payload
        metric = payload.get("metric")
        actual = payload.get("actual")
        if metric is None or actual is None:
            raise ValidationError(
                "payload 需要 metric 与 actual", reason_code=ReasonCode.INVALID_ARGUMENT
            )
        alert = self.build_alert(
            tenant_id=task.tenant_id,
            strategy_id=payload.get("strategy_id", "unknown"),
            metric=metric,
            actual=float(actual),
        )
        self._record_span(spans, self._span("monitor", metric=metric, ok=True))
        return alert
