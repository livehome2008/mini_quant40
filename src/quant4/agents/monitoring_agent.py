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

from typing import Any, Mapping, Sequence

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
from .health_metrics import (
    ANOMALY_METRICS,
    DECAY_METRICS,
    EXECUTION_METRICS,
    HEALTH_METRICS,
    HealthCalculator,
    MetricCategory,
    MetricObservation,
)

__all__ = [
    "ALERT_LEVELS",
    "MONITORED_METRICS",
    "DEVIATION_METRICS",
    "DECAY_METRICS",
    "EXECUTION_METRICS",
    "ANOMALY_METRICS",
    "HEALTH_METRICS",
    "MonitoringAgent",
    "DeviationCalculator",
    "DeviationObservation",
    "HealthCalculator",
    "MetricObservation",
    "MetricCategory",
]

#: 告警分级（P0 最严重）
ALERT_LEVELS = ("P0", "P1", "P2", "P3")

#: 被监控的指标与阈值（PRD 5.5）
#:
#: **四类指标**（PRD 5.5）：
#: ① 偏离 → 见 :mod:`quant4.agents.deviation_metrics`
#: ② 衰减 → ``ic_decay`` / ``turnover_spike`` / ``win_rate_drop`` / ``crowding``
#: ③ 执行 → ``slippage_ratio`` / ``fill_rate_drop`` / ``impact_cost``
#: ④ 异常 → ``drawdown`` / ``daily_loss`` / ``concentration`` / ``liquidity_drop``
#:
#: **单一真源**：阈值定义在 :mod:`quant4.agents.health_metrics`，
#: 这里直接引用，**不重复抄一遍** ——
#: 两份表迟早会走散，而走散的那份没人会去核对。
MONITORED_METRICS: dict[str, dict[str, float]] = {
    **HEALTH_METRICS,
}


class MonitoringAgent(BaseAgent):
    """A5 监控 Agent。"""

    agent_id = "agent:A5"

    def __init__(
        self,
        *,
        budget_limit: int = 1000,
        deviation_calculator: DeviationCalculator | None = None,
        health_calculator: HealthCalculator | None = None,
    ) -> None:
        super().__init__(budget_limit=budget_limit)
        self._deviation_calculator = deviation_calculator or DeviationCalculator()
        self._health_calculator = health_calculator or HealthCalculator()

    # ------------------------------------------------------------------
    @property
    def deviation_calculator(self) -> DeviationCalculator:
        return self._deviation_calculator

    @property
    def health_calculator(self) -> HealthCalculator:
        return self._health_calculator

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
    # ② 衰减 / ③ 执行 / ④ 异常（PRD 5.5）
    # ------------------------------------------------------------------
    def monitor_decay(
        self,
        *,
        tenant_id: str,
        strategy_id: str,
        early_ic: float,
        recent_ic: float,
        early_win_rate: float,
        recent_win_rate: float,
        actual_turnover: float,
        baseline_turnover: float,
        crowding_percentile: float,
    ) -> list[Alert]:
        """衰减类监控（PRD 5.5 ②）。

        **指标由 A5 自己算** —— 不接受调用方塞一个"胜率跌幅 0.3"进来。
        理由：调用方提供的数字是**自证**，
        而衰减是"策略在悄悄失效"的唯一早期信号。
        """
        calc = self._health_calculator
        specs = (
            ("ic_decay",
             calc.ic_decay(early_ic, recent_ic),
             {"early_ic": early_ic, "recent_ic": recent_ic}),
            ("turnover_spike",
             calc.turnover_spike(actual_turnover, baseline_turnover),
             {"actual_turnover": actual_turnover,
              "baseline_turnover": baseline_turnover}),
            ("win_rate_drop",
             calc.win_rate_drop(early_win_rate, recent_win_rate),
             {"early_win_rate": early_win_rate,
              "recent_win_rate": recent_win_rate}),
            ("crowding",
             calc.crowding(crowding_percentile),
             {"crowding_percentile": crowding_percentile}),
        )
        return self._health_alerts(
            tenant_id=tenant_id, strategy_id=strategy_id, specs=specs)

    # ------------------------------------------------------------------
    def monitor_execution(
        self,
        *,
        tenant_id: str,
        strategy_id: str,
        actual_slippage: float,
        assumed_slippage: float,
        expected_fill_rate: float,
        actual_fill_rate: float,
        fills: Sequence[Any] | None = None,
    ) -> list[Alert]:
        """执行类监控（PRD 5.5 ③）。"""
        calc = self._health_calculator
        specs: list[tuple[str, float, dict[str, Any]]] = [
            ("slippage_ratio",
             calc.slippage_ratio(actual_slippage, assumed_slippage),
             {"actual_slippage": actual_slippage,
              "assumed_slippage": assumed_slippage}),
            ("fill_rate_drop",
             calc.fill_rate_drop(expected_fill_rate, actual_fill_rate),
             {"expected_fill_rate": expected_fill_rate,
              "actual_fill_rate": actual_fill_rate}),
        ]
        if fills:
            specs.append((
                "impact_cost",
                calc.impact_cost(fills),
                {"fill_count": len(fills)},
            ))
        return self._health_alerts(
            tenant_id=tenant_id, strategy_id=strategy_id, specs=specs)

    # ------------------------------------------------------------------
    def monitor_anomaly(
        self,
        *,
        tenant_id: str,
        strategy_id: str,
        peak_nav: float,
        current_nav: float,
        daily_return: float,
        weights: Mapping[str, float],
        avg_volume_before: float,
        avg_volume_now: float,
        symbol: str | None = None,
    ) -> list[Alert]:
        """异常类监控（PRD 5.5 ④）。"""
        calc = self._health_calculator
        specs: list[tuple[str, float, dict[str, Any]]] = [
            ("drawdown",
             calc.drawdown(peak_nav, current_nav),
             {"peak_nav": peak_nav, "current_nav": current_nav}),
            ("daily_loss",
             calc.daily_loss(daily_return),
             {"daily_return": daily_return}),
            ("concentration",
             calc.concentration(weights, symbol),
             {"symbol": symbol or "<max>", "n": len(weights)}),
            ("liquidity_drop",
             calc.liquidity_drop(avg_volume_before, avg_volume_now),
             {"avg_volume_before": avg_volume_before,
              "avg_volume_now": avg_volume_now}),
        ]
        return self._health_alerts(
            tenant_id=tenant_id, strategy_id=strategy_id, specs=specs)

    # ------------------------------------------------------------------
    def _health_alerts(
        self,
        *,
        tenant_id: str,
        strategy_id: str,
        specs: Sequence[tuple[str, float, dict[str, Any]]],
    ) -> list[Alert]:
        """把算好的指标转成告警（只报 P0/P1）。"""
        alerts: list[Alert] = []
        for metric, value, detail in specs:
            obs = self._health_calculator.observe(metric, value, detail=detail)
            if obs.level == "P3":
                continue
            thresholds = HEALTH_METRICS[metric]
            alerts.append(Alert(
                tenant_id=tenant_id,
                alert_id=obs.observation_id,
                strategy_id=strategy_id,
                level=obs.level,
                metric=metric,
                actual=obs.value,
                threshold=thresholds["critical"],
                action_taken=obs.suggested_action,
                message=(
                    f"[{obs.level}] {metric}={obs.value:.4f} "
                    f"超阈值 {thresholds['critical']:.4f}"
                    f"（{obs.category}）"
                ),
            ))
        return alerts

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
