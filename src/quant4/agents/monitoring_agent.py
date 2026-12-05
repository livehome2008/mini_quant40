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

__all__ = ["ALERT_LEVELS", "MONITORED_METRICS", "MonitoringAgent"]

#: 告警分级（P0 最严重）
ALERT_LEVELS = ("P0", "P1", "P2", "P3")

#: 被监控的指标与阈值（PRD 5.5）
MONITORED_METRICS: dict[str, dict[str, float]] = {
    "drawdown": {"warn": 0.05, "critical": 0.10},
    "daily_loss": {"warn": 0.02, "critical": 0.05},
    "ic_decay": {"warn": 0.30, "critical": 0.50},
    "turnover_spike": {"warn": 2.0, "critical": 3.0},
    "slippage_ratio": {"warn": 1.5, "critical": 2.0},
    "data_lag_days": {"warn": 1.0, "critical": 3.0},
}


class MonitoringAgent(BaseAgent):
    """A5 监控 Agent。"""

    agent_id = "agent:A5"

    def __init__(self, *, budget_limit: int = 1000) -> None:
        super().__init__(budget_limit=budget_limit)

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
