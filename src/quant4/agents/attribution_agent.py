"""A4 · 归因 Agent（Attribution Agent）。

对应 PRD 5.4：

- 职责：收益归因（Brinson / 因子暴露）；风险归因；**残差分析**；
  **Agent 级归因**（本项目独有增量）；生成归因报告；
- **Agent 级归因**：把收益分解到"哪个 Agent 的哪个决策贡献了多少"——
  这是本项目相对传统平台的增量，也是把 Agent 纳入问责链的前提；
- **残差 > 5% 必须标记 ``UNEXPLAINED``** —— 不允许"平滑掉"；
- **明令禁止**：❌ 编造归因系数 ❌ 用残差冒充解释 ❌ 归因与回测用不同快照
  ❌ 在归因里夹带参数建议（那是 G8 变更门的事）。

本模块的归因计算是**确定性算术**（Brinson + 因子暴露分解），
Agent 只负责解释与生成 Agent 级归因映射。
"""

from __future__ import annotations

from typing import Any, Sequence

from ..domain.base import Artifact
from ..errors import ReasonCode, ValidationError
from .artifacts import AgentAttribution, AttributionReport
from .base import BaseAgent, Task, TraceSpan

__all__ = ["BrinsonAttribution", "AttributionAgent", "RESIDUAL_THRESHOLD"]

#: 残差披露阈值（PRD 5.4）
RESIDUAL_THRESHOLD = 0.05


class BrinsonAttribution:
    """Brinson-Fachler 归因（确定性算术）。"""

    @staticmethod
    def compute(
        *,
        portfolio_weights: dict[str, float],
        benchmark_weights: dict[str, float],
        portfolio_returns: dict[str, float],
        benchmark_returns: dict[str, float],
        total_portfolio_return: float,
        total_benchmark_return: float,
    ) -> dict[str, float]:
        """返回 ``allocation`` / ``selection`` / ``interaction`` 三项贡献。

        归属效应 = (Wp - Wb) × (Rb - Rb_total)
        选股效应 = Wb × (Rp - Rb)
        交互效应 = (Wp - Wb) × (Rp - Rb)
        """
        allocation = selection = interaction = 0.0
        for symbol in set(portfolio_weights) | set(benchmark_weights):
            wp = portfolio_weights.get(symbol, 0.0)
            wb = benchmark_weights.get(symbol, 0.0)
            rp = portfolio_returns.get(symbol, 0.0)
            rb = benchmark_returns.get(symbol, 0.0)
            allocation += (wp - wb) * (rb - total_benchmark_return)
            selection += wb * (rp - rb)
            interaction += (wp - wb) * (rp - rb)
        total = allocation + selection + interaction
        return {
            "allocation": allocation,
            "selection": selection,
            "interaction": interaction,
            "total": total,
            "active_return": total_portfolio_return - total_benchmark_return,
        }


class AttributionAgent(BaseAgent):
    """A4 归因 Agent。"""

    agent_id = "agent:A4"

    def __init__(self, *, budget_limit: int = 100) -> None:
        super().__init__(budget_limit=budget_limit)

    # ------------------------------------------------------------------
    def build_report(
        self,
        *,
        tenant_id: str,
        run_id: str,
        strategy_id: str,
        return_decomposition: dict[str, float],
        risk_decomposition: dict[str, float],
        residual: float,
        agent_level: Sequence[AgentAttribution] = (),
        confidence: float = 1.0,
    ) -> AttributionReport:
        """构造归因报告 —— 残差 > 5% 强制标记 UNEXPLAINED。"""
        unexplained = residual > RESIDUAL_THRESHOLD
        return AttributionReport(
            tenant_id=tenant_id,
            run_id=run_id,
            strategy_id=strategy_id,
            return_decomposition=dict(return_decomposition),
            risk_decomposition=dict(risk_decomposition),
            residual=residual,
            unexplained=unexplained,
            agent_level=list(agent_level),
            confidence=confidence,
        )

    # ------------------------------------------------------------------
    def attribute_to_agents(
        self,
        *,
        tenant_id: str,
        run_id: str,
        strategy_id: str,
        return_decomposition: dict[str, float],
        agent_contributions: dict[str, float],
        stage_attribution: dict[str, list[str]] | None = None,
    ) -> AttributionReport:
        """Agent 级归因：把收益分解到 Agent 的决策上。

        ``agent_contributions`` 之和必须与 ``return_decomposition["total"]`` 对齐
        （容差 1e-6），否则说明归因过程有遗漏 —— **不允许编造系数**。
        """
        total = return_decomposition.get("total", 0.0)
        contributed = sum(agent_contributions.values())
        if abs(contributed - total) > 1e-6:
            raise ValidationError(
                f"Agent 归因之和 {contributed:.8f} 与总收益 {total:.8f} 不一致："
                "归因存在遗漏或编造",
                reason_code=ReasonCode.SCHEMA_INVALID,
            )
        stage_attribution = stage_attribution or {}
        agent_level = [
            AgentAttribution(
                tenant_id=tenant_id,
                agent_id=agent_id,
                stage=",".join(stage_attribution.get(agent_id, ["unknown"])),
                confidence=1.0,
                evidence=[f"contribution={contribution:.8f}"],
                responsible=abs(contribution) > 1e-9,
            )
            for agent_id, contribution in sorted(agent_contributions.items())
        ]
        return AttributionReport(
            tenant_id=tenant_id,
            run_id=run_id,
            strategy_id=strategy_id,
            return_decomposition=dict(return_decomposition),
            risk_decomposition={},
            residual=0.0,
            unexplained=False,
            agent_level=agent_level,
        )

    # ------------------------------------------------------------------
    def _run(self, task: Task, spans: list[TraceSpan]) -> Artifact:
        payload = task.payload
        report = self.build_report(
            tenant_id=task.tenant_id,
            run_id=payload.get("run_id", "unknown"),
            strategy_id=payload.get("strategy_id", "unknown"),
            return_decomposition=payload.get("return_decomposition", {}),
            risk_decomposition=payload.get("risk_decomposition", {}),
            residual=payload.get("residual", 0.0),
            agent_level=payload.get("agent_level", []),
            confidence=payload.get("confidence", 1.0),
        )
        self._record_span(spans, self._span("attribution", ok=True))
        return report
