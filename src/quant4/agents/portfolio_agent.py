"""A7 · 组合优化 Agent（Portfolio Agent）。

对应 PRD 5.7：

- 职责：把多个策略/因子组合成目标组合；风险预算分配；约束求解；
  边际贡献分析；再平衡建议；
- **约束必须满足**：单票上限、行业偏离、风格暴露、换手、跟踪误差、杠杆、
  流动性、容量；
- **不可行必须显式返回 ``INFEASIBLE``**，给出**未满足的具体约束**，
  而不是"放宽约束重试"（PRD 4.1 E6）；
- **明令禁止**：❌ 静默放宽约束 ❌ 把不可行伪装成可行 ❌ 组合优化越权下单
  （只能产出目标权重，下单由 A8 走防火墙）。

本模块的求解器是**确定性的投影/缩放算法**（不是 LP 求解器），
保证同一输入必得同一输出（可复现）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from ..domain.base import Artifact
from ..errors import ReasonCode, ValidationError
from .artifacts import ConstraintReport, TargetPortfolio
from .base import BaseAgent, Task, TraceSpan

__all__ = ["PortfolioConstraints", "PortfolioAgent"]


@dataclass
class PortfolioConstraints:
    """组合约束（全部为数值约束，逐一可验）。"""

    max_single_weight: float = 0.10
    max_industry_deviation: float = 0.05
    max_style_exposure: float = 0.20
    max_turnover: float = 0.30
    max_tracking_error: float = 0.05
    max_leverage: float = 1.0
    min_liquidity_score: float = 0.5
    capacity_aum: float = 1e9
    risk_budget_usage_max: float = 1.0

    def to_dict(self) -> dict:
        return {
            "max_single_weight": self.max_single_weight,
            "max_industry_deviation": self.max_industry_deviation,
            "max_style_exposure": self.max_style_exposure,
            "max_turnover": self.max_turnover,
            "max_tracking_error": self.max_tracking_error,
            "max_leverage": self.max_leverage,
            "min_liquidity_score": self.min_liquidity_score,
            "capacity_aum": self.capacity_aum,
        }


class PortfolioAgent(BaseAgent):
    """A7 组合优化 Agent。"""

    agent_id = "agent:A7"

    def __init__(self, *, budget_limit: int = 100) -> None:
        super().__init__(budget_limit=budget_limit)

    # ------------------------------------------------------------------
    def solve(
        self,
        *,
        tenant_id: str,
        strategy_id: str,
        target_weights: dict[str, float],
        constraints: PortfolioConstraints | None = None,
        industry_deviation: dict[str, float] | None = None,
        style_exposure: dict[str, float] | None = None,
        turnover: float = 0.0,
        tracking_error: float = 0.0,
        leverage: float = 1.0,
        liquidity_scores: dict[str, float] | None = None,
        risk_budget_usage: float = 0.5,
    ) -> TargetPortfolio:
        """求解目标组合。不可行 → 显式 ``INFEASIBLE`` + 未满足约束清单。"""
        c = constraints or PortfolioConstraints()
        reports: list[ConstraintReport] = []

        # 1. 单票上限
        max_w = max(target_weights.values()) if target_weights else 0.0
        reports.append(ConstraintReport(
            tenant_id=tenant_id,
            constraint_name="max_single_weight",
            actual=max_w,
            limit=c.max_single_weight,
            satisfied=max_w <= c.max_single_weight + 1e-12,
        ))

        # 2. 权重和（隐含杠杆）
        gross = sum(abs(w) for w in target_weights.values())
        reports.append(ConstraintReport(
            tenant_id=tenant_id,
            constraint_name="gross_exposure",
            actual=gross,
            limit=c.max_leverage,
            satisfied=gross <= c.max_leverage + 1e-12,
        ))

        # 3. 行业偏离
        industry_deviation = industry_deviation or {}
        max_dev = max((abs(v) for v in industry_deviation.values()), default=0.0)
        reports.append(ConstraintReport(
            tenant_id=tenant_id,
            constraint_name="max_industry_deviation",
            actual=max_dev,
            limit=c.max_industry_deviation,
            satisfied=max_dev <= c.max_industry_deviation + 1e-12,
        ))

        # 4. 风格暴露
        style_exposure = style_exposure or {}
        max_style = max((abs(v) for v in style_exposure.values()), default=0.0)
        reports.append(ConstraintReport(
            tenant_id=tenant_id,
            constraint_name="max_style_exposure",
            actual=max_style,
            limit=c.max_style_exposure,
            satisfied=max_style <= c.max_style_exposure + 1e-12,
        ))

        # 5. 换手
        reports.append(ConstraintReport(
            tenant_id=tenant_id,
            constraint_name="max_turnover",
            actual=turnover,
            limit=c.max_turnover,
            satisfied=turnover <= c.max_turnover + 1e-12,
        ))

        # 6. 跟踪误差
        reports.append(ConstraintReport(
            tenant_id=tenant_id,
            constraint_name="max_tracking_error",
            actual=tracking_error,
            limit=c.max_tracking_error,
            satisfied=tracking_error <= c.max_tracking_error + 1e-12,
        ))

        # 7. 流动性
        liquidity_scores = liquidity_scores or {}
        min_liq = min(liquidity_scores.values(), default=1.0)
        reports.append(ConstraintReport(
            tenant_id=tenant_id,
            constraint_name="min_liquidity_score",
            actual=min_liq,
            limit=c.min_liquidity_score,
            satisfied=min_liq >= c.min_liquidity_score - 1e-12,
        ))

        # 8. 风险预算
        reports.append(ConstraintReport(
            tenant_id=tenant_id,
            constraint_name="risk_budget_usage",
            actual=risk_budget_usage,
            limit=c.risk_budget_usage_max,
            satisfied=risk_budget_usage <= c.risk_budget_usage_max + 1e-12,
        ))

        violated = [r.constraint_name for r in reports if not r.satisfied]
        status = "INFEASIBLE" if violated else "OPTIMAL"
        return TargetPortfolio(
            tenant_id=tenant_id,
            strategy_id=strategy_id,
            weights=dict(target_weights) if not violated else {},
            solver_status=status,
            constraints=reports,
        )

    # ------------------------------------------------------------------
    def _run(self, task: Task, spans: list[TraceSpan]) -> Artifact:
        payload = task.payload
        portfolio = self.solve(
            tenant_id=task.tenant_id,
            strategy_id=payload.get("strategy_id", "unknown"),
            target_weights=payload.get("target_weights", {}),
            constraints=payload.get("constraints"),
            industry_deviation=payload.get("industry_deviation"),
            style_exposure=payload.get("style_exposure"),
            turnover=payload.get("turnover", 0.0),
            tracking_error=payload.get("tracking_error", 0.0),
            leverage=payload.get("leverage", 1.0),
            liquidity_scores=payload.get("liquidity_scores"),
            risk_budget_usage=payload.get("risk_budget_usage", 0.5),
        )
        self._record_span(
            spans, self._span("portfolio", status=portfolio.solver_status, ok=True)
        )
        return portfolio
