"""A8 · 执行 Agent（Execution Agent）。

对应 PRD 5.8：

- 职责：把目标组合转成 ``Order Spec``；算法交易执行（TWAP/VWAP/POV）；
  实时监控执行质量；滑点归因；异常订单拦截；
- **绝对红线**：**自然语言永不成单**（PRD 9.3）。
  A8 **不持有下单凭证** —— 下单动作由 :mod:`quant4.harness.order_firewall`
  在 Schema → 风控 → 授权 → OMS 四关后执行；
- **明令禁止**：❌ 接收自由文本并转成订单 ❌ 自行调整仓位上限
  ❌ 在无授权情况下下单 ❌ 修改算法参数不留痕；
- 本模块只产出 ``OrderSpec`` 与 ``ExecutionReport``，**不接触券商接口**。
"""

from __future__ import annotations

from typing import Any, Sequence

from ..common.enums import Domain
from ..domain.base import Artifact
from ..errors import ReasonCode, ValidationError
from ..harness.order_firewall import AlgoType, OrderSpec, PriceType, Side, Urgency
from .artifacts import ExecutionReport, Fill
from .base import BaseAgent, Task, TraceSpan
from .execution_slicing import (
    ExecutionSlicer,
    SliceContext,
    SlicingPlan,
)

__all__ = ["ExecutionAgent", "build_order_spec"]


def build_order_spec(
    *,
    tenant_id: str,
    strategy_id: str,
    account_id: str,
    symbol: str,
    side: Side,
    qty: int,
    price_type: PriceType = PriceType.LIMIT,
    limit_price: float | None = None,
    algo: AlgoType = AlgoType.TWAP,
    urgency: Urgency = Urgency.NORMAL,
) -> OrderSpec:
    """构造枚举化订单 —— 只能由结构化参数构造，无自由文本入口。"""
    return OrderSpec(
        tenant_id=tenant_id,
        strategy_id=strategy_id,
        account_id=account_id,
        symbol=symbol,
        side=side,
        qty=qty,
        price_type=price_type,
        limit_price=limit_price,
        algo=algo,
        urgency=urgency,
        domain=Domain.PROD,
    )


class ExecutionAgent(BaseAgent):
    """A8 执行 Agent。"""

    agent_id = "agent:A8"

    def __init__(
        self,
        *,
        budget_limit: int = 500,
        slicer: ExecutionSlicer | None = None,
    ) -> None:
        super().__init__(budget_limit=budget_limit)
        self._slicer = slicer or ExecutionSlicer()

    # ------------------------------------------------------------------
    @property
    def slicer(self) -> ExecutionSlicer:
        return self._slicer

    # ------------------------------------------------------------------
    def slice_order(
        self,
        order: OrderSpec,
        context: SliceContext | None = None,
    ) -> SlicingPlan:
        """按算法把订单切成子单（PRD 5.8 拆单执行）。

        **A8 的权限边界**：只按算法切片，
        不改数量、不改价格、不生成意图、不选标的。
        """
        return self._slicer.slice(order, context)

    # ------------------------------------------------------------------
    def child_orders(
        self,
        order: OrderSpec,
        context: SliceContext | None = None,
    ) -> list[OrderSpec]:
        """切片并转成**独立子订单**。

        每个子单都要**独立走订单防火墙四关** ——
        父订单的授权是单次用后即焚的，不能覆盖子单。
        """
        plan = self.slice_order(order, context)
        children = self._slicer.to_child_orders(order, plan)
        self._slicer.validate_child_orders(order, children)
        return children

    # ------------------------------------------------------------------
    def build_execution_report(
        self,
        *,
        tenant_id: str,
        order_ids: Sequence[str],
        algo: str,
        fills: Sequence[dict],
        slippage_decomposition: dict[str, float],
        unfilled_reasons: dict[str, str],
    ) -> ExecutionReport:
        """构造执行报告。"""
        fill_artifacts = [
            Fill(
                tenant_id=tenant_id,
                order_id=f.get("order_id", ""),
                ts=f.get("ts", ""),
                symbol=f.get("symbol", ""),
                side=f.get("side", ""),
                price=float(f.get("price", 0.0)),
                qty=int(f.get("qty", 0)),
                slippage=float(f.get("slippage", 0.0)),
            )
            for f in fills
        ]
        total_qty = sum(f.qty for f in fill_artifacts)
        filled_qty = total_qty
        intended = filled_qty + sum(
            int(v) for v in unfilled_reasons.values() if str(v).isdigit()
        )
        fill_rate = (filled_qty / intended) if intended else 1.0
        return ExecutionReport(
            tenant_id=tenant_id,
            order_ids=list(order_ids),
            algo=algo,
            fills=fill_artifacts,
            slippage_decomposition=dict(slippage_decomposition),
            unfilled_reasons=dict(unfilled_reasons),
            fill_rate=min(1.0, fill_rate),
        )

    # ------------------------------------------------------------------
    def _run(self, task: Task, spans: list[TraceSpan]) -> Artifact:
        payload = task.payload
        # --- 拆单（PRD 5.8）---
        # 订单已授权且给了算法上下文 → 先切片
        slice_plan: SlicingPlan | None = None
        order_payload = payload.get("order")
        if order_payload:
            order = OrderSpec(**order_payload)
            ctx = SliceContext(**payload.get("slice_context", {}))
            slice_plan = self.slice_order(order, ctx)

        report = self.build_execution_report(
            tenant_id=task.tenant_id,
            order_ids=payload.get("order_ids", []),
            algo=payload.get("algo", "twap"),
            fills=payload.get("fills", []),
            slippage_decomposition=payload.get("slippage_decomposition", {}),
            unfilled_reasons=payload.get("unfilled_reasons", {}),
        )
        self._record_span(
            spans,
            self._span(
                "execution",
                orders=len(report.order_ids),
                slices=slice_plan.slice_count if slice_plan else 0,
                ok=True,
            ),
        )
        return report
