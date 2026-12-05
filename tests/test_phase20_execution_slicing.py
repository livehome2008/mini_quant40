"""A8 执行算法切片测试（PRD 5.8）。

核心命题：
- **数量守恒** —— 切片数量之和必须等于原数量（硬检查）；
- **不得修改数量/价格** —— 子单校验必须能抓到篡改；
- **子单需各自授权** —— 父单授权是单次用后即焚的；
- **POV 无市场量 → 显式失败** —— 不能算出假的参与率。
"""

from __future__ import annotations

import pytest

from quant4.agents.execution_agent import ExecutionAgent, build_order_spec
from quant4.agents.execution_slicing import (
    ExecutionSlicer,
    SliceContext,
    SlicingError,
    SlicingPlan,
    largest_remainder_split,
)
from quant4.harness.order_firewall import AlgoType, PriceType, Side


def _order(qty=1000, algo=AlgoType.TWAP, price=10.0):
    return build_order_spec(
        tenant_id="t1", strategy_id="s1", account_id="a1",
        symbol="600000", side=Side.BUY, qty=qty,
        price_type=PriceType.LIMIT, limit_price=price, algo=algo,
    )


# ======================================================================
# 整数分解
# ======================================================================
class TestLargestRemainderSplit:
    def test_exact_division(self) -> None:
        assert largest_remainder_split(1000, [1, 1, 1, 1]) == [250, 250, 250, 250]

    def test_indivisible_preserves_total(self) -> None:
        """**总和必须精确等于 total**。"""
        parts = largest_remainder_split(1001, [1, 1, 1, 1])
        assert sum(parts) == 1001
        assert parts == [251, 250, 250, 250]

    def test_weighted_split_respects_weights(self) -> None:
        parts = largest_remainder_split(1000, [1, 3])
        assert sum(parts) == 1000
        assert parts[1] > parts[0] * 2

    def test_zero_total(self) -> None:
        assert largest_remainder_split(0, [1, 1]) == [0, 0]

    def test_negative_total_rejected(self) -> None:
        with pytest.raises(SlicingError):
            largest_remainder_split(-1, [1])

    def test_empty_weights_rejected(self) -> None:
        with pytest.raises(SlicingError):
            largest_remainder_split(100, [])

    def test_zero_weight_sum_rejected(self) -> None:
        with pytest.raises(SlicingError):
            largest_remainder_split(100, [0, 0])

    def test_deviation_within_one_share(self) -> None:
        """每片与理想值的偏差 ≤ 1 股。"""
        weights = [0.13, 0.27, 0.31, 0.29]
        parts = largest_remainder_split(999, weights)
        assert sum(parts) == 999
        ideal = [999 * w for w in weights]
        for p, i in zip(parts, ideal):
            assert abs(p - i) <= 1.0


# ======================================================================
# TWAP
# ======================================================================
class TestTwap:
    def test_equal_slices(self) -> None:
        plan = ExecutionSlicer().slice(
            _order(1000, AlgoType.TWAP),
            SliceContext(duration_minutes=60, slice_count=4),
        )
        assert plan.slice_count == 4
        assert [s.qty for s in plan.slices] == [250, 250, 250, 250]

    def test_equal_intervals(self) -> None:
        plan = ExecutionSlicer().slice(
            _order(1000, AlgoType.TWAP),
            SliceContext(duration_minutes=60, slice_count=4),
        )
        offsets = [s.offset_minutes for s in plan.slices]
        assert offsets == [0.0, 15.0, 30.0, 45.0]

    def test_quantity_conserved(self) -> None:
        for qty in (1, 7, 999, 1000, 1001, 12345):
            plan = ExecutionSlicer().slice(
                _order(qty, AlgoType.TWAP),
                SliceContext(duration_minutes=60, slice_count=7),
            )
            assert plan.total_qty == qty
            assert plan.quantity_conserved is True

    def test_single_slice(self) -> None:
        plan = ExecutionSlicer().slice(
            _order(500, AlgoType.TWAP), SliceContext(slice_count=1)
        )
        assert plan.slice_count == 1
        assert plan.total_qty == 500

    def test_auto_slice_count_from_duration(self) -> None:
        plan = ExecutionSlicer().slice(
            _order(600, AlgoType.TWAP), SliceContext(duration_minutes=6)
        )
        assert plan.slice_count == 6


# ======================================================================
# VWAP
# ======================================================================
class TestVwap:
    def test_follows_volume_profile(self) -> None:
        """成交多的时段切得多。"""
        profile = (1, 1, 1, 9, 1, 1)
        plan = ExecutionSlicer().slice(
            _order(1000, AlgoType.VWAP),
            SliceContext(duration_minutes=60, volume_profile=profile),
        )
        qtys = [s.qty for s in plan.slices]
        assert sum(qtys) == 1000
        assert qtys[3] > qtys[0] * 5

    def test_no_profile_degrades_to_twap(self) -> None:
        """没有分布数据 → 退化为 TWAP，但 algo 标记仍是 VWAP。"""
        plan = ExecutionSlicer().slice(
            _order(1000, AlgoType.VWAP), SliceContext(slice_count=4)
        )
        assert plan.total_qty == 1000
        assert plan.slices[0].algo is AlgoType.VWAP

    def test_negative_profile_rejected(self) -> None:
        with pytest.raises(SlicingError):
            ExecutionSlicer().slice(
                _order(1000, AlgoType.VWAP),
                SliceContext(volume_profile=(1, -1, 2)),
            )


# ======================================================================
# POV
# ======================================================================
class TestPov:
    def test_participation_computed(self) -> None:
        """参与率 = 本片数量 / 该片预期市场成交量。"""
        plan = ExecutionSlicer().slice(
            _order(1000, AlgoType.POV),
            SliceContext(
                pov_pct=0.1, expected_market_volume=100_000, slice_count=4,
            ),
        )
        assert plan.total_qty == 1000
        # 每片预期市场量 25000，250 股 → 参与率 1%
        assert all(abs(s.participation - 0.01) < 1e-9 for s in plan.slices)

    def test_missing_market_volume_fails_explicitly(self) -> None:
        """**没有市场量 → 显式失败** —— 算出的参与率是假的。"""
        with pytest.raises(SlicingError):
            ExecutionSlicer().slice(
                _order(1000, AlgoType.POV), SliceContext(pov_pct=0.1)
            )

    def test_invalid_pov_rejected(self) -> None:
        with pytest.raises(SlicingError):
            ExecutionSlicer().slice(
                _order(1000, AlgoType.POV),
                SliceContext(pov_pct=1.5, expected_market_volume=1000),
            )
        with pytest.raises(SlicingError):
            ExecutionSlicer().slice(
                _order(1000, AlgoType.POV),
                SliceContext(pov_pct=0.0, expected_market_volume=1000),
            )


# ======================================================================
# ADAPTIVE
# ======================================================================
class TestAdaptive:
    def test_participation_within_bounds(self) -> None:
        plan = ExecutionSlicer().slice(
            _order(1000, AlgoType.ADAPTIVE),
            SliceContext(
                min_participation=0.05, max_participation=0.25,
                expected_market_volume=100_000, slice_count=4,
            ),
        )
        assert plan.total_qty == 1000
        for s in plan.slices:
            assert 0.05 <= s.participation <= 0.25

    def test_invalid_bounds_rejected(self) -> None:
        with pytest.raises(SlicingError):
            ExecutionSlicer().slice(
                _order(1000, AlgoType.ADAPTIVE),
                SliceContext(min_participation=0.5, max_participation=0.1),
            )


# ======================================================================
# 子单
# ======================================================================
class TestChildOrders:
    def test_children_sum_to_parent(self) -> None:
        order = _order(1000, AlgoType.TWAP)
        slicer = ExecutionSlicer()
        plan = slicer.slice(order, SliceContext(slice_count=4))
        children = slicer.to_child_orders(order, plan)
        assert len(children) == 4
        assert sum(c.qty for c in children) == 1000

    def test_children_inherit_authorization_context(self) -> None:
        order = _order(1000, AlgoType.TWAP)
        slicer = ExecutionSlicer()
        plan = slicer.slice(order, SliceContext(slice_count=4))
        for child in slicer.to_child_orders(order, plan):
            assert child.tenant_id == order.tenant_id
            assert child.strategy_id == order.strategy_id
            assert child.account_id == order.account_id
            assert child.symbol == order.symbol
            assert child.side == order.side

    def test_each_slice_requires_separate_authorization(self) -> None:
        """**父单授权不能覆盖子单** —— 授权是单次用后即焚的。"""
        order = _order(1000, AlgoType.TWAP)
        plan = ExecutionSlicer().slice(order, SliceContext(slice_count=4))
        assert all(s.requires_separate_authorization for s in plan.slices)

    def test_price_not_modified(self) -> None:
        """PRD 5.8：❌ 修改订单数量/价格（只能按算法切片）。"""
        order = _order(1000, AlgoType.TWAP, price=12.34)
        slicer = ExecutionSlicer()
        plan = slicer.slice(order, SliceContext(slice_count=4))
        for child in slicer.to_child_orders(order, plan):
            assert child.limit_price == 12.34

    def test_tampered_price_detected(self) -> None:
        slicer = ExecutionSlicer()
        order = _order(1000, AlgoType.TWAP)
        plan = slicer.slice(order, SliceContext(slice_count=4))
        children = slicer.to_child_orders(order, plan)
        children[0].limit_price = 99.0
        with pytest.raises(SlicingError):
            slicer.validate_child_orders(order, children)

    def test_tampered_side_detected(self) -> None:
        slicer = ExecutionSlicer()
        order = _order(1000, AlgoType.TWAP)
        plan = slicer.slice(order, SliceContext(slice_count=4))
        children = slicer.to_child_orders(order, plan)
        children[0].side = Side.SELL
        with pytest.raises(SlicingError):
            slicer.validate_child_orders(order, children)

    def test_tampered_qty_detected(self) -> None:
        slicer = ExecutionSlicer()
        order = _order(1000, AlgoType.TWAP)
        plan = slicer.slice(order, SliceContext(slice_count=4))
        children = slicer.to_child_orders(order, plan)
        children[0].qty = 999
        with pytest.raises(SlicingError):
            slicer.validate_child_orders(order, children)

    def test_empty_children_rejected(self) -> None:
        slicer = ExecutionSlicer()
        order = _order(1000, AlgoType.TWAP)
        with pytest.raises(SlicingError):
            slicer.validate_child_orders(order, [])


# ======================================================================
# 数量守恒（硬检查）
# ======================================================================
class TestQuantityConservation:
    def test_violation_raises(self) -> None:
        """数量不守恒 → 抛异常（少发或多发都是严重事故）。"""
        slicer = ExecutionSlicer()
        plan = slicer.slice(
            _order(1000, AlgoType.TWAP), SliceContext(slice_count=4)
        )
        # 用 replace 构造一个被破坏的 plan（切片本身是 frozen 的，
        # 破坏只可能来自外部组装 —— 硬检查正是为这种场景准备的）
        broken = SlicingPlan(
            parent_order_id=plan.parent_order_id,
            algo=plan.algo,
            slices=list(plan.slices),
            original_qty=plan.original_qty,
            total_qty=900,
            slice_count=plan.slice_count,
        )
        with pytest.raises(SlicingError):
            slicer.assert_quantity_conserved(broken)

    def test_slices_are_immutable(self) -> None:
        """切片对象是 frozen 的 —— 防止事后被改。"""
        import dataclasses

        plan = ExecutionSlicer().slice(
            _order(1000, AlgoType.TWAP), SliceContext(slice_count=4)
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            plan.slices[0].qty = 100  # type: ignore[misc]

    def test_every_algorithm_conserves(self) -> None:
        slicer = ExecutionSlicer()
        cases = [
            (_order(1000, AlgoType.TWAP), SliceContext(slice_count=4)),
            (_order(1000, AlgoType.VWAP),
             SliceContext(volume_profile=(1, 2, 3))),
            (_order(1000, AlgoType.POV),
             SliceContext(pov_pct=0.1, expected_market_volume=50_000,
                          slice_count=3)),
            (_order(1000, AlgoType.ADAPTIVE),
             SliceContext(expected_market_volume=50_000, slice_count=5)),
        ]
        for order, ctx in cases:
            plan = slicer.slice(order, ctx)
            assert plan.total_qty == 1000, order.algo


# ======================================================================
# A8 集成
# ======================================================================
class TestExecutionAgentIntegration:
    def test_agent_exposes_slicing(self) -> None:
        agent = ExecutionAgent()
        plan = agent.slice_order(
            _order(1000, AlgoType.TWAP), SliceContext(slice_count=4)
        )
        assert plan.slice_count == 4
        assert plan.quantity_conserved

    def test_child_orders_validated(self) -> None:
        agent = ExecutionAgent()
        order = _order(1000, AlgoType.TWAP)
        children = agent.child_orders(order, SliceContext(slice_count=4))
        assert len(children) == 4
        assert sum(c.qty for c in children) == 1000

    def test_task_payload_can_drive_slicing(self) -> None:
        from quant4.agents.base import Task

        agent = ExecutionAgent()
        order = _order(1000, AlgoType.TWAP)
        result = agent.execute(Task(
            task_id="t-1", tenant_id="t1", agent_id="agent:A8",
            payload={
                "order": order.model_dump(mode="json"),
                "slice_context": {"slice_count": 4},
                "order_ids": [order.order_id],
                "algo": "twap",
                "fills": [],
            },
        ))
        assert result.ok
        slice_span = [s for s in result.spans if s.tool == "execution"]
        assert slice_span and slice_span[0].detail["slices"] == 4
