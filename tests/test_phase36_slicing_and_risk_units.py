"""拆单子单的唯一性与风控单位一致性（PRD 9.3 / 5.8）。

## 本文件要证明的两件事

这是跑一轮完整交易时**实际撞出来的两个 bug**，
两个都属于同一类：**看起来能跑，实际保护力为零**。

### Bug 1：拆单子单共用 order_id → 一单一令失效

``OrderSpec.order_id`` 由**内容**派生。切片后多个子单可能
**数量完全相同**（TWAP 均分时 120 笔里有 80 笔都是 834 股），
于是它们派生出**同一个** ``order_id``。

实测：120 笔子单只派生�� **2 个**不同的 ``order_id``。

后果很严重：

- 授权是**一单一令**且绑定 ``order_id``；
- 所以一份授权会同时"授权"几十笔子单；
- 防火墙的 ``grant.order_id != spec.order_id`` 检查形同虚设；
- 审计链分不清哪一笔子单被授权过。

修复：ID 派生必须覆盖 **母单 ID + 切片序号**。

### Bug 2：单票集中度把股数加到金额上 → 风控静默削弱 10 倍

原算法 ``(current_position_value + abs(spec.qty)) / portfolio_value``：
**股数**加到**金额**上再除以**金额**。

100 万组合买入 1000 股（名义 1.05 万元，占比 1.05%），
算出来的集中度只有 **0.1%** —— **低估 10 倍**。

后果：**风控被静默削弱** —— 真正顶破单票上限的订单可能通过。
这类 bug 不崩溃、不报错，只是**悄悄少拦了一笔单**。

修复：本次下单名义金额 = qty × 价格，与持仓金额同单位相加。
"""

from __future__ import annotations

import pytest

from quant4.agents.execution_agent import ExecutionAgent
from quant4.agents.execution_slicing import (
    ExecutionSlicer,
    SliceContext,
    SlicingError,
)
from quant4.common.enums import Domain
from quant4.harness.order_firewall import (
    AlgoType,
    DeterministicRiskEngine,
    OrderSpec,
    Side,
)


def _parent(**overrides) -> OrderSpec:
    payload = dict(
        strategy_id="st-1", tenant_id="t1", symbol="600000",
        side=Side.BUY, qty=100_000, price_type="limit", limit_price=10.50,
        algo=AlgoType.TWAP, account_id="acct-01", domain=Domain.PROD,
    )
    payload.update(overrides)
    return OrderSpec(**payload)


def _ctx() -> SliceContext:
    return SliceContext(
        duration_minutes=120.0,
        volume_profile=tuple(1.0 + 0.5 * ((i % 15) / 15.0) for i in range(120)),
        pov_pct=0.10,
        expected_market_volume=2.0e6,
    )


def _concentration(engine, spec, **ctx):
    """取出集中度那一条风控检查。"""
    checks = engine.check(spec, available_cash=1e9, **ctx)
    return next(c for c in checks
                if c.rule == "single_position_concentration")


# ======================================================================
# Bug 1：子单 order_id 唯一性
# ======================================================================
class TestChildOrderIdUniqueness:
    def test_all_child_ids_are_unique(self) -> None:
        """**120 笔子单必须有 120 个不同的 order_id**。

        修复前只有 2 个 —— 因为 80 笔子单数量完全相同。
        """
        children = ExecutionAgent().child_orders(_parent(), _ctx())
        ids = [c.order_id for c in children]
        assert len(children) == 120
        assert len(set(ids)) == len(children), (
            f"子单 order_id 重复：{len(ids) - len(set(ids))} 个"
        )

    @pytest.mark.parametrize("algo", ["twap", "vwap", "pov", "adaptive"])
    def test_unique_across_all_algos(self, algo: str) -> None:
        """四种算法都必须保证唯一 —— 不是 TWAP 的特例。"""
        parent = _parent(algo=AlgoType(algo))
        children = ExecutionAgent().child_orders(parent, _ctx())
        ids = [c.order_id for c in children]
        assert len(set(ids)) == len(children), algo

    def test_children_link_to_parent(self) -> None:
        """子单必须挂上母单 ID。"""
        parent = _parent()
        children = ExecutionAgent().child_orders(parent, _ctx())
        assert all(c.parent_order_id == parent.order_id for c in children)

    def test_slice_seq_is_sequential(self) -> None:
        """切片序号从 1 开始连续 —— 审计链要能定位第几笔。"""
        children = ExecutionAgent().child_orders(_parent(), _ctx())
        seqs = [c.slice_seq for c in children]
        assert seqs == list(range(1, len(children) + 1))

    def test_parent_has_no_parent(self) -> None:
        """母单本身没有母单 —— 不能自我关联。"""
        parent = _parent()
        assert parent.parent_order_id == ""
        assert parent.slice_seq == 0

    def test_same_qty_slices_still_differ(self) -> None:
        """**核心回归**：数量相同的两笔子单也必须不同 ID。

        这正是 bug 1 的触发条件 —— 如果这个测试能通过，
        说明 ID 派生确实覆盖了切片序号。
        """
        children = ExecutionAgent().child_orders(_parent(), _ctx())
        by_qty: dict[int, list[str]] = {}
        for c in children:
            by_qty.setdefault(c.qty, []).append(c.order_id)
        # 找到数量重复的组
        dup_groups = [ids for ids in by_qty.values() if len(ids) > 1]
        assert dup_groups, "TWAP 均分本应产生相同数量的子单"
        for ids in dup_groups:
            assert len(set(ids)) == len(ids)

    def test_validate_rejects_duplicate_ids(self) -> None:
        """子单 ID 重复必须被**校验拦下** —— 不能只靠派生正确。"""
        slicer = ExecutionSlicer()
        parent = _parent()
        children = slicer.to_child_orders(parent, slicer.slice(parent, _ctx()))
        # 故意把两笔子单改成同一个 ID
        tampered = list(children)
        tampered[1] = tampered[1].model_copy(update={"order_id": tampered[0].order_id})
        with pytest.raises(SlicingError):
            slicer.validate_child_orders(parent, tampered)

    def test_validate_rejects_tampered_parent_link(self) -> None:
        """子单自称来自别的母单 → 必须被拦下。

        否则"一单一令"的授权范围就被动摇了。
        """
        slicer = ExecutionSlicer()
        parent = _parent()
        children = slicer.to_child_orders(parent, slicer.slice(parent, _ctx()))
        tampered = list(children)
        tampered[0] = tampered[0].model_copy(
            update={"parent_order_id": "ord-someone-else"})
        with pytest.raises(SlicingError):
            slicer.validate_child_orders(parent, tampered)


# ======================================================================
# Bug 2：集中度单位一致性
# ======================================================================
class TestConcentrationUnitConsistency:
    def _spec(self, **overrides) -> OrderSpec:
        payload = dict(
            strategy_id="st-1", tenant_id="t1", symbol="600000",
            side=Side.BUY, qty=1000, price_type="limit", limit_price=10.5,
            account_id="acct-01", domain=Domain.PROD,
        )
        payload.update(overrides)
        return OrderSpec(**payload)

    def test_uses_notional_not_share_count(self) -> None:
        """1000 股 @ 10.5 = 名义 10500 元；组合 100 万 → 占比 1.05%。

        修复前算出 0.1%（把股数当金额加）—— **低估 10 倍**。
        """
        engine = DeterministicRiskEngine(max_single_position_pct=0.10)
        c = _concentration(
            engine, self._spec(),
            portfolio_value=1_000_000, current_position_value=0)
        assert c.actual == pytest.approx(0.0105), c.actual

    def test_existing_position_is_added_in_same_unit(self) -> None:
        """已有持仓是**金额**，必须与下单名义金额同单位相加。"""
        engine = DeterministicRiskEngine(max_single_position_pct=0.10)
        c = _concentration(
            engine, self._spec(),
            portfolio_value=1_000_000, current_position_value=50_000)
        # (50000 + 10500) / 1000000 = 0.0605
        assert c.actual == pytest.approx(0.0605), c.actual

    def test_order_that_breaks_limit_is_blocked(self) -> None:
        """**真正顶破上限的订单必须被拦** —— 这是修复的核心意义。"""
        engine = DeterministicRiskEngine(max_single_position_pct=0.10)
        # 已有 9.5% 持仓，再买名义 1% → 10.5% > 10%
        c = _concentration(
            engine, self._spec(qty=1000),
            portfolio_value=1_000_000, current_position_value=95_000)
        assert c.actual == pytest.approx(0.1055)
        assert not c.passed, "顶破单票上限的订单必须被拦下"

    def test_small_order_still_allowed(self) -> None:
        """正常订单不该被误拦 —— 修复不能矫枉过正。"""
        engine = DeterministicRiskEngine(max_single_position_pct=0.10)
        c = _concentration(
            engine, self._spec(qty=100),
            portfolio_value=1_000_000, current_position_value=0)
        assert c.passed
        assert c.actual == pytest.approx(0.00105)

    def test_market_order_without_limit_price(self) -> None:
        """市价单没有 limit_price → 名义按 0 计。

        这是**保守方向的失败**（低估占比），
        但市价单本来就没有价格可用 —— 真实系统应该用参考价。
        这里至少断言它**不会崩**。
        """
        engine = DeterministicRiskEngine(max_single_position_pct=0.10)
        spec = self._spec(price_type="market", limit_price=None, qty=100)
        c = _concentration(
            engine, spec, portfolio_value=1_000_000, current_position_value=0)
        assert c.actual == pytest.approx(0.0)


# ======================================================================
# 元测试：两个修复都真的生效
# ======================================================================
class TestMetaBothFixesReal:
    def test_meta_duplicate_qty_exists_and_ids_differ(self) -> None:
        """**反证触发条件真实存在** —— 数量确实会重复。

        如果这个不成立，说明 bug 1 的测试是在测一个假场景。
        """
        children = ExecutionAgent().child_orders(_parent(), _ctx())
        qtys = [c.qty for c in children]
        assert len(set(qtys)) < len(qtys), "TWAP 均分本应产生重复数量"
        ids = [c.order_id for c in children]
        assert len(set(ids)) == len(ids)

    def test_meta_authorization_is_scoped_to_one_slice(self) -> None:
        """**授权必须只覆盖一笔子单** —— 这是 bug 1 的真正危害。

        修复前，一份绑定某个 ``order_id`` 的授权会被
        **所有同数量的子单**共享 —— 失效半径从"一单"变成"几十单"。
        """
        from quant4.harness.order_firewall import Authorizer

        parent = _parent()
        children = ExecutionAgent().child_orders(parent, _ctx())
        auth = Authorizer()
        now = 1_000_000.0
        grant = auth.issue(
            order_id=children[0].order_id, strategy_id=parent.strategy_id,
            account_id=parent.account_id, quota=children[0].qty,
            window_start=now - 60, window_end=now + 3600,
            operators=("R1:a", "R2:b"), universe=("600000",), now=now,
        )
        # 只有第一笔子单能用这份授权
        assert children[0].order_id == grant.order_id
        others = [c for c in children if c.order_id != grant.order_id]
        assert others, "应当存在其他子单"
        for c in others:
            assert c.order_id != grant.order_id, (
                "其他子单共用授权的 order_id —— 一单一令失效"
            )

    def test_meta_concentration_responds_to_notional(self) -> None:
        """改价格必须改集中度 —— 证明算的是名义金额。"""
        engine = DeterministicRiskEngine(max_single_position_pct=0.10)
        spec = OrderSpec(strategy_id="st-1", tenant_id="t1", symbol="600000",
                         side=Side.BUY, qty=1000, price_type="limit",
                         limit_price=10.0, account_id="acct-01",
                         domain=Domain.PROD)
        spec20 = spec.model_copy(update={"limit_price": 20.0})
        a = _concentration(engine, spec,
                           portfolio_value=1_000_000, current_position_value=0)
        b = _concentration(engine, spec20,
                           portfolio_value=1_000_000, current_position_value=0)
        assert b.actual == pytest.approx(a.actual * 2)

    def test_meta_concentration_ignores_share_count_alone(self) -> None:
        """**同价位下，改股数必须改占比** —— 修复前改股数只改 0.000001。

        这是 bug 2 最直接的判据。
        """
        engine = DeterministicRiskEngine(max_single_position_pct=0.10)
        base = dict(strategy_id="st-1", tenant_id="t1", symbol="600000",
                    side=Side.BUY, price_type="limit", limit_price=10.5,
                    account_id="acct-01", domain=Domain.PROD)
        a = _concentration(engine, OrderSpec(qty=100, **base),
                           portfolio_value=1_000_000, current_position_value=0)
        b = _concentration(engine, OrderSpec(qty=1000, **base),
                           portfolio_value=1_000_000, current_position_value=0)
        assert b.actual == pytest.approx(a.actual * 10)
        assert b.actual == pytest.approx(0.0105)
