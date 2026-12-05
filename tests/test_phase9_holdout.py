"""Holdout 盲测区测试（PRD 8.6 / OP-3 / L2）。

重点验证：开盒限额是硬约束；盲测数据对研究员不可见；票据一次性。
"""

from __future__ import annotations

import pytest

from quant4.errors import ValidationError
from quant4.overfit.holdout import (
    ANNUAL_BLIND_BOX_LIMIT,
    OOS_IS_MIN,
    HoldoutPeriod,
    HoldoutRegistry,
)


class TestBlindBoxLimit:
    def test_default_annual_limit_is_three(self) -> None:
        assert ANNUAL_BLIND_BOX_LIMIT == 3

    def test_can_issue_up_to_limit(self) -> None:
        registry = HoldoutRegistry()
        for i in range(3):
            registry.issue_ticket(
                researcher="研究员A", hypothesis_id=f"h{i}", year=2026
            )
        # 领票不消耗额度
        assert registry.used_boxes("研究员A", 2026) == 0
        assert registry.remaining_boxes("研究员A", 2026) == 3

    def test_exceeding_limit_rejected(self) -> None:
        """第 4 次开盒直接拒绝 —— 不做『下次提醒』。"""
        registry = HoldoutRegistry()
        tickets = [
            registry.issue_ticket(
                researcher="研究员A", hypothesis_id=f"h{i}", year=2026
            )
            for i in range(4)
        ]
        # 前三次正常开盒
        for t in tickets[:3]:
            registry.open_box(
                ticket_id=t.ticket_id, oos_sharpe=1.0, is_sharpe=1.0
            )
        assert registry.used_boxes("研究员A", 2026) == 3
        assert registry.remaining_boxes("研究员A", 2026) == 0
        # 第 4 次开盒被拒
        with pytest.raises(ValidationError) as exc:
            registry.open_box(
                ticket_id=tickets[3].ticket_id, oos_sharpe=1.0, is_sharpe=1.0
            )
        assert "开盒次数" in str(exc.value)

    def test_limit_is_per_researcher(self) -> None:
        registry = HoldoutRegistry()
        for i in range(3):
            t = registry.issue_ticket(
                researcher="研究员A", hypothesis_id=f"h{i}", year=2026
            )
            registry.open_box(
                ticket_id=t.ticket_id, oos_sharpe=1.0, is_sharpe=1.0
            )
        # 另一个研究员不受影响
        registry.issue_ticket(
            researcher="研究员B", hypothesis_id="h0", year=2026
        )
        assert registry.remaining_boxes("研究员B", 2026) == 3

    def test_limit_is_per_year(self) -> None:
        registry = HoldoutRegistry()
        for i in range(3):
            t = registry.issue_ticket(
                researcher="研究员A", hypothesis_id=f"h{i}", year=2026
            )
            registry.open_box(
                ticket_id=t.ticket_id, oos_sharpe=1.0, is_sharpe=1.0
            )
        # 次年重置
        registry.issue_ticket(
            researcher="研究员A", hypothesis_id="h0", year=2027
        )
        assert registry.remaining_boxes("研究员A", 2027) == 3


class TestBlindBoxVerdict:
    def test_pass_when_ratio_above_threshold(self) -> None:
        registry = HoldoutRegistry()
        ticket = registry.issue_ticket(
            researcher="A", hypothesis_id="h1", year=2026
        )
        verdict = registry.open_box(
            ticket_id=ticket.ticket_id, oos_sharpe=1.2, is_sharpe=1.0
        )
        assert verdict.passed
        assert verdict.oos_is_ratio == pytest.approx(1.2)
        assert verdict.reason

    def test_fail_when_ratio_below_threshold(self) -> None:
        """OOS/IS < 0.5 → 样本外衰减 → 归档负结果。"""
        registry = HoldoutRegistry()
        ticket = registry.issue_ticket(
            researcher="A", hypothesis_id="h1", year=2026
        )
        verdict = registry.open_box(
            ticket_id=ticket.ticket_id, oos_sharpe=0.3, is_sharpe=1.0
        )
        assert not verdict.passed
        assert "样本外衰减" in verdict.reason

    def test_ratio_exactly_at_threshold_passes(self) -> None:
        registry = HoldoutRegistry()
        ticket = registry.issue_ticket(
            researcher="A", hypothesis_id="h1", year=2026
        )
        verdict = registry.open_box(
            ticket_id=ticket.ticket_id, oos_sharpe=0.5, is_sharpe=1.0
        )
        assert verdict.passed
        assert OOS_IS_MIN == 0.5

    def test_ticket_is_consumed_after_open(self) -> None:
        """票据一次性 —— 防止反复试探盲测集。"""
        registry = HoldoutRegistry()
        ticket = registry.issue_ticket(
            researcher="A", hypothesis_id="h1", year=2026
        )
        registry.open_box(
            ticket_id=ticket.ticket_id, oos_sharpe=1.0, is_sharpe=1.0
        )
        assert registry.get_ticket(ticket.ticket_id).consumed
        with pytest.raises(ValidationError):
            registry.open_box(
                ticket_id=ticket.ticket_id, oos_sharpe=1.5, is_sharpe=1.0
            )

    def test_unknown_ticket_rejected(self) -> None:
        registry = HoldoutRegistry()
        with pytest.raises(ValidationError):
            registry.open_box(
                ticket_id="bb_missing", oos_sharpe=1.0, is_sharpe=1.0
            )


class TestHoldoutVisibility:
    def test_holdout_period_registered_and_hidden(self) -> None:
        registry = HoldoutRegistry()
        pid = registry.register_holdout_period(
            start="2025-01-01", end="2026-06-30"
        )
        assert pid in registry.hidden_period_ids()

    def test_researcher_cannot_see_holdout(self) -> None:
        """盲测区对研究员不可见。"""
        registry = HoldoutRegistry()
        registry.register_holdout_period(start="2025-01-01", end="2026-06-30")
        visible = registry.visible_periods(researcher="研究员A")
        assert all(
            p["period_type"] == HoldoutPeriod.IN_SAMPLE.value for p in visible
        )
        assert not any(
            p.get("period_id") in registry.hidden_period_ids() for p in visible
        )


class TestRollingWindow:
    def test_oldest_year_moves_to_dev_set(self) -> None:
        """最老的 1 年转为开发集。"""
        registry = HoldoutRegistry()
        registry.register_holdout_period(
            start="2024-01-01", end="2024-12-31", period_id="old"
        )
        result = registry.roll_window(year=2026, retiring_periods=["old"])
        assert "old" in result["retired_to_dev"]
        assert "old" not in registry.hidden_period_ids()

    def test_new_year_rolls_into_holdout(self) -> None:
        """新的 1 年进盲测。"""
        registry = HoldoutRegistry()
        result = registry.roll_window(year=2026, incoming_periods=["new"])
        assert "new" in result["rolled_into_holdout"]
        assert "new" in registry.hidden_period_ids()

    def test_roll_keeps_holdout_window_size(self) -> None:
        registry = HoldoutRegistry()
        for i in range(18):
            registry.register_holdout_period(
                start=f"2025-{i + 1:02d}-01", end="2025-12-31", period_id=f"p{i}"
            )
        result = registry.roll_window(
            year=2026, retiring_periods=["p0"], incoming_periods=["pnew"]
        )
        assert len(result["holdout_period_ids"]) == 18
