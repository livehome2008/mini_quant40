"""PRD 18.7 半年治理复审测试。

核心断言：**每项复盘都必须给出具体处置建议**，且第 4 项是事故级。
"""

from __future__ import annotations

import pytest

from quant4.harness.governance import (
    GovernanceReviewer,
    ReviewItemCode,
    ReviewVerdict,
)


@pytest.fixture()
def reviewer() -> GovernanceReviewer:
    return GovernanceReviewer()


def _finding(review, code: ReviewItemCode):
    return next(f for f in review.findings if f.code is code)


class TestHealthyReview:
    def test_all_five_items_reviewed(self, reviewer: GovernanceReviewer) -> None:
        review = reviewer.review(
            period="2026H1", gate_submitted=100, gate_rejected=70,
            false_kill_count=5, false_kill_sampled=100,
            quota_exhausted_researchers=2, total_researchers=50,
            bypassed_strategies=0,
            factor_yield_current=0.9, factor_yield_previous=0.8,
        )
        assert len(review.findings) == 5
        assert {f.code for f in review.findings} == set(ReviewItemCode)

    def test_healthy_review_passes(self, reviewer: GovernanceReviewer) -> None:
        review = reviewer.review(
            period="2026H1", gate_submitted=100, gate_rejected=70,
            false_kill_count=5, false_kill_sampled=100,
            quota_exhausted_researchers=2, total_researchers=50,
            bypassed_strategies=0,
            factor_yield_current=0.9, factor_yield_previous=0.8,
        )
        assert review.passed is True
        assert review.requires_audit is False

    def test_every_finding_has_concrete_action(self, reviewer: GovernanceReviewer) -> None:
        """处置建议必须具体 —— '需要关注'是废话。"""
        review = reviewer.review(
            period="2026H1", gate_submitted=100, gate_rejected=70,
            false_kill_count=5, false_kill_sampled=100,
            quota_exhausted_researchers=2, total_researchers=50,
            bypassed_strategies=0,
            factor_yield_current=0.9, factor_yield_previous=0.8,
        )
        for finding in review.findings:
            assert len(finding.action) > 10
            assert "需要关注" not in finding.action


class TestItem1RejectRate:
    def test_below_band_requires_action(self, reviewer: GovernanceReviewer) -> None:
        review = reviewer.review(period="2026H1", gate_submitted=100, gate_rejected=45)
        finding = _finding(review, ReviewItemCode.GATE_REJECT_RATE)
        assert finding.verdict is ReviewVerdict.ACTION_REQUIRED
        assert "门禁偏松" in finding.action

    def test_above_band_requires_action(self, reviewer: GovernanceReviewer) -> None:
        review = reviewer.review(period="2026H1", gate_submitted=100, gate_rejected=90)
        finding = _finding(review, ReviewItemCode.GATE_REJECT_RATE)
        assert finding.verdict is ReviewVerdict.ACTION_REQUIRED
        assert "门禁偏严" in finding.action

    def test_in_band_is_ok(self, reviewer: GovernanceReviewer) -> None:
        review = reviewer.review(period="2026H1", gate_submitted=100, gate_rejected=70)
        finding = _finding(review, ReviewItemCode.GATE_REJECT_RATE)
        assert finding.verdict is ReviewVerdict.OK

    def test_no_data_is_watch_not_ok(self, reviewer: GovernanceReviewer) -> None:
        review = reviewer.review(period="2026H1", gate_submitted=0, gate_rejected=0)
        finding = _finding(review, ReviewItemCode.GATE_REJECT_RATE)
        assert finding.verdict is ReviewVerdict.WATCH
        assert finding.actual is None


class TestItem2FalseKill:
    def test_over_ten_percent_requires_action(self, reviewer: GovernanceReviewer) -> None:
        review = reviewer.review(
            period="2026H1", false_kill_count=15, false_kill_sampled=100
        )
        finding = _finding(review, ReviewItemCode.FALSE_KILL_RATE)
        assert finding.verdict is ReviewVerdict.ACTION_REQUIRED
        assert "放宽灰区" in finding.action

    def test_within_ten_percent_is_ok(self, reviewer: GovernanceReviewer) -> None:
        review = reviewer.review(
            period="2026H1", false_kill_count=5, false_kill_sampled=100
        )
        finding = _finding(review, ReviewItemCode.FALSE_KILL_RATE)
        assert finding.verdict is ReviewVerdict.OK


class TestItem3QuotaExhaustion:
    def test_systematic_exhaustion_requires_action(self, reviewer: GovernanceReviewer) -> None:
        """超过 30% 的人用尽 = 系统性问题。"""
        review = reviewer.review(
            period="2026H1", quota_exhausted_researchers=20, total_researchers=50
        )
        finding = _finding(review, ReviewItemCode.TRIAL_QUOTA_EXHAUSTION)
        assert finding.verdict is ReviewVerdict.ACTION_REQUIRED
        assert "额度" in finding.action

    def test_single_exhaustion_is_watch(self, reviewer: GovernanceReviewer) -> None:
        """一个人用尽可能只是他在做参数扫描。"""
        review = reviewer.review(
            period="2026H1", quota_exhausted_researchers=1, total_researchers=50
        )
        finding = _finding(review, ReviewItemCode.TRIAL_QUOTA_EXHAUSTION)
        assert finding.verdict is ReviewVerdict.WATCH

    def test_none_exhausted_is_ok(self, reviewer: GovernanceReviewer) -> None:
        review = reviewer.review(
            period="2026H1", quota_exhausted_researchers=0, total_researchers=50
        )
        finding = _finding(review, ReviewItemCode.TRIAL_QUOTA_EXHAUSTION)
        assert finding.verdict is ReviewVerdict.OK


class TestItem4GateBypass:
    def test_bypass_triggers_immediate_audit(self, reviewer: GovernanceReviewer) -> None:
        """绕审策略是事故级 —— 不走调参流程，直接审计。"""
        review = reviewer.review(period="2026H1", bypassed_strategies=2)
        finding = _finding(review, ReviewItemCode.GATE_BYPASS)
        assert finding.verdict is ReviewVerdict.IMMEDIATE_AUDIT
        assert review.requires_audit is True
        assert review.passed is False

    def test_bypass_blocks_review(self, reviewer: GovernanceReviewer) -> None:
        review = reviewer.review(
            period="2026H1", gate_submitted=100, gate_rejected=70,
            bypassed_strategies=1,
        )
        assert review.passed is False
        assert "立即审计" in review.summary

    def test_no_bypass_is_ok(self, reviewer: GovernanceReviewer) -> None:
        review = reviewer.review(period="2026H1", bypassed_strategies=0)
        finding = _finding(review, ReviewItemCode.GATE_BYPASS)
        assert finding.verdict is ReviewVerdict.OK


class TestItem5YieldTrend:
    def test_declining_yield_requires_action(self, reviewer: GovernanceReviewer) -> None:
        review = reviewer.review(
            period="2026H1", factor_yield_current=0.7, factor_yield_previous=0.9
        )
        finding = _finding(review, ReviewItemCode.FACTOR_YIELD_TREND)
        assert finding.verdict is ReviewVerdict.ACTION_REQUIRED
        assert "产量" in finding.action

    def test_rising_yield_is_ok(self, reviewer: GovernanceReviewer) -> None:
        review = reviewer.review(
            period="2026H1", factor_yield_current=0.9, factor_yield_previous=0.8
        )
        finding = _finding(review, ReviewItemCode.FACTOR_YIELD_TREND)
        assert finding.verdict is ReviewVerdict.OK

    def test_below_north_star_is_flagged_even_if_rising(
        self, reviewer: GovernanceReviewer
    ) -> None:
        """上升但绝对值不达标 —— 是两个不同的问题，要分别说。"""
        review = reviewer.review(
            period="2026H1", factor_yield_current=0.5, factor_yield_previous=0.4
        )
        finding = _finding(review, ReviewItemCode.FACTOR_YIELD_TREND)
        assert finding.verdict is ReviewVerdict.ACTION_REQUIRED
        assert "北极星" in finding.action

    def test_missing_previous_is_watch(self, reviewer: GovernanceReviewer) -> None:
        review = reviewer.review(
            period="2026H1", factor_yield_current=0.9, factor_yield_previous=None
        )
        finding = _finding(review, ReviewItemCode.FACTOR_YIELD_TREND)
        assert finding.verdict is ReviewVerdict.WATCH


class TestReportShape:
    def test_to_dict_is_serializable(self, reviewer: GovernanceReviewer) -> None:
        review = reviewer.review(period="2026H1", gate_submitted=100, gate_rejected=70)
        data = review.to_dict()
        assert set(data) == {
            "review_id", "period", "findings", "requires_audit",
            "passed", "summary", "created_at",
        }
        assert len(data["findings"]) == 5

    def test_summary_lists_actions(self, reviewer: GovernanceReviewer) -> None:
        review = reviewer.review(
            period="2026H1", gate_submitted=100, gate_rejected=45,
            factor_yield_current=0.7, factor_yield_previous=0.9,
        )
        assert review.passed is False
        assert "需处置" in review.summary
