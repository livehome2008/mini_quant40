"""PRD 8.5 灰区上诉通道与误杀控制测试。

对应 PRD 8.5 的四件套：两段式判定 / 灰区上诉 / 误杀度量 / 理由透明。
"""

from __future__ import annotations

import pytest

from quant4.errors import ValidationError
from quant4.harness.appeal import (
    FALSE_KILL_THRESHOLD,
    GREY_OBSERVATION_DAYS,
    GREY_QUOTA_MULTIPLIER,
    AppealChannel,
    AppealStatus,
    FalseKillTracker,
    ScreenStage,
    TwoStageScreener,
)


# ======================================================================
# 两段式判定
# ======================================================================
class TestTwoStageScreener:
    def test_fast_pass_runs_deep(self) -> None:
        screener = TwoStageScreener(
            fast_checks=[("字段完整", True, "ok", "ok")],
            deep_checks=[("DSR", True, 0.99, 0.95)],
        )
        fast, deep = screener.screen()
        assert fast.passed
        assert deep is not None
        assert deep.stage is ScreenStage.DEEP

    def test_fast_fail_skips_deep(self) -> None:
        """快速筛不过 → 直接退回，不进深度检（省算力也省人）。"""
        screener = TwoStageScreener(
            fast_checks=[("字段完整", False, "缺失", "齐全")],
            deep_checks=[("DSR", True, 0.99, 0.95)],
        )
        fast, deep = screener.screen()
        assert not fast.passed
        assert deep is None
        assert "字段完整 不达标" in fast.gaps

    def test_reason_transparency_gap_detail(self) -> None:
        """驳回必须给出『哪一项不达标、差多少、需要做到多少』。"""
        screener = TwoStageScreener(
            fast_checks=[("IC", False, 0.010, 0.030)],
        )
        result = screener.fast_screen()
        assert len(result.deltas) == 1
        delta = result.deltas[0]
        assert delta["check"] == "IC"
        assert delta["actual"] == 0.010
        assert delta["required"] == 0.030
        # 差多少
        assert "0.0200" in delta["gap"]
        assert "需要达到" in delta["gap"]

    def test_passed_stage_has_no_deltas(self) -> None:
        screener = TwoStageScreener(fast_checks=[("IC", True, 0.05, 0.03)])
        result = screener.fast_screen()
        assert result.passed
        assert result.deltas == []


# ======================================================================
# 灰区上诉
# ======================================================================
class TestAppealChannel:
    def test_dsr_in_grey_band_can_appeal(self) -> None:
        channel = AppealChannel()
        case = channel.open_appeal(
            subject_id="fac_001",
            tenant_id="t1",
            gate_code="G5",
            dsr=0.92,
            pbo=0.10,
        )
        assert case.in_grey_band()
        assert any("DSR" in r for r in case.grey_reasons())

    def test_pbo_in_grey_band_can_appeal(self) -> None:
        channel = AppealChannel()
        case = channel.open_appeal(
            subject_id="fac_002",
            tenant_id="t1",
            gate_code="G5",
            dsr=0.99,
            pbo=0.25,
        )
        assert case.in_grey_band()
        assert any("PBO" in r for r in case.grey_reasons())

    def test_out_of_grey_band_rejected(self) -> None:
        """不在灰区 → 不允许上诉（不能把灰区通道变成万能后门）。"""
        channel = AppealChannel()
        with pytest.raises(ValidationError):
            channel.open_appeal(
                subject_id="fac_003",
                tenant_id="t1",
                gate_code="G5",
                dsr=0.99,
                pbo=0.05,
            )

    def test_single_signer_rejected(self) -> None:
        """双签：单人同意无效。"""
        channel = AppealChannel()
        case = channel.open_appeal(
            subject_id="f", tenant_id="t1", gate_code="G5", dsr=0.92, pbo=0.10
        )
        decision = channel.decide(case.appeal_id, signers=["研究总监"])
        assert decision.status is AppealStatus.REJECTED
        assert not decision.approved
        assert any("双签" in g for g in decision.gaps)

    def test_dual_signature_approved_with_forced_degrade(self) -> None:
        """双签通过 → 强制降额上线（额度 × 30%）+ 缩短观察期（10 日）。"""
        channel = AppealChannel()
        case = channel.open_appeal(
            subject_id="f", tenant_id="t1", gate_code="G5", dsr=0.92, pbo=0.10
        )
        decision = channel.decide(
            case.appeal_id, signers=["研究总监", "风险经理"]
        )
        assert decision.approved
        assert decision.granted_quota_multiplier == GREY_QUOTA_MULTIPLIER == 0.30
        assert decision.observation_days == GREY_OBSERVATION_DAYS == 10

    def test_self_review_rejected(self) -> None:
        """签署人不可自审。"""
        channel = AppealChannel()
        case = channel.open_appeal(
            subject_id="f", tenant_id="t1", gate_code="G5", dsr=0.92, pbo=0.10
        )
        decision = channel.decide(
            case.appeal_id,
            signers=["研究总监", "风险经理"],
            submitted_by="研究总监",
        )
        assert decision.status is AppealStatus.REJECTED
        assert any("自审" in g for g in decision.gaps)

    def test_duplicate_signer_does_not_count_as_two(self) -> None:
        channel = AppealChannel()
        case = channel.open_appeal(
            subject_id="f", tenant_id="t1", gate_code="G5", dsr=0.92, pbo=0.10
        )
        decision = channel.decide(case.appeal_id, signers=["研究总监", "研究总监"])
        assert decision.status is AppealStatus.REJECTED

    def test_unknown_appeal_raises(self) -> None:
        channel = AppealChannel()
        with pytest.raises(ValidationError):
            channel.decide("apl_missing", signers=["a", "b"])


# ======================================================================
# 误杀度量
# ======================================================================
class TestFalseKillTracker:
    def test_sample_size_capped_at_30(self) -> None:
        """每月抽 30 条 REJECT 样本做人工复核。"""
        tracker = FalseKillTracker()
        rejects = [f"rej_{i:03d}" for i in range(100)]
        sample = tracker.sample_for_review(rejects, month="2026-11")
        assert len(sample) == 30

    def test_sampling_is_deterministic(self) -> None:
        tracker = FalseKillTracker()
        rejects = [f"rej_{i:03d}" for i in range(50)]
        a = tracker.sample_for_review(rejects, month="2026-11")
        b = tracker.sample_for_review(rejects, month="2026-11")
        assert a == b

    def test_false_kill_rate_computed(self) -> None:
        tracker = FalseKillTracker()
        for i in range(9):
            tracker.review(
                reject_id=f"rej_{i}", should_have_passed=False, reviewer="研究员A"
            )
        tracker.review(
            reject_id="rej_9", should_have_passed=True, reviewer="研究员A"
        )
        assert tracker.false_kill_rate() == pytest.approx(0.1)

    def test_above_threshold_triggers_parameter_review(self) -> None:
        """误杀率 > 10% 即触发门禁参数复盘。"""
        tracker = FalseKillTracker()
        for i in range(3):
            tracker.review(
                reject_id=f"rej_{i}", should_have_passed=False, reviewer="r"
            )
        tracker.review(reject_id="rej_x", should_have_passed=True, reviewer="r")
        assert tracker.false_kill_rate() > FALSE_KILL_THRESHOLD
        assert tracker.needs_parameter_review()
        signal = tracker.parameter_review_signal()
        assert signal["triggered"] is True
        assert "放宽" in signal["action"]

    def test_below_threshold_no_review(self) -> None:
        tracker = FalseKillTracker()
        for i in range(10):
            tracker.review(
                reject_id=f"rej_{i}", should_have_passed=False, reviewer="r"
            )
        assert not tracker.needs_parameter_review()
        assert tracker.parameter_review_signal()["triggered"] is False

    def test_empty_tracker_rate_zero(self) -> None:
        tracker = FalseKillTracker()
        assert tracker.false_kill_rate() == 0.0
        assert not tracker.needs_parameter_review()

    def test_reviewer_required(self) -> None:
        tracker = FalseKillTracker()
        with pytest.raises(ValidationError):
            tracker.review(
                reject_id="rej_1", should_have_passed=True, reviewer=""
            )
