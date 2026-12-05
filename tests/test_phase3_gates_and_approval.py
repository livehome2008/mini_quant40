"""Phase 3：H2 门禁引擎 G0–G8 / 自治分级 / 审批工作流 / 假设哈希锁定。"""

from __future__ import annotations

import pytest

from quant4.common.enums import AutonomyLevel, GateCode, RejectReason, Verdict
from quant4.errors import (
    GateUnavailable,
    HashMismatch,
    IllegalTransition,
    ReasonCode,
    ValidationError,
)
from quant4.harness.approval import ApprovalStatus, ApprovalWorkflow
from quant4.harness.autonomy import ActionType, AutonomyPolicy
from quant4.harness.gates import GateContext, GateEngine, GateServiceUnavailable
from quant4.harness.hypothesis import HypothesisCard, HypothesisStatus, HypothesisVault


def _ctx() -> GateContext:
    return GateContext(subject_id="sub-1", tenant_id="t1")


def _card(**overrides) -> dict:
    card = {
        "hypothesis_id": "hyp-1",
        "economic_logic": "短期资金压力导致价格超调，随后均值回归",
        "falsifiable_prediction": "若成立则动量反转组在 T+5 日显著优于对照组",
        "applicable_regime": "高换手、震荡市",
        "failure_condition": "若趋势市占比超过 60% 则本假设失效",
        "data_dependency": "daily.close, daily.amount",
    }
    card.update(overrides)
    return card


# ======================================================================
# fail-closed
# ======================================================================
def test_gate_unavailable_is_fail_closed():
    engine = GateEngine(available=False)
    with pytest.raises(GateServiceUnavailable) as exc:
        engine.gate_hypothesis(_ctx(), card=_card())
    assert exc.value.reason_code == ReasonCode.GATE_UNAVAILABLE
    assert isinstance(exc.value, GateUnavailable)


def test_gate_service_recovery_resumes():
    engine = GateEngine(available=False)
    with pytest.raises(GateServiceUnavailable):
        engine.gate_hypothesis(_ctx(), card=_card())
    engine.set_available(True)
    decision = engine.gate_hypothesis(_ctx(), card=_card())
    assert decision.verdict == Verdict.PASS


# ======================================================================
# G0
# ======================================================================
def test_g0_rejects_incomplete_card():
    engine = GateEngine()
    card = _card()
    card["failure_condition"] = ""
    decision = engine.gate_hypothesis(_ctx(), card=card)
    assert decision.verdict == Verdict.REJECT
    assert decision.reject_reason_code == RejectReason.ECONOMIC_LOGIC_INVALID.value
    assert any("failure_condition" in g for g in decision.gaps)


def test_g0_flags_duplicate_hypothesis_as_grey():
    engine = GateEngine()
    decision = engine.gate_hypothesis(
        _ctx(),
        card=_card(),
        existing_hypotheses=[
            {"hypothesis_id": "hyp-0", "economic_logic": _card()["economic_logic"]}
        ],
    )
    assert decision.verdict == Verdict.GREY
    assert decision.gaps


def test_g0_rejects_when_budget_unavailable():
    engine = GateEngine()
    decision = engine.gate_hypothesis(_ctx(), card=_card(), budget_available=False)
    assert decision.verdict == Verdict.REJECT


def test_g0_rejection_is_transparent_with_gap():
    engine = GateEngine()
    decision = engine.gate_hypothesis(_ctx(), card=_card(economic_logic=""))
    assert decision.gaps, "驳回必须给出差多少/要做到多少"
    assert decision.reject_detail


# ======================================================================
# G1
# ======================================================================
def test_g1_passes_with_valid_data():
    engine = GateEngine()
    decision = engine.gate_data(
        _ctx(),
        fields=["daily.close"],
        dictionary_fields=["daily.close", "daily.amount"],
        pit_timestamps_complete=True,
        coverage=0.995,
        authorization_match=True,
        checksum_ok=True,
    )
    assert decision.verdict == Verdict.PASS


def test_g1_blocks_unknown_field():
    engine = GateEngine()
    decision = engine.gate_data(
        _ctx(),
        fields=["analyst.eps_revision"],
        dictionary_fields=["daily.close"],
        pit_timestamps_complete=True,
        coverage=1.0,
        authorization_match=True,
        checksum_ok=True,
    )
    assert decision.verdict == Verdict.REJECT
    assert decision.metrics_snapshot["unknown_fields"] == ["analyst.eps_revision"]


def test_g1_blocks_missing_pit_timestamps():
    engine = GateEngine()
    decision = engine.gate_data(
        _ctx(),
        fields=["daily.close"],
        dictionary_fields=["daily.close"],
        pit_timestamps_complete=False,
        coverage=1.0,
        authorization_match=True,
        checksum_ok=True,
    )
    assert decision.verdict == Verdict.REJECT


def test_g1_blocks_low_coverage():
    engine = GateEngine()
    decision = engine.gate_data(
        _ctx(),
        fields=["daily.close"],
        dictionary_fields=["daily.close"],
        pit_timestamps_complete=True,
        coverage=0.95,
        authorization_match=True,
        checksum_ok=True,
    )
    assert decision.verdict == Verdict.REJECT
    assert any("覆盖率" in g for g in decision.gaps)


# ======================================================================
# G2
# ======================================================================
def _g2_kwargs(**overrides) -> dict:
    kwargs = dict(
        signed_hypothesis_hash="hash-A",
        report_hypothesis_hash="hash-A",
        field_level_lookahead_violations=0,
        logic_level_lookahead_violations=0,
        cost_model_version="v3",
        has_full_period=True,
        yearly_metrics_count=10,
        stress_period_count=2,
        has_capacity_curve=True,
        same_benchmark_window=True,
        same_benchmark_universe=True,
    )
    kwargs.update(overrides)
    return kwargs


def test_g2_passes_clean_backtest():
    engine = GateEngine()
    decision = engine.gate_backtest(_ctx(), **_g2_kwargs())
    assert decision.verdict == Verdict.PASS


def test_g2_blocks_hypothesis_hash_mismatch_harking():
    engine = GateEngine()
    decision = engine.gate_backtest(_ctx(), **_g2_kwargs(report_hypothesis_hash="hash-B"))
    assert decision.verdict == Verdict.REJECT
    assert any("HARKing" in g for g in decision.gaps)


def test_g2_blocks_lookahead_violation():
    engine = GateEngine()
    decision = engine.gate_backtest(_ctx(), **_g2_kwargs(field_level_lookahead_violations=3))
    assert decision.verdict == Verdict.REJECT


def test_g2_requires_two_stress_periods():
    engine = GateEngine()
    decision = engine.gate_backtest(_ctx(), **_g2_kwargs(stress_period_count=1))
    assert decision.verdict == Verdict.REJECT


def test_g2_requires_capacity_curve():
    engine = GateEngine()
    decision = engine.gate_backtest(_ctx(), **_g2_kwargs(has_capacity_curve=False))
    assert decision.verdict == Verdict.REJECT


# ======================================================================
# G3
# ======================================================================
def test_g3_blocks_without_registered_trials():
    engine = GateEngine()
    decision = engine.gate_overfitting(
        _ctx(), trial_count=0, registry_trustworthy=True, metrics={}, thresholds={}
    )
    assert decision.verdict == Verdict.BLOCKED
    assert decision.reject_reason_code == ReasonCode.NO_TRIAL_REGISTRY_ENTRY.value


def test_g3_blocks_when_registry_polluted():
    engine = GateEngine()
    decision = engine.gate_overfitting(
        _ctx(), trial_count=10, registry_trustworthy=False, metrics={}, thresholds={}
    )
    assert decision.verdict == Verdict.BLOCKED


def test_g3_rejects_on_failed_overfit_checks():
    engine = GateEngine()
    decision = engine.gate_overfitting(
        _ctx(),
        trial_count=100,
        registry_trustworthy=True,
        metrics={"failed_checks": ["DSR 0.72 < 0.95"]},
        thresholds={"dsr": 0.95},
    )
    assert decision.verdict == Verdict.REJECT
    assert decision.reject_reason_code == RejectReason.OVERFITTING.value


def test_g3_grey_zone_is_grey_not_reject():
    engine = GateEngine()
    decision = engine.gate_overfitting(
        _ctx(),
        trial_count=100,
        registry_trustworthy=True,
        metrics={"grey_band_hit": True, "grey_band_reasons": ["DSR 0.92 在灰区"]},
        thresholds={},
    )
    assert decision.verdict == Verdict.GREY
    assert decision.reject_reason_code == ReasonCode.GREY_ZONE.value


def test_g3_passes_clean():
    engine = GateEngine()
    decision = engine.gate_overfitting(
        _ctx(), trial_count=100, registry_trustworthy=True, metrics={}, thresholds={}
    )
    assert decision.verdict == Verdict.PASS


# ======================================================================
# G4
# ======================================================================
def test_g4_rejects_high_residual():
    engine = GateEngine()
    decision = engine.gate_attribution(
        _ctx(),
        residual=0.12,
        exposure_as_expected=True,
        strategy_correlation=0.2,
        returns_explainable=True,
    )
    assert decision.verdict == Verdict.REJECT


def test_g4_rejects_high_correlation():
    engine = GateEngine()
    decision = engine.gate_attribution(
        _ctx(),
        residual=0.01,
        exposure_as_expected=True,
        strategy_correlation=0.75,
        returns_explainable=True,
    )
    assert decision.verdict == Verdict.REJECT


def test_g4_passes_and_lists_manual_item():
    engine = GateEngine()
    decision = engine.gate_attribution(
        _ctx(),
        residual=0.01,
        exposure_as_expected=True,
        strategy_correlation=0.2,
        returns_explainable=True,
    )
    assert decision.verdict == Verdict.PASS
    assert decision.manual_items


# ======================================================================
# G5
# ======================================================================
def test_g5_requires_compliance_officer_signature():
    engine = GateEngine()
    decision = engine.gate_compliance(
        _ctx(),
        filing_status_valid=True,
        no_trading_pattern_anomaly=True,
        no_isolation_wall_hit=True,
        disclosure_consistent=True,
        evidence_pack_complete=True,
        signed_by_compliance_officer=False,
    )
    assert decision.verdict == Verdict.REJECT
    assert any("合规官" in g for g in decision.gaps)


def test_g5_passes_with_full_signature():
    engine = GateEngine()
    decision = engine.gate_compliance(
        _ctx(),
        filing_status_valid=True,
        no_trading_pattern_anomaly=True,
        no_isolation_wall_hit=True,
        disclosure_consistent=True,
        evidence_pack_complete=True,
        signed_by_compliance_officer=True,
    )
    assert decision.verdict == Verdict.PASS


def test_g5_blocks_missing_filing():
    engine = GateEngine()
    decision = engine.gate_compliance(
        _ctx(),
        filing_status_valid=False,
        no_trading_pattern_anomaly=True,
        no_isolation_wall_hit=True,
        disclosure_consistent=True,
        evidence_pack_complete=True,
        signed_by_compliance_officer=True,
    )
    assert decision.verdict == Verdict.REJECT


# ======================================================================
# G6
# ======================================================================
def test_g6_requires_two_distinct_approvers():
    engine = GateEngine()
    decision = engine.gate_launch(
        _ctx(),
        approver_1="alice",
        approver_2="alice",
        quota_matches_capacity=True,
        portfolio_correlation=0.1,
        marginal_information_ratio=0.3,
        stress_test_passed=True,
        rollback_plan="plan",
    )
    assert decision.verdict == Verdict.REJECT
    assert any("同一人" in g for g in decision.gaps)


def test_g6_blocks_self_approval():
    engine = GateEngine()
    decision = engine.gate_launch(
        _ctx(),
        approver_1="alice",
        approver_2="bob",
        quota_matches_capacity=True,
        portfolio_correlation=0.1,
        marginal_information_ratio=0.3,
        stress_test_passed=True,
        rollback_plan="plan",
        submitted_by="alice",
    )
    assert decision.verdict == Verdict.REJECT
    assert any("自审" in g for g in decision.gaps)


def test_g6_requires_rollback_plan():
    engine = GateEngine()
    decision = engine.gate_launch(
        _ctx(),
        approver_1="alice",
        approver_2="bob",
        quota_matches_capacity=True,
        portfolio_correlation=0.1,
        marginal_information_ratio=0.3,
        stress_test_passed=True,
        rollback_plan=None,
    )
    assert decision.verdict == Verdict.REJECT


def test_g6_passes_clean():
    engine = GateEngine()
    decision = engine.gate_launch(
        _ctx(),
        approver_1="alice",
        approver_2="bob",
        quota_matches_capacity=True,
        portfolio_correlation=0.1,
        marginal_information_ratio=0.3,
        stress_test_passed=True,
        rollback_plan="plan",
        repro_level="L2",
        repro_consistent=True,
    )
    assert decision.verdict == Verdict.PASS


# ======================================================================
# G6 复现级别（PRD 10.2：上线评审要求 L2）
# ======================================================================
def test_g6_requires_repro_level():
    """**缺项即拒绝** —— 不能"没传就当过了"。"""
    engine = GateEngine()
    decision = engine.gate_launch(
        _ctx(),
        approver_1="alice",
        approver_2="bob",
        quota_matches_capacity=True,
        portfolio_correlation=0.1,
        marginal_information_ratio=0.3,
        stress_test_passed=True,
        rollback_plan="plan",
    )
    assert decision.verdict == Verdict.REJECT
    assert any("复现级别" in g for g in decision.gaps)


def test_g6_rejects_l1_repro_level():
    """**L1 不够** —— 绩效指标一致掩盖不了路径差异。"""
    engine = GateEngine()
    decision = engine.gate_launch(
        _ctx(),
        approver_1="alice",
        approver_2="bob",
        quota_matches_capacity=True,
        portfolio_correlation=0.1,
        marginal_information_ratio=0.3,
        stress_test_passed=True,
        rollback_plan="plan",
        repro_level="L1",
        repro_consistent=True,
    )
    assert decision.verdict == Verdict.REJECT
    assert any("复现级别" in g for g in decision.gaps)


def test_g6_rejects_inconsistent_repro():
    engine = GateEngine()
    decision = engine.gate_launch(
        _ctx(),
        approver_1="alice",
        approver_2="bob",
        quota_matches_capacity=True,
        portfolio_correlation=0.1,
        marginal_information_ratio=0.3,
        stress_test_passed=True,
        rollback_plan="plan",
        repro_level="L2",
        repro_consistent=False,
    )
    assert decision.verdict == Verdict.REJECT
    assert any("复现比对不一致" in g for g in decision.gaps)


def test_g6_accepts_l3_repro_level():
    """L3 优于 L2 —— 更严的级别应当放行。"""
    engine = GateEngine()
    decision = engine.gate_launch(
        _ctx(),
        approver_1="alice",
        approver_2="bob",
        quota_matches_capacity=True,
        portfolio_correlation=0.1,
        marginal_information_ratio=0.3,
        stress_test_passed=True,
        rollback_plan="plan",
        repro_level="L3",
        repro_consistent=True,
    )
    assert decision.verdict == Verdict.PASS


def test_g6_rejects_missing_deterministic_baseline():
    """声明了非确定性的策略必须有已验证的确定性基线（PRD 10.4）。"""
    engine = GateEngine()
    decision = engine.gate_launch(
        _ctx(),
        approver_1="alice",
        approver_2="bob",
        quota_matches_capacity=True,
        portfolio_correlation=0.1,
        marginal_information_ratio=0.3,
        stress_test_passed=True,
        rollback_plan="plan",
        repro_level="L2",
        repro_consistent=True,
        deterministic_baseline_verified=False,
    )
    assert decision.verdict == Verdict.REJECT
    assert any("确定性基线" in g for g in decision.gaps)


def test_g6_records_repro_in_metrics():
    """判定依据必须落进 metrics —— 否则事后无法复核。"""
    engine = GateEngine()
    decision = engine.gate_launch(
        _ctx(),
        approver_1="alice",
        approver_2="bob",
        quota_matches_capacity=True,
        portfolio_correlation=0.1,
        marginal_information_ratio=0.3,
        stress_test_passed=True,
        rollback_plan="plan",
        repro_level="L2",
        repro_consistent=True,
    )
    assert decision.metrics_snapshot["repro_level"] == "L2"
    assert decision.thresholds["required_repro_level"] == "L2"


# ======================================================================
# G7 / G8
# ======================================================================
def test_g7_requires_20_paper_days():
    engine = GateEngine()
    decision = engine.gate_gray(
        _ctx(),
        paper_trading_days=19,
        max_deviation=0.01,
        deviation_threshold=0.05,
        slippage_ratio=1.0,
        slippage_threshold=1.2,
        unexplained_alerts=0,
    )
    assert decision.verdict == Verdict.REJECT


def test_g7_rejects_unexplained_alerts():
    engine = GateEngine()
    decision = engine.gate_gray(
        _ctx(),
        paper_trading_days=20,
        max_deviation=0.01,
        deviation_threshold=0.05,
        slippage_ratio=1.0,
        slippage_threshold=1.2,
        unexplained_alerts=2,
    )
    assert decision.verdict == Verdict.REJECT


def test_g8_logic_change_requires_reg3_and_g5():
    engine = GateEngine()
    decision = engine.gate_change(
        _ctx(),
        change_type="logic",
        logic_change=True,
        re_g3_passed=False,
        re_g5_passed=False,
        risk_manager_approved=True,
    )
    assert decision.verdict == Verdict.REJECT
    assert any("G3" in g for g in decision.gaps)
    assert any("G5" in g for g in decision.gaps)


def test_g8_offline_requires_termination_report():
    engine = GateEngine()
    decision = engine.gate_change(
        _ctx(),
        change_type="offline",
        logic_change=False,
        risk_manager_approved=True,
        compliance_approved=True,
        offline=True,
    )
    assert decision.verdict == Verdict.REJECT


def test_gate_evaluate_dispatch():
    engine = GateEngine()
    decision = engine.evaluate(GateCode.G0_HYPOTHESIS, _ctx(), card=_card())
    assert decision.gate_code == GateCode.G0_HYPOTHESIS


# ======================================================================
# 假设哈希锁定（防 HARKing）
# ======================================================================
def _hypothesis_card() -> HypothesisCard:
    return HypothesisCard(
        hypothesis_id="hyp-1",
        tenant_id="t1",
        economic_logic="短期资金压力导致价格超调，随后均值回归",
        falsifiable_prediction="动量反转组在 T+5 日显著优于对照组",
        applicable_regime="高换手震荡市",
        failure_condition="趋势市占比超过 60% 则失效",
        data_dependency="daily.close",
        researcher="R1:alice",
    )


def test_hypothesis_lock_produces_stable_hash():
    vault = HypothesisVault()
    card = _hypothesis_card()
    locked = vault.lock(card, signed_by="R2:director")
    assert len(locked.hypothesis_hash) == 64
    assert card.status == HypothesisStatus.LOCKED
    assert vault.verify("hyp-1") is True


def test_hypothesis_lock_requires_complete_fields():
    vault = HypothesisVault()
    card = _hypothesis_card()
    card.failure_condition = ""
    with pytest.raises(ValidationError):
        vault.lock(card, signed_by="R2:director")


def test_hypothesis_lock_requires_human_signature():
    vault = HypothesisVault()
    with pytest.raises(ValidationError):
        vault.lock(_hypothesis_card(), signed_by="")


def test_modifying_locked_hypothesis_is_detected():
    vault = HypothesisVault()
    card = _hypothesis_card()
    vault.lock(card, signed_by="R2:director")
    card.economic_logic = "改写后的逻辑，看起来更好"
    assert vault.verify("hyp-1") is False
    with pytest.raises(HashMismatch):
        vault.assert_valid("hyp-1")


def test_report_hash_mismatch_blocks_harking():
    vault = HypothesisVault()
    card = _hypothesis_card()
    locked = vault.lock(card, signed_by="R2:director")
    vault.check_report_hash("hyp-1", locked.hypothesis_hash)
    with pytest.raises(HashMismatch):
        vault.check_report_hash("hyp-1", "different-hash")


def test_invalidate_hypothesis():
    vault = HypothesisVault()
    vault.lock(_hypothesis_card(), signed_by="R2:director")
    vault.invalidate("hyp-1")
    assert vault.is_invalidated("hyp-1") is True


# ======================================================================
# 自治分级
# ======================================================================
def test_trading_actions_capped_at_l1():
    policy = AutonomyPolicy()
    policy.check(action_type=ActionType.ORDER_INTENT, requested_level=AutonomyLevel.L1_DRAFT)
    with pytest.raises(Exception):
        policy.check(action_type=ActionType.ORDER_INTENT, requested_level=AutonomyLevel.L2_CONTROLLED)


def test_l3_is_never_enabled():
    policy = AutonomyPolicy()
    for action in ActionType:
        with pytest.raises(Exception):
            policy.check(action_type=action, requested_level=AutonomyLevel.L3_AUTONOMOUS)


def test_unregistered_action_type_blocks():
    policy = AutonomyPolicy()
    with pytest.raises(Exception):
        policy.max_level_for("unknown_action")  # type: ignore[arg-type]


def test_backtest_is_l2_allowed():
    policy = AutonomyPolicy()
    assert (
        policy.check(action_type=ActionType.BACKTEST, requested_level=AutonomyLevel.L2_CONTROLLED)
        == AutonomyLevel.L2_CONTROLLED
    )


def test_dual_approval_required_for_limit_change():
    policy = AutonomyPolicy()
    assert policy.requires_dual_approval(ActionType.LIMIT_CHANGE) is True
    assert policy.requires_dual_approval(ActionType.REPORT) is False


# ======================================================================
# 审批工作流
# ======================================================================
def test_approval_rejects_self_review():
    wf = ApprovalWorkflow()
    task = wf.submit(
        subject_id="sub-1",
        tenant_id="t1",
        gate_code=GateCode.G6_LAUNCH,
        submitted_by="alice",
    )
    with pytest.raises(ValidationError):
        wf.approve(task.approval_id, "alice")


def test_dual_approval_completes():
    wf = ApprovalWorkflow()
    task = wf.submit(
        subject_id="sub-1",
        tenant_id="t1",
        gate_code=GateCode.G6_LAUNCH,
        submitted_by="alice",
        required_approvals=2,
    )
    wf.approve(task.approval_id, "bob")
    assert task.status == ApprovalStatus.PENDING
    wf.approve(task.approval_id, "carol")
    assert task.status == ApprovalStatus.APPROVED


def test_rejection_requires_reason_category_and_text():
    wf = ApprovalWorkflow()
    task = wf.submit(
        subject_id="sub-1", tenant_id="t1", gate_code=GateCode.G3_OVERFIT, submitted_by="alice"
    )
    with pytest.raises(ValidationError):
        wf.reject(task.approval_id, "bob", reason_code=RejectReason.OVERFITTING, reason_text="  ")
    wf.reject(
        task.approval_id,
        "bob",
        reason_code=RejectReason.OVERFITTING,
        reason_text="DSR 0.62，差 0.33，需提升到 0.95",
    )
    assert task.status == ApprovalStatus.REJECTED
    assert len(wf.rejection_library) == 1
    assert wf.rejection_reason_distribution()["overfitting"] == 1


def test_approval_workflow_is_replayable():
    wf = ApprovalWorkflow()
    task = wf.submit(
        subject_id="sub-1", tenant_id="t1", gate_code=GateCode.G6_LAUNCH, submitted_by="alice",
        required_approvals=2,
    )
    wf.approve(task.approval_id, "bob")
    wf.approve(task.approval_id, "carol")
    replayed = wf.replay()
    assert replayed[task.approval_id].status == ApprovalStatus.APPROVED


def test_illegal_transition_rejected():
    wf = ApprovalWorkflow()
    task = wf.submit(
        subject_id="sub-1", tenant_id="t1", gate_code=GateCode.G0_HYPOTHESIS, submitted_by="alice"
    )
    wf.reject(task.approval_id, "bob", reason_code=RejectReason.OTHER, reason_text="x")
    with pytest.raises(IllegalTransition):
        wf.approve(task.approval_id, "carol")
