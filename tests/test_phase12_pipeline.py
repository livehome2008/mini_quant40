"""门禁流水线测试 —— 验证"取证"真的取代了"自证"。

**这个测试文件的核心命题**：

上一轮盘点发现各专用模块都没接进门禁引擎。
门禁只认调用方传进来的布尔值 —— 那是**自证**。
本测试的核心断言：**自证不再能单独构成"通过"**。
"""

from __future__ import annotations

import pytest

from quant4.common.enums import GateCode, Role, Verdict
from quant4.harness.gates import GateContext, GateEngine
from quant4.harness.pipeline import (
    ChangeEvidence,
    GatePipeline,
    HoldoutEvidence,
    SupplyChainEvidence,
    DeploymentIsolationEvidence,
    PermissionDiffEvidence,
    LaunchEvidence,
    ReproEvidence,
)
from quant4.harness.release import ReleaseScenario
from quant4.harness.repro import ReproLevel


@pytest.fixture()
def pipeline() -> GatePipeline:
    return GatePipeline(GateEngine())


@pytest.fixture()
def ctx() -> GateContext:
    return GateContext(subject_id="s1", tenant_id="t1")


def _declare_all(pipeline: GatePipeline) -> None:
    for stage in pipeline.determinism_registry.KNOWN_STAGES:
        pipeline.determinism_registry.declare_deterministic(stage)


def _full_repro() -> ReproEvidence:
    return ReproEvidence(
        levels_verified=frozenset({ReproLevel.L1_RESULT, ReproLevel.L2_DAILY}),
        max_abs_diff_by_level={ReproLevel.L2_DAILY.value: 1e-12},
        independent_rerun_done=True,
    )


def _full_holdout() -> HoldoutEvidence:
    """已开盒且通过的盲测取证材料。"""
    return HoldoutEvidence(
        opened=True, passed=True, oos_is_ratio=0.8,
        boxes_used=1, annual_limit=3,
    )


def _full_supply_chain() -> SupplyChainEvidence:
    """通过供应链三件套校验的取证材料（PRD 12.4）。"""
    return SupplyChainEvidence(
        lock_valid=True,
        sbom_valid=True,
        signature_valid=True,
        lock_hash="lh",
        sbom_hash="sh",
    )


def _full_deployment() -> DeploymentIsolationEvidence:
    """通过部署隔离核查的取证材料（PRD 9.1 / 15.2 第 4 项）。"""
    return DeploymentIsolationEvidence(
        topology_id="topo-1",
        topology_hash="th",
        signed=True,
        topology_ok=True,
    )


def _full_permission_diff() -> PermissionDiffEvidence:
    """无权限变更的快照 diff 取证材料（PRD 9.4）。"""
    return PermissionDiffEvidence(has_changes=False)


def _full_launch_evidence() -> LaunchEvidence:
    return LaunchEvidence(
        approvers=("ic1", "ic2", "co1"),
        approver_roles=(
            Role.INVESTMENT_COMMITTEE.value,
            Role.INVESTMENT_COMMITTEE.value,
            Role.COMPLIANCE_OFFICER.value,
        ),
        submitted_by="researcher1",
        determinism_baseline_ready=True,
        holdout_passed=True,
    )


class TestFailClosed:
    def test_no_evidence_is_blocked_not_pass(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """**取不到证据 = 不通过**，绝不 '没传就当过了'。"""
        decision = pipeline.launch(
            ctx, evidence=LaunchEvidence(),
            quota_matches_capacity=True, portfolio_correlation=0.1,
            marginal_information_ratio=0.2, stress_test_passed=True,
            rollback_plan="rb",
        )
        assert decision.verdict is Verdict.BLOCKED

    def test_blocked_means_evidence_missing_not_quality(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """BLOCKED 与 REJECT 必须区分：证据不足 ≠ 做得不对。"""
        decision = pipeline.launch(
            ctx, evidence=LaunchEvidence(),
            quota_matches_capacity=True, portfolio_correlation=0.1,
            marginal_information_ratio=0.2, stress_test_passed=True,
            rollback_plan="rb",
        )
        assert decision.verdict is Verdict.BLOCKED
        assert decision.reject_reason_code == "not_reproducible"

    def test_unavailable_gate_service_blocks(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        from quant4.errors import GateUnavailable

        pipeline.engine.set_available(False)
        with pytest.raises(GateUnavailable):
            pipeline.launch(
                ctx, evidence=LaunchEvidence(),
                quota_matches_capacity=True, portfolio_correlation=0.1,
                marginal_information_ratio=0.2, stress_test_passed=True,
                rollback_plan="rb",
            )

    def test_all_gaps_are_listed(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """驳回必须说清差什么（PRD 8.5 理由透明）。"""
        decision = pipeline.launch(
            ctx, evidence=LaunchEvidence(),
            quota_matches_capacity=True, portfolio_correlation=0.1,
            marginal_information_ratio=0.2, stress_test_passed=True,
            rollback_plan="rb",
        )
        assert len(decision.gaps) >= 4
        joined = " ".join(decision.gaps)
        assert "复现" in joined
        assert "确定性" in joined
        assert "盲测" in joined


class TestLaunchEvidence:
    def test_full_evidence_passes(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        _declare_all(pipeline)
        pipeline.register_deterministic_baseline(run_id="s1")
        decision = pipeline.launch(
            ctx, evidence=_full_launch_evidence(),
            quota_matches_capacity=True, portfolio_correlation=0.1,
            marginal_information_ratio=0.2, stress_test_passed=True,
            rollback_plan="rb", repro=_full_repro(), holdout=_full_holdout(), supply_chain=_full_supply_chain(),
            deployment=_full_deployment(), permission_diff=_full_permission_diff(),
        )
        assert decision.verdict is Verdict.PASS, decision.gaps

    def test_missing_l2_repro_blocks(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """PRD 10.2：L2 逐日级是**上线评审要求**，只有 L1 不够。"""
        _declare_all(pipeline)
        pipeline.register_deterministic_baseline(run_id="s1")
        repro = ReproEvidence(
            levels_verified=frozenset({ReproLevel.L1_RESULT}),
            max_abs_diff_by_level={ReproLevel.L1_RESULT.value: 1e-12},
        )
        decision = pipeline.launch(
            ctx, evidence=_full_launch_evidence(),
            quota_matches_capacity=True, portfolio_correlation=0.1,
            marginal_information_ratio=0.2, stress_test_passed=True,
            rollback_plan="rb", repro=repro, holdout=_full_holdout(), supply_chain=_full_supply_chain(),
            deployment=_full_deployment(), permission_diff=_full_permission_diff(),
        )
        assert decision.verdict is Verdict.BLOCKED
        assert any("L2" in g for g in decision.gaps)

    def test_l2_beyond_tolerance_blocks(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        _declare_all(pipeline)
        pipeline.register_deterministic_baseline(run_id="s1")
        repro = ReproEvidence(
            levels_verified=frozenset({ReproLevel.L2_DAILY}),
            max_abs_diff_by_level={ReproLevel.L2_DAILY.value: 1e-5},
        )
        decision = pipeline.launch(
            ctx, evidence=_full_launch_evidence(),
            quota_matches_capacity=True, portfolio_correlation=0.1,
            marginal_information_ratio=0.2, stress_test_passed=True,
            rollback_plan="rb", repro=repro, holdout=_full_holdout(), supply_chain=_full_supply_chain(),
            deployment=_full_deployment(), permission_diff=_full_permission_diff(),
        )
        assert decision.verdict is Verdict.BLOCKED

    def test_missing_holdout_blocks(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """PRD 8.2 L2 策略级：盲测是硬要求。"""
        _declare_all(pipeline)
        pipeline.register_deterministic_baseline(run_id="s1")
        evidence = _full_launch_evidence()
        evidence.holdout_passed = False
        decision = pipeline.launch(
            ctx, evidence=evidence,
            quota_matches_capacity=True, portfolio_correlation=0.1,
            marginal_information_ratio=0.2, stress_test_passed=True,
            rollback_plan="rb", repro=_full_repro(),
            holdout=HoldoutEvidence(opened=True, passed=False, oos_is_ratio=0.3),
            supply_chain=_full_supply_chain(),
            deployment=_full_deployment(), permission_diff=_full_permission_diff(),
        )
        assert decision.verdict is Verdict.BLOCKED
        assert any("OOS/IS" in g for g in decision.gaps)

    def test_frozen_strategy_blocks(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """PRD 10.5：复现失败 P1 → 冻结策略，无上线资格。"""
        _declare_all(pipeline)
        pipeline.register_deterministic_baseline(run_id="s1")
        evidence = _full_launch_evidence()
        evidence.strategy_frozen = True
        decision = pipeline.launch(
            ctx, evidence=evidence,
            quota_matches_capacity=True, portfolio_correlation=0.1,
            marginal_information_ratio=0.2, stress_test_passed=True,
            rollback_plan="rb", repro=_full_repro(), holdout=_full_holdout(), supply_chain=_full_supply_chain(),
            deployment=_full_deployment(), permission_diff=_full_permission_diff(),
        )
        assert decision.verdict is Verdict.BLOCKED
        assert any("冻结" in g for g in decision.gaps)

    def test_wall_crossing_blocks(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        _declare_all(pipeline)
        pipeline.register_deterministic_baseline(run_id="s1")
        evidence = _full_launch_evidence()
        evidence.wall_crossing_hits = 1
        decision = pipeline.launch(
            ctx, evidence=evidence,
            quota_matches_capacity=True, portfolio_correlation=0.1,
            marginal_information_ratio=0.2, stress_test_passed=True,
            rollback_plan="rb", repro=_full_repro(), holdout=_full_holdout(), supply_chain=_full_supply_chain(),
            deployment=_full_deployment(), permission_diff=_full_permission_diff(),
        )
        assert decision.verdict is Verdict.BLOCKED

    def test_undeclared_determinism_blocks(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """PRD 10.4：标注率必须 100%。"""
        pipeline.register_deterministic_baseline(run_id="s1")
        decision = pipeline.launch(
            ctx, evidence=_full_launch_evidence(),
            quota_matches_capacity=True, portfolio_correlation=0.1,
            marginal_information_ratio=0.2, stress_test_passed=True,
            rollback_plan="rb", repro=_full_repro(), holdout=_full_holdout(), supply_chain=_full_supply_chain(),
            deployment=_full_deployment(), permission_diff=_full_permission_diff(),
        )
        assert decision.verdict is Verdict.BLOCKED
        assert any("未登记" in g for g in decision.gaps)

    def test_single_approver_rejected(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """投委会双人放行 —— 单人同意无效。"""
        _declare_all(pipeline)
        pipeline.register_deterministic_baseline(run_id="s1")
        evidence = _full_launch_evidence()
        evidence.approvers = ("ic1",)
        evidence.approver_roles = (Role.INVESTMENT_COMMITTEE.value,)
        decision = pipeline.launch(
            ctx, evidence=evidence,
            quota_matches_capacity=True, portfolio_correlation=0.1,
            marginal_information_ratio=0.2, stress_test_passed=True,
            rollback_plan="rb", repro=_full_repro(), holdout=_full_holdout(), supply_chain=_full_supply_chain(),
            deployment=_full_deployment(), permission_diff=_full_permission_diff(),
        )
        assert decision.verdict is Verdict.REJECT
        assert any("双人" in g for g in decision.gaps)

    def test_missing_compliance_officer_rejected(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """首次上线需三类角色：投委会双人 + 合规官。"""
        _declare_all(pipeline)
        pipeline.register_deterministic_baseline(run_id="s1")
        evidence = _full_launch_evidence()
        evidence.approvers = ("ic1", "ic2")
        evidence.approver_roles = (
            Role.INVESTMENT_COMMITTEE.value, Role.INVESTMENT_COMMITTEE.value
        )
        decision = pipeline.launch(
            ctx, evidence=evidence,
            quota_matches_capacity=True, portfolio_correlation=0.1,
            marginal_information_ratio=0.2, stress_test_passed=True,
            rollback_plan="rb", repro=_full_repro(), holdout=_full_holdout(), supply_chain=_full_supply_chain(),
            deployment=_full_deployment(), permission_diff=_full_permission_diff(),
        )
        assert decision.verdict is Verdict.REJECT
        assert any("合规官" in g for g in decision.gaps)

    def test_self_review_rejected(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        _declare_all(pipeline)
        pipeline.register_deterministic_baseline(run_id="s1")
        evidence = _full_launch_evidence()
        evidence.submitted_by = "ic1"
        decision = pipeline.launch(
            ctx, evidence=evidence,
            quota_matches_capacity=True, portfolio_correlation=0.1,
            marginal_information_ratio=0.2, stress_test_passed=True,
            rollback_plan="rb", repro=_full_repro(), holdout=_full_holdout(), supply_chain=_full_supply_chain(),
            deployment=_full_deployment(), permission_diff=_full_permission_diff(),
        )
        assert decision.verdict is Verdict.REJECT
        assert any("自审" in g for g in decision.gaps)

    def test_economic_failure_is_reject_not_blocked(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """证据齐备但经济条件不达标 → REJECT（不是 BLOCKED）。"""
        _declare_all(pipeline)
        pipeline.register_deterministic_baseline(run_id="s1")
        decision = pipeline.launch(
            ctx, evidence=_full_launch_evidence(),
            quota_matches_capacity=True, portfolio_correlation=0.95,
            marginal_information_ratio=0.2, stress_test_passed=True,
            rollback_plan="rb", repro=_full_repro(), holdout=_full_holdout(), supply_chain=_full_supply_chain(),
            deployment=_full_deployment(), permission_diff=_full_permission_diff(),
        )
        assert decision.verdict is Verdict.REJECT
        assert any("相关性" in g for g in decision.gaps)

    def test_missing_rollback_rejected(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        _declare_all(pipeline)
        pipeline.register_deterministic_baseline(run_id="s1")
        decision = pipeline.launch(
            ctx, evidence=_full_launch_evidence(),
            quota_matches_capacity=True, portfolio_correlation=0.1,
            marginal_information_ratio=0.2, stress_test_passed=True,
            rollback_plan=None, repro=_full_repro(), holdout=_full_holdout(), supply_chain=_full_supply_chain(),
            deployment=_full_deployment(), permission_diff=_full_permission_diff(),
        )
        assert decision.verdict is Verdict.REJECT
        assert any("回滚" in g for g in decision.gaps)


class TestOverfittingGateEvidence:
    def test_grey_band_computed_by_gate_not_caller(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """**门禁自己判定灰区** —— 不采信调用方的 grey_band 声明。"""
        decision = pipeline.gate_overfitting(
            ctx, trial_count=10, registry_trustworthy=True,
            dsr=0.92, pbo=0.05,
            yearly_ic_same_sign_rate=0.9, parameter_plateau_decay=0.1,
            purged_kfold_same_sign_rate=0.9,
        )
        assert decision.verdict is Verdict.GREY
        assert decision.metrics_snapshot["grey_band_hit"] is True

    def test_pbo_grey_band(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        decision = pipeline.gate_overfitting(
            ctx, trial_count=10, registry_trustworthy=True,
            dsr=0.99, pbo=0.25,
            yearly_ic_same_sign_rate=0.9, parameter_plateau_decay=0.1,
            purged_kfold_same_sign_rate=0.9,
        )
        assert decision.verdict is Verdict.GREY

    def test_clean_metrics_pass(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        decision = pipeline.gate_overfitting(
            ctx, trial_count=10, registry_trustworthy=True,
            dsr=0.99, pbo=0.10,
            yearly_ic_same_sign_rate=0.9, parameter_plateau_decay=0.1,
            purged_kfold_same_sign_rate=0.9,
        )
        assert decision.verdict is Verdict.PASS

    def test_unregistered_trial_blocked(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """无分母不得计算 —— BLOCKED。"""
        decision = pipeline.gate_overfitting(
            ctx, trial_count=0, registry_trustworthy=True,
            dsr=0.99, pbo=0.10,
            yearly_ic_same_sign_rate=0.9, parameter_plateau_decay=0.1,
            purged_kfold_same_sign_rate=0.9,
        )
        assert decision.verdict is Verdict.BLOCKED

    def test_untrustworthy_registry_blocked(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        decision = pipeline.gate_overfitting(
            ctx, trial_count=10, registry_trustworthy=False,
            dsr=0.99, pbo=0.10,
            yearly_ic_same_sign_rate=0.9, parameter_plateau_decay=0.1,
            purged_kfold_same_sign_rate=0.9,
        )
        assert decision.verdict is Verdict.BLOCKED

    def test_fast_screen_failure_rejects(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """快速筛不过 → 直接退回，不进深度检（PRD 8.5 两段式）。"""
        decision = pipeline.gate_overfitting(
            ctx, trial_count=10, registry_trustworthy=True,
            dsr=0.99, pbo=0.10,
            yearly_ic_same_sign_rate=0.5, parameter_plateau_decay=0.1,
            purged_kfold_same_sign_rate=0.9,
        )
        assert decision.verdict is Verdict.REJECT
        assert decision.metrics_snapshot["fast_screen_passed"] is False

    def test_deep_screen_failure_rejects(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        decision = pipeline.gate_overfitting(
            ctx, trial_count=10, registry_trustworthy=True,
            dsr=0.80, pbo=0.10,
            yearly_ic_same_sign_rate=0.9, parameter_plateau_decay=0.1,
            purged_kfold_same_sign_rate=0.9,
        )
        assert decision.verdict is Verdict.REJECT

    def test_crowding_over_threshold_downgrades(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """组织级拥挤度超限 → 通过但降权（PRD 8.3 Q9）。"""
        decision = pipeline.gate_overfitting(
            ctx, trial_count=10, registry_trustworthy=True,
            dsr=0.99, pbo=0.10,
            yearly_ic_same_sign_rate=0.9, parameter_plateau_decay=0.1,
            purged_kfold_same_sign_rate=0.9,
            crowding_cluster_ratio=0.5,
        )
        assert decision.verdict is Verdict.GREY
        assert any("拥挤" in g for g in decision.gaps)


class TestChangeGate:
    def test_parameter_change_needs_dual_approval(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        decision = pipeline.change(
            ctx, evidence=ChangeEvidence(
                scenario=ReleaseScenario.PARAMETER_CHANGE,
                approvers=("rm1",),
                approver_roles=(Role.RISK_MANAGER.value,),
                risk_manager_approved=True,
            ),
        )
        assert decision.verdict is Verdict.REJECT

    def test_logic_change_needs_re_g3(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        decision = pipeline.change(
            ctx, evidence=ChangeEvidence(
                scenario=ReleaseScenario.PARAMETER_CHANGE,
                logic_change=True, re_g3_passed=False, re_g5_passed=True,
                approvers=("rm1", "ic1"),
                approver_roles=(Role.RISK_MANAGER.value, Role.INVESTMENT_COMMITTEE.value),
                risk_manager_approved=True,
            ),
        )
        assert decision.verdict is Verdict.REJECT
        assert any("G3" in g for g in decision.gaps)

    def test_logic_change_with_re_gates_passes(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        decision = pipeline.change(
            ctx, evidence=ChangeEvidence(
                scenario=ReleaseScenario.PARAMETER_CHANGE,
                logic_change=True, re_g3_passed=True, re_g5_passed=True,
                approvers=("rm1", "ic1"),
                approver_roles=(Role.RISK_MANAGER.value, Role.INVESTMENT_COMMITTEE.value),
                risk_manager_approved=True,
            ),
        )
        assert decision.verdict is Verdict.PASS, decision.gaps

    def test_offline_requires_termination_report(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        decision = pipeline.change(
            ctx, evidence=ChangeEvidence(
                scenario=ReleaseScenario.PARAMETER_CHANGE,
                approvers=("rm1", "ic1"),
                approver_roles=(Role.RISK_MANAGER.value, Role.INVESTMENT_COMMITTEE.value),
                risk_manager_approved=True, offline=True, termination_report=None,
            ),
        )
        assert decision.verdict is Verdict.REJECT
        assert any("终止报告" in g for g in decision.gaps)


class TestGrayGateTwoStage:
    def test_fast_screen_failure_skips_deep(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """快速筛不过直接退回 —— 不做深度检。"""
        decision = pipeline.gray(
            ctx, paper_trading_days=5, max_deviation=0.01,
            deviation_threshold=0.05, slippage_ratio=1.0,
            slippage_threshold=1.5, unexplained_alerts=0,
        )
        assert decision.verdict is Verdict.REJECT
        assert decision.metrics_snapshot["fast_screen_passed"] is False

    def test_deep_failure_rejected(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        decision = pipeline.gray(
            ctx, paper_trading_days=25, max_deviation=0.30,
            deviation_threshold=0.05, slippage_ratio=1.0,
            slippage_threshold=1.5, unexplained_alerts=0,
        )
        assert decision.verdict is Verdict.REJECT

    def test_all_pass(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        decision = pipeline.gray(
            ctx, paper_trading_days=25, max_deviation=0.01,
            deviation_threshold=0.05, slippage_ratio=1.1,
            slippage_threshold=1.5, unexplained_alerts=0,
        )
        assert decision.verdict is Verdict.PASS

    def test_manual_item_required_without_confirmation(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        decision = pipeline.gray(
            ctx, paper_trading_days=25, max_deviation=0.01,
            deviation_threshold=0.05, slippage_ratio=1.1,
            slippage_threshold=1.5, unexplained_alerts=0,
            manual_confirmed=False,
        )
        assert decision.manual_items


class TestDecisionBookkeeping:
    def test_decisions_are_recorded_in_engine(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        pipeline.gate_overfitting(
            ctx, trial_count=10, registry_trustworthy=True,
            dsr=0.99, pbo=0.10,
            yearly_ic_same_sign_rate=0.9, parameter_plateau_decay=0.1,
            purged_kfold_same_sign_rate=0.9,
        )
        assert len(pipeline.engine.decisions) == 1
        assert pipeline.engine.decisions[0].gate_code is GateCode.G3_OVERFIT

    def test_metrics_snapshot_records_release_decision(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        _declare_all(pipeline)
        pipeline.register_deterministic_baseline(run_id="s1")
        decision = pipeline.launch(
            ctx, evidence=_full_launch_evidence(),
            quota_matches_capacity=True, portfolio_correlation=0.1,
            marginal_information_ratio=0.2, stress_test_passed=True,
            rollback_plan="rb", repro=_full_repro(), holdout=_full_holdout(), supply_chain=_full_supply_chain(),
            deployment=_full_deployment(), permission_diff=_full_permission_diff(),
        )
        assert decision.metrics_snapshot["release_approved"] is True
        assert decision.metrics_snapshot["holdout_passed"] is True
