"""上线复现级别闸门测试（PRD 10.2 / 10.4 · Q-2 复现即身份）。

核心命题：
- **上线必须达到 L2** —— L1 只保证绩效指标一致，掩盖不了路径差异；
- **缺项即拒绝** —— 不能"没传就当过了"；
- **容差必须来自声明** —— 不能现场放宽；
- **确定性基线** —— 声明了非确定性的必须有已验证的基线。
"""

from __future__ import annotations

import pytest

from quant4.errors import ReasonCode
from quant4.harness.determinism import (
    DeterminismRegistry,
    NondeterminismKind,
)
from quant4.harness.launch_repro import (
    LAUNCH_REQUIRED_REPRO_LEVEL,
    LaunchReproPolicy,
)
from quant4.harness.repro import ReproEngine, ReproLevel

DAILY_A = [0.001, -0.002, 0.003, 0.0005, -0.001, 0.002]
DAILY_B = [0.001, -0.002, 0.003, 0.0005, -0.001, 0.002]


def _bundle(**kwargs):
    engine = ReproEngine()
    defaults = dict(
        run_id="run-1",
        code_sha="sha",
        data_snapshot_id="snap-1",
        config={"start_date": "2024-01-01", "end_date": "2024-06-30"},
        env_digest="img@sha256:abc",
        random_seed=42,
        cost_model_version="v1",
        risk_model_version="barra-v1",
        calendar_version="cn-v1",
    )
    defaults.update(kwargs)
    return engine.build_bundle(**defaults)


class TestRequiredLevel:
    def test_required_level_is_l2(self) -> None:
        """PRD 10.2：上线评审要求逐日级一致。"""
        assert LAUNCH_REQUIRED_REPRO_LEVEL is ReproLevel.L2_DAILY

    def test_policy_uses_l2_by_default(self) -> None:
        assert LaunchReproPolicy().required_level is ReproLevel.L2_DAILY


def _full_registry() -> DeterminismRegistry:
    """登记全部已知环节为确定性 —— 满足 PRD 10.4 的标注率 100%。"""
    registry = DeterminismRegistry()
    for stage in registry.KNOWN_STAGES:
        registry.declare_deterministic(stage, mitigation="固定配置")
    return registry


class TestCheckFromSeries:
    def test_l2_consistent_passes(self) -> None:
        policy = LaunchReproPolicy(determinism_registry=_full_registry())
        check = policy.check_from_series(
            run_id="run-1", original_daily=DAILY_A, replica_daily=DAILY_B
        )
        assert check.passed is True
        assert check.achieved_level == "L2"

    def test_l2_inconsistent_fails(self) -> None:
        policy = LaunchReproPolicy()
        different = [0.001, -0.002, 0.003, 0.05, -0.001, 0.002]
        check = policy.check_from_series(
            run_id="run-1", original_daily=DAILY_A, replica_daily=different
        )
        assert check.passed is False
        assert check.reason_code == ReasonCode.NOT_REPRODUCIBLE.value

    def test_length_mismatch_fails(self) -> None:
        policy = LaunchReproPolicy()
        check = policy.check_from_series(
            run_id="run-1", original_daily=DAILY_A, replica_daily=DAILY_A[:3]
        )
        assert check.passed is False

    def test_l1_only_fails(self) -> None:
        """**L1 不够** —— 绩效指标一致掩盖不了路径差异。"""
        policy = LaunchReproPolicy()
        comparison = ReproEngine().compare_results(
            {"sharpe": 1.2}, {"sharpe": 1.2}, level=ReproLevel.L1_RESULT
        )
        check = policy.check(run_id="run-1", comparison=comparison)
        assert check.passed is False
        assert check.checks["repro_level_sufficient"] is False
        assert any("复现级别" in g for g in check.gaps)

    def test_l3_accepted(self) -> None:
        """L3 优于 L2 —— 更严的级别应当放行。"""
        policy = LaunchReproPolicy(determinism_registry=_full_registry())
        comparison = ReproEngine().compare_fills(
            [{"t": 1, "p": 10.0, "q": 100}],
            [{"t": 1, "p": 10.0, "q": 100}],
        )
        check = policy.check(run_id="run-1", comparison=comparison)
        assert check.passed is True
        assert check.achieved_level == "L3"


class TestCheckEvidence:
    """取证式校验 —— 供流水线使用。"""

    def test_l2_verified_passes(self) -> None:
        policy = LaunchReproPolicy(determinism_registry=_full_registry())
        check = policy.check_evidence(
            run_id="run-1",
            levels_verified=frozenset({ReproLevel.L2_DAILY}),
            max_abs_diff_by_level={"L2": 0.0},
        )
        assert check.passed is True

    def test_missing_l2_fails(self) -> None:
        policy = LaunchReproPolicy()
        check = policy.check_evidence(
            run_id="run-1",
            levels_verified=frozenset({ReproLevel.L1_RESULT}),
            max_abs_diff_by_level={"L1": 0.0},
        )
        assert check.passed is False
        assert any("L2" in g for g in check.gaps)

    def test_empty_levels_fails(self) -> None:
        policy = LaunchReproPolicy()
        check = policy.check_evidence(run_id="run-1", levels_verified=frozenset())
        assert check.passed is False

    def test_l2_diff_over_tolerance_fails(self) -> None:
        policy = LaunchReproPolicy()
        check = policy.check_evidence(
            run_id="run-1",
            levels_verified=frozenset({ReproLevel.L2_DAILY}),
            max_abs_diff_by_level={"L2": 1e-4},
        )
        assert check.passed is False
        assert any("超过容差" in g for g in check.gaps)

    def test_l3_only_passes(self) -> None:
        policy = LaunchReproPolicy(determinism_registry=_full_registry())
        check = policy.check_evidence(
            run_id="run-1",
            levels_verified=frozenset({ReproLevel.L3_MATCH}),
            max_abs_diff_by_level={"L2": 0.0},
        )
        assert check.passed is True
        assert check.achieved_level == "L3"

    def test_nondeterministic_without_reason_fails(self) -> None:
        """**容差必须来自声明** —— 不能现场放宽。"""
        policy = LaunchReproPolicy(determinism_registry=_full_registry())
        check = policy.check_evidence(
            run_id="run-1",
            levels_verified=frozenset({ReproLevel.L2_DAILY}),
            max_abs_diff_by_level={"L2": 0.0},
            nondeterministic=True,
            nondeterminism_reasons=(),
        )
        assert check.passed is False
        assert any("非确定性来源" in g for g in check.gaps)

    def test_nondeterministic_with_reason_passes(self) -> None:
        policy = LaunchReproPolicy(determinism_registry=_full_registry())
        check = policy.check_evidence(
            run_id="run-1",
            levels_verified=frozenset({ReproLevel.L2_DAILY}),
            max_abs_diff_by_level={"L2": 0.0},
            nondeterministic=True,
            nondeterminism_reasons=("gpu_float_reduction_order",),
        )
        assert check.passed is True


class TestDeterministicBaseline:
    """PRD 10.4：声明 nondeterministic=true 必须有确定性基线。"""

    def test_undeclared_stages_fail(self) -> None:
        """标注率必须 100% —— 不能有"悄悄不确定"的环节。"""
        registry = DeterminismRegistry()
        policy = LaunchReproPolicy(determinism_registry=registry)
        check = policy.check_evidence(
            run_id="run-1",
            levels_verified=frozenset({ReproLevel.L2_DAILY}),
            max_abs_diff_by_level={"L2": 0.0},
            stages=["gpu_inference"],
        )
        assert check.passed is False
        assert any("未登记" in g for g in check.gaps)

    def test_declared_deterministic_passes(self) -> None:
        registry = DeterminismRegistry()
        registry.declare_deterministic("gpu_inference", mitigation="固定线程数")
        policy = LaunchReproPolicy(determinism_registry=registry)
        check = policy.check_evidence(
            run_id="run-1",
            levels_verified=frozenset({ReproLevel.L2_DAILY}),
            max_abs_diff_by_level={"L2": 0.0},
            stages=["gpu_inference"],
        )
        assert check.passed is True

    def test_nondeterministic_without_baseline_fails(self) -> None:
        """声明了非确定性却拿不出基线 → 拦下。"""
        registry = _full_registry()
        registry.declare_nondeterministic(
            "gpu_inference",
            kind=NondeterminismKind.GPU_FLOAT_REDUCTION,
            tolerance=0.005,
            reason="float_order",
        )
        policy = LaunchReproPolicy(determinism_registry=registry)
        check = policy.check_evidence(
            run_id="run-1",
            levels_verified=frozenset({ReproLevel.L2_DAILY}),
            max_abs_diff_by_level={"L2": 0.0},
            stages=["gpu_inference"],
        )
        assert check.passed is False
        assert any("基线" in g for g in check.gaps)


class TestReportShape:
    def test_to_dict_has_required_fields(self) -> None:
        policy = LaunchReproPolicy()
        check = policy.check_from_series(
            run_id="run-1", original_daily=DAILY_A, replica_daily=DAILY_B
        )
        d = check.to_dict()
        assert set(d) >= {
            "passed", "achieved_level", "required_level",
            "checks", "gaps", "reason_code",
        }
        assert d["required_level"] == "L2"

    def test_all_checks_named(self) -> None:
        """四个检查项各自独立 —— 不能合并成一个笼统的"通过"。"""
        policy = LaunchReproPolicy()
        check = policy.check_from_series(
            run_id="run-1", original_daily=DAILY_A, replica_daily=DAILY_B
        )
        assert set(check.checks) == {
            "repro_level_sufficient",
            "comparison_consistent",
            "tolerance_source_declared",
            "deterministic_baseline",
        }


class TestGateIntegration:
    """G6 上线门必须强制 L2 —— 这是本轮的核心命题。"""

    def _ctx(self):
        from quant4.harness.gates import GateContext

        return GateContext(subject_id="st-1", tenant_id="t1")

    def _call(self, **overrides):
        from quant4.harness.gates import GateEngine

        kwargs = dict(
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
        kwargs.update(overrides)
        return GateEngine().gate_launch(self._ctx(), **kwargs)

    def test_gate_requires_l2(self) -> None:
        decision = self._call(repro_level="L1")
        assert decision.verdict.value == "REJECT"
        assert any("复现级别" in g for g in decision.gaps)

    def test_gate_requires_repro_level_present(self) -> None:
        decision = self._call(repro_level=None)
        assert decision.verdict.value == "REJECT"
        assert any("未提供复现级别" in g for g in decision.gaps)

    def test_gate_requires_consistency(self) -> None:
        decision = self._call(repro_consistent=False)
        assert decision.verdict.value == "REJECT"
        assert any("复现比对不一致" in g for g in decision.gaps)

    def test_gate_passes_with_l2(self) -> None:
        assert self._call().verdict.value == "PASS"

    def test_gate_passes_with_l3(self) -> None:
        assert self._call(repro_level="L3").verdict.value == "PASS"

    def test_gate_rejects_unverified_baseline(self) -> None:
        decision = self._call(deterministic_baseline_verified=False)
        assert decision.verdict.value == "REJECT"
        assert any("确定性基线" in g for g in decision.gaps)

    def test_gate_records_thresholds(self) -> None:
        decision = self._call()
        assert decision.thresholds["required_repro_level"] == "L2"


class TestPipelineDelegation:
    """流水线与门禁必须共用同一套规则 —— 单一真源。"""

    def test_pipeline_blocks_missing_l2(self) -> None:
        from quant4.harness.gates import GateContext
        from quant4.harness.pipeline import GatePipeline

        pipeline = GatePipeline()
        decision = pipeline.launch(
            GateContext(subject_id="st-1", tenant_id="t1"),
            evidence=_evidence(),
            quota_matches_capacity=True,
            portfolio_correlation=0.1,
            marginal_information_ratio=0.3,
            stress_test_passed=True,
            rollback_plan="plan",
            holdout=_holdout(),
        )
        assert decision.verdict.value == "BLOCKED"
        assert any("L2" in g for g in decision.gaps)

    def test_pipeline_allows_l2(self) -> None:
        from quant4.harness.gates import GateContext
        from quant4.harness.pipeline import GatePipeline
        from quant4.harness.repro import ReproLevel

        pipeline = GatePipeline(determinism_registry=_full_registry())
        decision = pipeline.launch(
            GateContext(subject_id="st-1", tenant_id="t1"),
            evidence=_evidence(),
            quota_matches_capacity=True,
            portfolio_correlation=0.1,
            marginal_information_ratio=0.3,
            stress_test_passed=True,
            rollback_plan="plan",
            repro=_repro_evidence({ReproLevel.L2_DAILY}),
            holdout=_holdout(),
            supply_chain=_supply_chain(),
            deployment=_deployment(), permission_diff=_permission_diff(),
        )
        assert decision.verdict.value != "BLOCKED"

    def test_pipeline_and_gate_agree_on_l1(self) -> None:
        """**同一套规则** —— 流水线与门禁对 L1 的判断必须一致。

        这条测试是"单一真源"的守卫：如果两边各写一套判定，
        迟早有一边漏掉要求。
        """
        from quant4.harness.gates import GateContext, GateEngine
        from quant4.harness.pipeline import GatePipeline
        from quant4.harness.repro import ReproLevel

        # 门禁：L1 → REJECT
        gate_decision = GateEngine().gate_launch(
            GateContext(subject_id="st-1", tenant_id="t1"),
            approver_1="alice", approver_2="bob",
            quota_matches_capacity=True, portfolio_correlation=0.1,
            marginal_information_ratio=0.3, stress_test_passed=True,
            rollback_plan="plan",
            repro_level="L1", repro_consistent=True,
        )
        assert gate_decision.verdict.value == "REJECT"

        # 流水线：只有 L1 → BLOCKED
        pipeline_decision = GatePipeline(
            determinism_registry=_full_registry()
        ).launch(
            GateContext(subject_id="st-1", tenant_id="t1"),
            evidence=_evidence(),
            quota_matches_capacity=True, portfolio_correlation=0.1,
            marginal_information_ratio=0.3, stress_test_passed=True,
            rollback_plan="plan",
            repro=_repro_evidence({ReproLevel.L1_RESULT}),
            holdout=_holdout(),
            supply_chain=_supply_chain(),
            deployment=_deployment(), permission_diff=_permission_diff(),
        )
        assert pipeline_decision.verdict.value == "BLOCKED"
        assert any("L2" in g for g in pipeline_decision.gaps)


def _evidence():
    from quant4.common.enums import Role
    from quant4.harness.pipeline import LaunchEvidence

    return LaunchEvidence(
        approvers=("R5:chair", "R3:risk", "R4:compliance"),
        approver_roles=(
            Role.INVESTMENT_COMMITTEE.value,
            Role.RISK_MANAGER.value,
            Role.COMPLIANCE_OFFICER.value,
        ),
        submitted_by="R1:alice",
        determinism_baseline_ready=True,
        holdout_passed=True,
    )


def _holdout():
    from quant4.harness.pipeline import HoldoutEvidence

    return HoldoutEvidence(
        opened=True,
        passed=True,
        oos_is_ratio=0.8,
        boxes_used=1,
        annual_limit=3,
        ticket_id="ht-1",
    )


def _supply_chain():
    from quant4.harness.pipeline import SupplyChainEvidence

    return SupplyChainEvidence(
        lock_valid=True,
        sbom_valid=True,
        signature_valid=True,
        lock_hash="lh",
        sbom_hash="sh",
    )


def _deployment():
    """通过部署隔离核查的取证材料（PRD 9.1 / 15.2 第 4 项）。"""
    from quant4.harness.pipeline import DeploymentIsolationEvidence

    return DeploymentIsolationEvidence(
        topology_id="topo-1", topology_hash="th",
        signed=True, topology_ok=True,
    )


def _permission_diff():
    """无权限变更的快照 diff 取证材料（PRD 9.4）。"""
    from quant4.harness.pipeline import PermissionDiffEvidence

    return PermissionDiffEvidence(has_changes=False)


def _repro_evidence(levels):
    from quant4.harness.pipeline import ReproEvidence

    return ReproEvidence(
        levels_verified=frozenset(levels),
        max_abs_diff_by_level={l.value: 0.0 for l in levels},
        replica_bundle_hash="bh",
        independent_rerun_done=True,
    )
