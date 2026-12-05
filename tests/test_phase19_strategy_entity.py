"""STRATEGY 实体测试（PRD 11.1 / 9.5 / 6.3）。

核心命题：
- **策略状态有唯一真源**（不是散落在三个模块）；
- **额度只能经审批变更**（PRD 6.3：G6 没有临时额度通道）；
- **额度 ≤ 容量上限**（PRD 6.3 G6 第①项）；
- **额度变更留痕**（PRD 11.2：后加字段 = 全量重标）。
"""

from __future__ import annotations

import pytest

from quant4.common.enums import LifecycleState
from quant4.errors import ValidationError
from quant4.harness.strategy import StrategyRegistry


class TestRegistration:
    def test_register_creates_draft_strategy(self) -> None:
        reg = StrategyRegistry()
        reg.register(strategy_id="st1", tenant_id="t1", name="策略一")
        snap = reg.snapshot("st1")
        assert snap["strategy_id"] == "st1"
        assert snap["lifecycle_state"] == LifecycleState.DRAFT.value
        assert snap["current_version"] == "v1"
        assert snap["approved_quota"] == 0.0

    def test_duplicate_registration_rejected(self) -> None:
        reg = StrategyRegistry()
        reg.register(strategy_id="st1", tenant_id="t1")
        with pytest.raises(ValidationError):
            reg.register(strategy_id="st1", tenant_id="t1")

    def test_unknown_strategy_raises(self) -> None:
        reg = StrategyRegistry()
        with pytest.raises(ValidationError):
            reg.get("nope")

    def test_lifecycle_state_comes_from_machine(self) -> None:
        """**生命周期状态唯一来源是状态机** —— registry 不自己算。"""
        reg = StrategyRegistry()
        reg.register(strategy_id="st1", tenant_id="t1")
        assert reg.lifecycle_state("st1") is LifecycleState.DRAFT

    def test_snapshot_all(self) -> None:
        reg = StrategyRegistry()
        reg.register(strategy_id="b", tenant_id="t1")
        reg.register(strategy_id="a", tenant_id="t1")
        ids = [s["strategy_id"] for s in reg.snapshot_all()]
        assert ids == ["a", "b"]


class TestQuota:
    def _reg(self) -> StrategyRegistry:
        reg = StrategyRegistry()
        reg.register(strategy_id="st1", tenant_id="t1", capacity_cap=1000)
        return reg

    def test_grant_requires_approval(self) -> None:
        """**额度不能凭空产生**（PRD 6.3：没有临时额度通道）。"""
        reg = self._reg()
        with pytest.raises(ValidationError):
            reg.grant_quota(
                strategy_id="st1", amount=500, capacity_cap=1000,
                approval_id="", granted_by="ic1",
            )

    def test_grant_exceeding_capacity_rejected(self) -> None:
        """额度 > 容量上限 → 拒绝（不是截断）。"""
        reg = self._reg()
        with pytest.raises(ValidationError):
            reg.grant_quota(
                strategy_id="st1", amount=5000, capacity_cap=1000,
                approval_id="ap1", granted_by="ic1",
            )

    def test_negative_quota_rejected(self) -> None:
        reg = self._reg()
        with pytest.raises(ValidationError):
            reg.grant_quota(
                strategy_id="st1", amount=-1, capacity_cap=1000,
                approval_id="ap1", granted_by="ic1",
            )

    def test_grant_persists_quota(self) -> None:
        """**额度必须落库** —— 否则"这策略现在有多少额度"无解。"""
        reg = self._reg()
        reg.grant_quota(
            strategy_id="st1", amount=500, capacity_cap=1000,
            approval_id="ap1", granted_by="ic1",
        )
        assert reg.get("st1").approved_quota == 500
        assert reg.get("st1").approval_id == "ap1"

    def test_grant_history_is_immutable_record(self) -> None:
        reg = self._reg()
        reg.grant_quota(
            strategy_id="st1", amount=500, capacity_cap=1000,
            approval_id="ap1", granted_by="ic1",
        )
        reg.grant_quota(
            strategy_id="st1", amount=800, capacity_cap=1000,
            approval_id="ap2", granted_by="ic1",
        )
        history = reg.grant_history("st1")
        assert len(history) == 2
        assert history[0]["amount"] == 500
        assert history[1]["amount"] == 800
        # 当前值是最后一次
        assert reg.get("st1").approved_quota == 800

    def test_effective_quota_applies_cooldown_ramp(self) -> None:
        """**冷静期档位生效**（PRD 9.5：T+1 20% → T+2 50% → T+3+ 100%）。"""
        reg = self._reg()
        reg.grant_quota(
            strategy_id="st1", amount=1000, capacity_cap=1000,
            approval_id="ap1", granted_by="ic1",
        )
        assert reg.effective_quota("st1", trading_day=1) == 200.0
        assert reg.effective_quota("st1", trading_day=2) == 500.0
        assert reg.effective_quota("st1", trading_day=3) == 1000.0


class TestVersion:
    def test_bump_version(self) -> None:
        reg = StrategyRegistry()
        reg.register(strategy_id="st1", tenant_id="t1")
        reg.bump_version(strategy_id="st1", new_version="v2", approval_id="ap1")
        assert reg.get("st1").current_version == "v2"

    def test_same_version_rejected(self) -> None:
        reg = StrategyRegistry()
        reg.register(strategy_id="st1", tenant_id="t1")
        with pytest.raises(ValidationError):
            reg.bump_version(strategy_id="st1", new_version="v1")

    def test_empty_version_rejected(self) -> None:
        reg = StrategyRegistry()
        reg.register(strategy_id="st1", tenant_id="t1")
        with pytest.raises(ValidationError):
            reg.bump_version(strategy_id="st1", new_version="")


class TestTenantIsolation:
    def test_cross_tenant_access_rejected(self) -> None:
        reg = StrategyRegistry()
        reg.register(strategy_id="st1", tenant_id="t1")
        with pytest.raises(ValidationError):
            reg.assert_tenant("st1", "t2")

    def test_same_tenant_passes(self) -> None:
        reg = StrategyRegistry()
        reg.register(strategy_id="st1", tenant_id="t1")
        reg.assert_tenant("st1", "t1")


class TestPipelineIntegration:
    def test_launch_records_strategy_in_metrics(self) -> None:
        """上线判定要带上策略实体快照 —— 额度与状态可追溯。"""
        from quant4.common.enums import Role, Verdict
        from quant4.harness.gates import GateContext, GateEngine
        from quant4.harness.pipeline import (
            DeploymentIsolationEvidence,
            GatePipeline,
            HoldoutEvidence,
            LaunchEvidence,
            PermissionDiffEvidence,
            ReproEvidence,
            SupplyChainEvidence,
        )
        from quant4.harness.repro import ReproLevel

        registry = StrategyRegistry()
        registry.register(
            strategy_id="st1", tenant_id="t1", capacity_cap=1000
        )
        pipeline = GatePipeline(
            GateEngine(), strategy_registry=registry
        )
        for stage in pipeline.determinism_registry.KNOWN_STAGES:
            pipeline.determinism_registry.declare_deterministic(stage)
        pipeline.register_deterministic_baseline(run_id="st1")

        decision = pipeline.launch(
            GateContext(subject_id="st1", tenant_id="t1"),
            evidence=LaunchEvidence(
                approvers=("ic1", "ic2", "co1"),
                approver_roles=(
                    Role.INVESTMENT_COMMITTEE.value,
                    Role.INVESTMENT_COMMITTEE.value,
                    Role.COMPLIANCE_OFFICER.value,
                ),
                submitted_by="r1",
                determinism_baseline_ready=True,
            ),
            quota_matches_capacity=True,
            portfolio_correlation=0.1,
            marginal_information_ratio=0.2,
            stress_test_passed=True,
            rollback_plan="rb",
            repro=ReproEvidence(
                levels_verified=frozenset({ReproLevel.L2_DAILY}),
                max_abs_diff_by_level={ReproLevel.L2_DAILY.value: 1e-12},
            ),
            holdout=HoldoutEvidence(
                opened=True, passed=True, oos_is_ratio=0.8,
                boxes_used=1, annual_limit=3,
            ),
            supply_chain=SupplyChainEvidence(
                lock_valid=True, sbom_valid=True, signature_valid=True,
                lock_hash="lh", sbom_hash="sh",
            ),
            deployment=DeploymentIsolationEvidence(
                topology_id="topo-1", topology_hash="th",
                signed=True, topology_ok=True,
            ),
            permission_diff=PermissionDiffEvidence(has_changes=False),
        )
        assert decision.verdict is Verdict.PASS, decision.gaps
        assert decision.metrics_snapshot["strategy"]["strategy_id"] == "st1"
