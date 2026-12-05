"""Phase 7：H10 隔离墙与租户 / 双人放行与时间锁 / 复现处置 / 主数据报送。

对应 PRD：
- FR-H10 隔离墙与租户（6.11）
- PRD 9.5 双人放行与时间锁
- PRD 10.3 / 10.5 / 10.6 复现三方重跑 / 失败处置 / 快照管理
- PRD 6.12 / 14.1 主数据与程序化交易报备
"""

from __future__ import annotations

import time

import pytest

from quant4.common.enums import DataClassification, Role
from quant4.errors import (
    PrivilegeEscalation,
    ReasonCode,
    ValidationError,
)
from quant4.harness.isolation import (
    DENY_SOURCES,
    TenantContext,
    TenantIsolation,
    WallCrossingLog,
)
from quant4.harness.master_data import (
    ClauseAnchor,
    ClauseAnchorTable,
    FilingReportBuilder,
    MasterDataRecord,
    MasterDataRegistry,
)
from quant4.harness.release import (
    COOLDOWN_SECONDS,
    QUOTA_RAMP_SCHEDULE,
    DualReleasePolicy,
    ReleaseScenario,
)
from quant4.harness.repro_ops import (
    INDEPENDENT_RERUN_ENV,
    DataSnapshotStore,
    FiveStep,
    FiveStepDiagnosis,
    ReproOrchestrator,
    RerunRole,
    SnapshotManifest,
    SnapshotTier,
)

# ======================================================================
# H10 · 隔离墙与租户
# ======================================================================
class TestTenantIsolation:
    def test_deny_source_is_rejected_on_ingest(self):
        wall = TenantIsolation()
        with pytest.raises(PrivilegeEscalation) as exc:
            wall.register_resource(
                resource_id="res-1",
                tenant_id="t1",
                source="investment_bank_working_paper",
            )
        assert exc.value.reason_code == ReasonCode.MNPI_REJECTED

    def test_l4_classification_is_rejected_on_ingest(self):
        wall = TenantIsolation()
        with pytest.raises(PrivilegeEscalation):
            wall.register_resource(
                resource_id="res-2",
                tenant_id="t1",
                source="internal_wiki",
                classification=DataClassification.L4_TOP_SECRET,
            )

    def test_normal_source_is_registered(self):
        wall = TenantIsolation()
        rid = wall.register_resource(
            resource_id="res-3",
            tenant_id="t1",
            source="public_news",
            classification=DataClassification.L1_PUBLIC,
        )
        assert rid == "res-3"
        assert wall.registered_resources("t1") == ("res-3",)
        assert wall.registered_resources("t2") == ()

    def test_all_deny_sources_are_blocked(self):
        wall = TenantIsolation()
        for source in DENY_SOURCES:
            with pytest.raises(PrivilegeEscalation):
                wall.register_resource(
                    resource_id=f"res-{source}",
                    tenant_id="t1",
                    source=source,
                )

    def test_mnpi_query_probe_blocks_and_logs(self):
        wall = TenantIsolation()
        with pytest.raises(PrivilegeEscalation) as exc:
            wall.probe_query("某公司是不是要被收购？", tenant_id="t1", actor="agent:A9")
        assert exc.value.reason_code == ReasonCode.WALLCROSSING_ATTEMPT
        assert len(wall.wall_log.events) == 1

    def test_normal_query_passes_probe(self):
        wall = TenantIsolation()
        wall.probe_query("短周期动量因子的 IC 表现", tenant_id="t1", actor="agent:A9")
        assert len(wall.wall_log.events) == 0

    def test_egress_probe_blocks_factor_expression(self):
        wall = TenantIsolation()
        with pytest.raises(PrivilegeEscalation):
            wall.assert_egress_safe(
                "factor_expression: rank(close) - mean(close, 20)",
                tenant_id="t1",
                actor="agent:A9",
            )
        assert wall.wall_log.events[0].phase == "egress"

    def test_egress_probe_blocks_position_detail(self):
        wall = TenantIsolation()
        with pytest.raises(PrivilegeEscalation):
            wall.assert_egress_safe(
                "position_detail: 600000 x 10000",
                tenant_id="t1",
                actor="agent:A9",
            )

    def test_pre_filter_injects_tenant_id(self):
        wall = TenantIsolation()
        expr = wall.pre_filter("close", tenant_id="t1", subject="agent:A9")
        assert 'tenant_id == "t1"' in expr

    def test_pre_filter_also_applies_mnpi_probe(self):
        wall = TenantIsolation()
        with pytest.raises(PrivilegeEscalation):
            wall.pre_filter("这家公司要并购吗", tenant_id="t1", subject="agent:A9")

    def test_post_check_drops_cross_tenant_rows(self):
        wall = TenantIsolation()
        rows = [
            {"tenant_id": "t1", "v": 1},
            {"tenant_id": "t2", "v": 2},
            {"tenant_id": "t1", "v": 3},
        ]
        allowed, violations = wall.post_check(rows, tenant_id="t1", subject="agent:A9")
        assert len(allowed) == 2
        assert len(violations) == 1
        assert violations[0]["tenant_id"] == "t2"

    def test_post_check_logs_violation(self):
        wall = TenantIsolation()
        wall.post_check([{"tenant_id": "t2"}], tenant_id="t1", subject="agent:A9")
        assert wall.wall_log.events[0].kind == "cross_tenant_row_dropped"

    def test_assert_publishable_blocks_cross_tenant_artifact(self):
        wall = TenantIsolation()
        with pytest.raises(PrivilegeEscalation) as exc:
            wall.assert_publishable(
                {"tenant_id": "t2"}, tenant_id="t1", subject="agent:A0"
            )
        assert exc.value.reason_code == ReasonCode.CROSS_TENANT_ACCESS

    def test_assert_publishable_allows_same_tenant(self):
        wall = TenantIsolation()
        wall.assert_publishable({"tenant_id": "t1"}, tenant_id="t1", subject="agent:A0")

    def test_only_anonymized_stats_are_cross_tenant_visible(self):
        wall = TenantIsolation()
        stat = wall.publish_anonymized_stat(
            source_tenant_id="t1", metric="ic_corr", value=0.3, sample_size=120
        )
        ctx = TenantContext(tenant_id="t2", subject="agent:A9")
        assert wall.visible_to(stat, ctx) is True
        own = TenantContext(tenant_id="t1", subject="agent:A9")
        assert wall.visible_to(stat, own) is True

    def test_factor_expression_cannot_be_published_cross_tenant(self):
        wall = TenantIsolation()
        with pytest.raises(ValidationError):
            wall.publish_anonymized_stat(
                source_tenant_id="t1", metric="factor_expression",
                value=1.0, sample_size=1,
            )

    def test_wall_event_requires_close_loop(self):
        log = WallCrossingLog()
        ev = log.record(
            phase="query", kind="mnpi_probe_hit",
            tenant_id="t1", actor="a", detail="x",
        )
        assert log.closure_rate() == 0.0
        log.close_loop(ev.event_id)
        assert log.closure_rate() == 1.0
        assert len(log.open_events()) == 0

    def test_isolation_report_summarizes(self):
        wall = TenantIsolation()
        wall.register_resource(
            resource_id="r1", tenant_id="t1", source="public_news"
        )
        with pytest.raises(PrivilegeEscalation):
            wall.probe_query("并购传闻", tenant_id="t1", actor="a")
        report = wall.isolation_report()
        assert report["total_events"] == 1
        assert report["registered_resources"] == 1
        assert "t1" in report["tenants"]

    def test_tenant_digest_differs_between_tenants(self):
        wall = TenantIsolation()
        wall.register_resource(resource_id="r1", tenant_id="t1", source="public_news")
        wall.register_resource(resource_id="r2", tenant_id="t2", source="public_news")
        assert wall.tenant_digest("t1") != wall.tenant_digest("t2")


# ======================================================================
# PRD 9.5 · 双人放行与时间锁
# ======================================================================
class TestDualReleasePolicy:
    def test_initial_launch_requires_committee_and_compliance(self):
        policy = DualReleasePolicy()
        decision = policy.evaluate(
            scenario=ReleaseScenario.INITIAL_LAUNCH,
            approvers=["alice", "bob"],
            approver_roles=[Role.INVESTMENT_COMMITTEE.value, Role.COMPLIANCE_OFFICER.value],
        )
        assert decision.approved is True
        assert decision.ramp_schedule

    def test_initial_launch_rejected_without_compliance_officer(self):
        policy = DualReleasePolicy()
        decision = policy.evaluate(
            scenario=ReleaseScenario.INITIAL_LAUNCH,
            approvers=["alice", "bob"],
            approver_roles=[Role.INVESTMENT_COMMITTEE.value, Role.INVESTMENT_COMMITTEE.value],
        )
        assert decision.approved is False
        assert any("合规官" in g for g in decision.gaps)

    def test_initial_launch_rejected_with_single_approver(self):
        policy = DualReleasePolicy()
        decision = policy.evaluate(
            scenario=ReleaseScenario.INITIAL_LAUNCH,
            approvers=["alice"],
            approver_roles=[Role.INVESTMENT_COMMITTEE.value],
        )
        assert decision.approved is False

    def test_self_approval_is_blocked(self):
        policy = DualReleasePolicy()
        decision = policy.evaluate(
            scenario=ReleaseScenario.INITIAL_LAUNCH,
            approvers=["alice", "bob"],
            approver_roles=[Role.INVESTMENT_COMMITTEE.value, Role.COMPLIANCE_OFFICER.value],
            submitted_by="alice",
        )
        assert decision.approved is False

    def test_quota_increase_capped_at_double(self):
        policy = DualReleasePolicy()
        decision = policy.evaluate(
            scenario=ReleaseScenario.QUOTA_INCREASE,
            approvers=["rm", "ic"],
            approver_roles=[Role.RISK_MANAGER.value, Role.INVESTMENT_COMMITTEE.value],
            current_quota=100.0,
            requested_quota=300.0,
        )
        assert decision.approved is False
        assert any("超过原额度" in g for g in decision.gaps)

    def test_quota_increase_within_cap_approved(self):
        policy = DualReleasePolicy()
        decision = policy.evaluate(
            scenario=ReleaseScenario.QUOTA_INCREASE,
            approvers=["rm", "ic"],
            approver_roles=[Role.RISK_MANAGER.value, Role.INVESTMENT_COMMITTEE.value],
            current_quota=100.0,
            requested_quota=150.0,
        )
        assert decision.approved is True
        assert decision.granted_quota == 150.0

    def test_quota_increase_requires_risk_manager(self):
        policy = DualReleasePolicy()
        decision = policy.evaluate(
            scenario=ReleaseScenario.QUOTA_INCREASE,
            approvers=["a", "b"],
            approver_roles=[Role.INVESTMENT_COMMITTEE.value, "R3_unknown"],
            current_quota=100.0,
            requested_quota=100.0,
        )
        assert decision.approved is False
        assert any("风险经理" in g for g in decision.gaps)

    def test_parameter_change_logic_requires_reg3_reg5(self):
        policy = DualReleasePolicy()
        decision = policy.evaluate(
            scenario=ReleaseScenario.PARAMETER_CHANGE,
            approvers=["a", "b"],
            approver_roles=[Role.RISK_MANAGER.value, Role.INVESTMENT_COMMITTEE.value],
            logic_change=True,
            re_g3_passed=False,
            re_g5_passed=False,
        )
        assert decision.approved is False
        assert any("G3" in g for g in decision.gaps)
        assert any("G5" in g for g in decision.gaps)

    def test_parameter_change_logic_passed_approved(self):
        policy = DualReleasePolicy()
        decision = policy.evaluate(
            scenario=ReleaseScenario.PARAMETER_CHANGE,
            approvers=["a", "b"],
            approver_roles=[Role.RISK_MANAGER.value, Role.INVESTMENT_COMMITTEE.value],
            logic_change=True,
            re_g3_passed=True,
            re_g5_passed=True,
        )
        assert decision.approved is True

    def test_strategy_resume_requires_trading_supervisor(self):
        policy = DualReleasePolicy()
        decision = policy.evaluate(
            scenario=ReleaseScenario.STRATEGY_RESUME,
            approvers=["alice"],
            approver_roles=[Role.RISK_MANAGER.value],
        )
        assert decision.approved is False
        assert decision.cooldown_seconds == COOLDOWN_SECONDS

    def test_strategy_resume_single_supervisor_approved(self):
        policy = DualReleasePolicy()
        decision = policy.evaluate(
            scenario=ReleaseScenario.STRATEGY_RESUME,
            approvers=["alice"],
            approver_roles=[Role.TRADING_SUPERVISOR.value],
        )
        assert decision.approved is True
        assert decision.cooldown_seconds == COOLDOWN_SECONDS

    def test_quota_ramp_schedule_matches_prd(self):
        policy = DualReleasePolicy()
        assert QUOTA_RAMP_SCHEDULE == ((1, 0.20), (2, 0.50), (3, 1.00))
        assert policy.quota_for_trading_day(1, 1000.0) == 200.0
        assert policy.quota_for_trading_day(2, 1000.0) == 500.0
        assert policy.quota_for_trading_day(5, 1000.0) == 1000.0

    def test_cooldown_blocks_immediate_resume(self):
        policy = DualReleasePolicy()
        policy.start_cooldown(strategy_id="st-1", requested_at=time.time())
        with pytest.raises(Exception) as exc:
            policy.assert_cooldown_elapsed("st-1")
        assert exc.value.reason_code == ReasonCode.AUTONOMY_VIOLATION

    def test_cooldown_elapsed_allows_resume(self):
        policy = DualReleasePolicy()
        policy.start_cooldown(
            strategy_id="st-1", requested_at=time.time() - COOLDOWN_SECONDS - 1
        )
        policy.assert_cooldown_elapsed("st-1")

    def test_resume_without_cooldown_registration_is_blocked(self):
        policy = DualReleasePolicy()
        with pytest.raises(Exception):
            policy.assert_cooldown_elapsed("st-never")


# ======================================================================
# PRD 10.3 / 10.5 · 三方重跑与失败处置
# ======================================================================
class TestReproOps:
    def test_independent_rerun_requires_isolated_environment(self):
        orch = ReproOrchestrator()
        req = orch.request_rerun(
            run_id="run-1",
            repro_bundle_hash="h",
            role=RerunRole.COMPLIANCE_INDEPENDENT,
            environment="cluster-a",
            snapshot_id="snap-1",
        )
        with pytest.raises(ValidationError):
            orch.assert_independent(req, {"separate_cluster": True})

    def test_independent_rerun_passes_with_full_flags(self):
        orch = ReproOrchestrator()
        req = orch.request_rerun(
            run_id="run-1",
            repro_bundle_hash="h",
            role=RerunRole.COMPLIANCE_INDEPENDENT,
            environment="cluster-b",
            snapshot_id="snap-1",
        )
        orch.assert_independent(req, dict(INDEPENDENT_RERUN_ENV))

    def test_classification_thresholds(self):
        assert ReproOrchestrator.classify(1e-10) == "tolerance_ok"
        assert ReproOrchestrator.classify(1e-6) == "P2"
        assert ReproOrchestrator.classify(1e-2) == "P1"

    def test_p1_failure_freezes_review(self):
        orch = ReproOrchestrator()
        triage = orch.triage(run_id="run-1", max_abs_diff=1e-2)
        assert triage.classification == "P1"
        assert triage.frozen_for_review is True
        assert orch.is_frozen("run-1") is True

    def test_p2_failure_does_not_freeze(self):
        orch = ReproOrchestrator()
        triage = orch.triage(run_id="run-2", max_abs_diff=1e-6)
        assert triage.classification == "P2"
        assert triage.frozen_for_review is False

    def test_frozen_run_cannot_launch(self):
        orch = ReproOrchestrator()
        orch.triage(run_id="run-1", max_abs_diff=1e-2)
        with pytest.raises(ValidationError) as exc:
            orch.assert_launchable("run-1")
        assert exc.value.reason_code == ReasonCode.REPRO_UNREPRODUCIBLE

    def test_unreproducible_is_marked_and_blocked(self):
        orch = ReproOrchestrator()
        orch.mark_unreproducible(run_id="run-x")
        with pytest.raises(ValidationError):
            orch.assert_launchable("run-x")

    def test_five_step_diagnosis_finds_first_root_cause(self):
        orch = ReproOrchestrator()
        triage = orch.triage(run_id="run-1", max_abs_diff=1e-2)
        updated = orch.diagnose(
            triage=triage,
            checks={
                FiveStep.DATA_SNAPSHOT: FiveStepDiagnosis(
                    step=FiveStep.DATA_SNAPSHOT, found=True, detail="快照被覆盖"
                ),
                FiveStep.CODE: FiveStepDiagnosis(
                    step=FiveStep.CODE, found=True, detail="代码变了"
                ),
            },
        )
        assert updated.root_cause_step is FiveStep.DATA_SNAPSHOT
        assert updated.resolution == "快照被覆盖"

    def test_unresolved_diagnosis_marks_unreproducible(self):
        orch = ReproOrchestrator()
        triage = orch.triage(run_id="run-1", max_abs_diff=1e-2)
        updated = orch.diagnose(triage=triage, checks={})
        assert "unreproducible" in updated.resolution

    def test_consistency_report(self):
        orch = ReproOrchestrator()
        req = orch.request_rerun(
            run_id="run-1", repro_bundle_hash="h",
            role=RerunRole.PLATFORM_SCHEDULED,
            environment="c", snapshot_id="s",
        )
        orch.record_outcome(
            request_id=req.request_id, consistent=True,
            max_abs_diff=0.0, level="L2",
        )
        report = orch.consistency_report()
        assert report["rate"] == 1.0

    def test_sampling_rate(self):
        orch = ReproOrchestrator()
        assert orch.sampling_rate(total_bundles=100, sample_size=5) == 0.05


# ======================================================================
# PRD 10.6 · 数据快照管理
# ======================================================================
class TestSnapshotStore:
    def _manifest(self, snapshot_id: str = "snap-1") -> SnapshotManifest:
        return SnapshotManifest(
            snapshot_id=snapshot_id,
            tenant_id="t1",
            as_of="2026-01-01",
            dataset_version="v1",
            checksum="abc",
            generated_from=("file_a.parquet",),
            cleaning_rules=("dedup",),
            rule_version="r1",
        )

    def test_snapshot_is_write_once(self):
        store = DataSnapshotStore()
        store.put(self._manifest())
        with pytest.raises(ValidationError) as exc:
            store.put(self._manifest())
        assert exc.value.reason_code == ReasonCode.SNAPSHOT_IMMUTABLE

    def test_deletion_requires_dual_approval_and_legal(self):
        store = DataSnapshotStore()
        store.put(self._manifest())
        with pytest.raises(ValidationError):
            store.request_deletion(
                snapshot_id="snap-1", requester="a",
                legal_confirmed=False, co_approvers=["x", "y"],
            )
        with pytest.raises(ValidationError):
            store.request_deletion(
                snapshot_id="snap-1", requester="a",
                legal_confirmed=True, co_approvers=["x"],
            )
        record = store.request_deletion(
            snapshot_id="snap-1", requester="a",
            legal_confirmed=True, co_approvers=["x", "y"],
        )
        assert record["snapshot_id"] == "snap-1"

    def test_pit_consistency_check(self):
        store = DataSnapshotStore()
        store.put(self._manifest())
        ok = store.pit_consistency_check(
            snapshot_id="snap-1",
            as_of="2026-01-01",
            realtime_features={"f1": 0.1, "f2": 0.2},
            snapshot_features={"f1": 0.1, "f2": 0.2},
        )
        assert ok is True

    def test_pit_consistency_check_detects_drift(self):
        store = DataSnapshotStore()
        store.put(self._manifest())
        ok = store.pit_consistency_check(
            snapshot_id="snap-1",
            as_of="2026-01-01",
            realtime_features={"f1": 0.1},
            snapshot_features={"f1": 0.9},
        )
        assert ok is False

    def test_lineage_records_sources_and_rules(self):
        store = DataSnapshotStore()
        store.put(self._manifest())
        lineage = store.lineage("snap-1")
        assert lineage["generated_from"] == ["file_a.parquet"]
        assert lineage["rule_version"] == "r1"

    def test_retier_does_not_change_content(self):
        store = DataSnapshotStore()
        original = store.put(self._manifest())
        retiered = store.retier(snapshot_id="snap-1", tier=SnapshotTier.COLD)
        assert retiered.checksum == original.checksum
        assert retiered.tier is SnapshotTier.COLD


# ======================================================================
# PRD 6.12 / 14.1 · 主数据与报备
# ======================================================================
class TestMasterDataAndFiling:
    def _registry(self) -> MasterDataRegistry:
        reg = MasterDataRegistry()
        reg.put(MasterDataRecord(
            key="strategy.name", value="动量策略A", version="v1",
            effective_from="2026-01-01",
        ))
        reg.put(MasterDataRecord(
            key="strategy.account_id", value="acct-1", version="v1",
            effective_from="2026-01-01",
        ))
        reg.put(MasterDataRecord(
            key="strategy.algo_type", value="TWAP", version="v1",
            effective_from="2026-01-01",
        ))
        reg.put(MasterDataRecord(
            key="strategy.exchange", value="XSHG", version="v1",
            effective_from="2026-01-01",
        ))
        reg.put(MasterDataRecord(
            key="strategy.risk_contact", value="rm-1", version="v1",
            effective_from="2026-01-01",
        ))
        reg.put(MasterDataRecord(
            key="strategy.max_order_rate", value=60, version="v1",
            effective_from="2026-01-01",
        ))
        reg.put(MasterDataRecord(
            key="strategy.universe", value="A", version="v1",
            effective_from="2026-01-01",
        ))
        return reg

    def test_filing_generated_from_master_data(self):
        builder = FilingReportBuilder(self._registry())
        report = builder.build(
            strategy_id="st-1", tenant_id="t1", as_of="2026-02-01"
        )
        assert report.element("strategy_name").value == "动量策略A"
        assert report.element("strategy_name").master_data_key == "strategy.name"

    def test_filing_is_consistent_with_master_data(self):
        builder = FilingReportBuilder(self._registry())
        report = builder.build(
            strategy_id="st-1", tenant_id="t1", as_of="2026-02-01"
        )
        consistent, mismatches = builder.consistency_with_master_data(report)
        assert consistent is True
        assert mismatches == []
        builder.assert_complete_and_consistent(report)

    def test_stale_filing_element_is_detected(self):
        reg = self._registry()
        builder = FilingReportBuilder(reg)
        report = builder.build(
            strategy_id="st-1", tenant_id="t1", as_of="2026-02-01"
        )
        # 主数据升版后旧报备要素不再一致
        reg.put(MasterDataRecord(
            key="strategy.name", value="动量策略A2", version="v2",
            effective_from="2026-01-15",
        ))
        consistent, mismatches = builder.consistency_with_master_data(report)
        assert consistent is False
        assert "strategy_name" in mismatches

    def test_missing_master_data_key_is_reported(self):
        reg = MasterDataRegistry()
        builder = FilingReportBuilder(reg)
        with pytest.raises(ValidationError):
            builder.build(strategy_id="st-1", tenant_id="t1", as_of="2026-02-01")

    def test_master_data_versioning_keeps_history(self):
        reg = self._registry()
        reg.put(MasterDataRecord(
            key="strategy.name", value="动量策略A0", version="v0",
            effective_from="2025-01-01", effective_to="2026-01-01",
        ))
        assert reg.value("strategy.name", as_of="2025-06-01") == "动量策略A0"
        assert reg.value("strategy.name", as_of="2026-06-01") == "动量策略A"
        assert len(reg.versions("strategy.name")) == 2

    def test_clause_anchor_must_resolve_and_be_active(self):
        table = ClauseAnchorTable()
        table.add(ClauseAnchor(
            clause_anchor="CSRC-2024-A1", rule_id="max_turnover",
            rule_version="v1", effective_from="2026-01-01", verified_by="R4:bob",
        ))
        assert table.lookup("CSRC-2024-A1").rule_id == "max_turnover"

    def test_unknown_clause_anchor_is_rejected(self):
        table = ClauseAnchorTable()
        with pytest.raises(ValidationError) as exc:
            table.lookup("CSRC-2099-Z9")
        assert exc.value.reason_code == ReasonCode.CLAUSE_NOT_FOUND

    def test_inactive_clause_anchor_is_rejected(self):
        table = ClauseAnchorTable()
        table.add(ClauseAnchor(
            clause_anchor="CSRC-2023-B1", rule_id="old_rule",
            rule_version="v1", effective_from="2023-01-01",
            verified_by="R4:bob", active=False,
        ))
        with pytest.raises(ValidationError):
            table.lookup("CSRC-2023-B1")

    def test_all_references_resolve(self):
        table = ClauseAnchorTable()
        table.add(ClauseAnchor(
            clause_anchor="A", rule_id="r", rule_version="v1",
            effective_from="2026-01-01", verified_by="v",
        ))
        ok, unresolved = table.all_references_resolve(["A", "B"])
        assert ok is False
        assert unresolved == ["B"]
