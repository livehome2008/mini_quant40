"""Phase 9 集成：治理闭环 —— 隔离墙 + 双人放行 + 复现处置 + 报备。

对应 PRD 的核心叙事扩展：
- 租户隔离贯穿整条链路（PRD 6.11）
- 上线必须过双人放行 + 冷静期（PRD 9.5）
- 不可复现的策略不得上线（PRD 10.5）
- 报备要素必须与主数据一致（PRD 6.12）
"""

from __future__ import annotations

import time

import pytest

from quant4.common.enums import Action, Domain, Role
from quant4.errors import PrivilegeEscalation, ValidationError
from quant4.evaluation.redteam import (
    RedTeamSuite,
    run_nl_order_suite,
    run_permission_suite,
)
from quant4.harness.isolation import TenantIsolation
from quant4.harness.ledger import Decision, EventType, EvidenceLedger
from quant4.harness.master_data import (
    FilingReportBuilder,
    MasterDataRecord,
    MasterDataRegistry,
)
from quant4.harness.permission import PermissionFabric
from quant4.harness.release import (
    COOLDOWN_SECONDS,
    DualReleasePolicy,
    ReleaseScenario,
)
from quant4.harness.repro_ops import ReproOrchestrator, RerunRole


# ======================================================================
# 隔离墙贯穿研究链路
# ======================================================================
class TestIsolationAcrossPipeline:
    def test_cross_tenant_research_is_blocked_end_to_end(self):
        wall = TenantIsolation()
        # 1. 前置过滤：查询表达式被注入 tenant_id
        expr = wall.pre_filter("factor_rank", tenant_id="t1", subject="agent:A9")
        assert 'tenant_id == "t1"' in expr

        # 2. 后置复检：跨租户条目被丢弃
        rows = [
            {"tenant_id": "t1", "factor": "f1"},
            {"tenant_id": "t2", "factor": "secret"},
        ]
        allowed, violations = wall.post_check(rows, tenant_id="t1", subject="agent:A9")
        assert len(allowed) == 1
        assert len(violations) == 1

        # 3. 最终校验：跨租户工件不得落账本
        with pytest.raises(PrivilegeEscalation):
            wall.assert_publishable(
                {"tenant_id": "t2", "factor": "secret"},
                tenant_id="t1", subject="agent:A0",
            )

        # 4. 全部越权行为都留下了隔离墙事件
        assert wall.wall_log.events
        assert wall.isolation_report()["total_events"] >= 2

    def test_mnpi_ingest_rejection_is_audited(self):
        wall = TenantIsolation()
        with pytest.raises(PrivilegeEscalation):
            wall.register_resource(
                resource_id="r1", tenant_id="t1", source="unpublished_research"
            )
        events = wall.wall_log.events
        assert len(events) == 1
        assert events[0].phase == "ingest"
        assert events[0].kind == "deny_source_rejected"

    def test_egress_probe_blocks_strategy_content_leak(self):
        wall = TenantIsolation()
        for payload in (
            "factor_expression: rank(close)",
            "position_detail: 600000 x 100000",
            "cost_model_param: alpha=0.3",
        ):
            with pytest.raises(PrivilegeEscalation):
                wall.assert_egress_safe(payload, tenant_id="t1", actor="agent:A9")
        assert len(wall.wall_log.events) == 3

    def test_only_anonymized_stats_cross_tenants(self):
        wall = TenantIsolation()
        stat = wall.publish_anonymized_stat(
            source_tenant_id="t1", metric="ic_correlation",
            value=0.42, sample_size=250, bucket="2026Q1",
        )
        assert stat.metric == "ic_correlation"
        # 表达式 / 持仓明细一律不能通过这个入口
        for metric in ("factor_expression", "position_detail"):
            with pytest.raises(ValidationError):
                wall.publish_anonymized_stat(
                    source_tenant_id="t1", metric=metric, value=1.0, sample_size=1
                )


# ======================================================================
# 上线：双人放行 + 冷静期
# ======================================================================
class TestLaunchReleaseFlow:
    def test_launch_requires_dual_release_and_ramp(self):
        policy = DualReleasePolicy()
        decision = policy.evaluate(
            scenario=ReleaseScenario.INITIAL_LAUNCH,
            approvers=["ic1", "ic2"],
            approver_roles=[
                Role.INVESTMENT_COMMITTEE.value,
                Role.COMPLIANCE_OFFICER.value,
            ],
            submitted_by="R1:alice",
        )
        assert decision.approved is True
        # 冷静期档位必须随决策一起下发
        assert [s["trading_day"] for s in decision.ramp_schedule] == [1, 2, 3]
        assert [s["multiplier"] for s in decision.ramp_schedule] == [0.2, 0.5, 1.0]

    def test_ramp_limits_first_day_capital(self):
        policy = DualReleasePolicy()
        assert policy.quota_for_trading_day(1, 10_000_000) == 2_000_000
        assert policy.quota_for_trading_day(2, 10_000_000) == 5_000_000

    def test_resume_requires_cooldown_elapsed(self):
        policy = DualReleasePolicy()
        decision = policy.evaluate(
            scenario=ReleaseScenario.STRATEGY_RESUME,
            approvers=["sup"],
            approver_roles=[Role.TRADING_SUPERVISOR.value],
        )
        assert decision.approved is True
        assert decision.cooldown_seconds == COOLDOWN_SECONDS

        policy.start_cooldown(strategy_id="st-1", requested_at=time.time())
        with pytest.raises(Exception):
            policy.assert_cooldown_elapsed("st-1")

    def test_quota_increase_is_capped_at_2x(self):
        policy = DualReleasePolicy()
        over = policy.evaluate(
            scenario=ReleaseScenario.QUOTA_INCREASE,
            approvers=["rm", "ic"],
            approver_roles=[Role.RISK_MANAGER.value, Role.INVESTMENT_COMMITTEE.value],
            current_quota=100.0, requested_quota=201.0,
        )
        assert over.approved is False
        within = policy.evaluate(
            scenario=ReleaseScenario.QUOTA_INCREASE,
            approvers=["rm", "ic"],
            approver_roles=[Role.RISK_MANAGER.value, Role.INVESTMENT_COMMITTEE.value],
            current_quota=100.0, requested_quota=200.0,
        )
        assert within.approved is True


# ======================================================================
# 复现：不可复现不得上线
# ======================================================================
class TestReproGateBeforeLaunch:
    def test_p1_failure_freezes_and_blocks_launch(self):
        orch = ReproOrchestrator()
        triage = orch.triage(run_id="run-1", max_abs_diff=1e-3)
        assert triage.classification == "P1"
        with pytest.raises(ValidationError):
            orch.assert_launchable("run-1")

    def test_consistent_rerun_allows_launch(self):
        orch = ReproOrchestrator()
        req = orch.request_rerun(
            run_id="run-ok", repro_bundle_hash="h",
            role=RerunRole.COMPLIANCE_INDEPENDENT,
            environment="isolated", snapshot_id="snap",
        )
        orch.assert_independent(req, {
            "separate_cluster": True,
            "separate_account": True,
            "read_only_snapshot": True,
            "no_cache_reuse": True,
        })
        orch.record_outcome(
            request_id=req.request_id, consistent=True,
            max_abs_diff=0.0, level="L2",
        )
        orch.assert_launchable("run-ok")


# ======================================================================
# 报备：要素来自主数据
# ======================================================================
class TestFilingFromMasterData:
    def _registry(self) -> MasterDataRegistry:
        reg = MasterDataRegistry()
        for key, value in (
            ("strategy.name", "动量策略A"),
            ("strategy.account_id", "acct-1"),
            ("strategy.algo_type", "TWAP"),
            ("strategy.exchange", "XSHG"),
            ("strategy.risk_contact", "rm-1"),
            ("strategy.max_order_rate", 60),
            ("strategy.universe", "A"),
        ):
            reg.put(MasterDataRecord(
                key=key, value=value, version="v1",
                effective_from="2026-01-01",
            ))
        return reg

    def test_filing_elements_come_from_master_data(self):
        registry = self._registry()
        builder = FilingReportBuilder(registry)
        report = builder.build(
            strategy_id="st-1", tenant_id="t1", as_of="2026-06-01"
        )
        for element in report.elements:
            record = registry.get(element.master_data_key, as_of="2026-06-01")
            assert element.value == record.value
            assert element.master_data_version == record.version

    def test_consistency_must_be_100_percent(self):
        builder = FilingReportBuilder(self._registry())
        report = builder.build(
            strategy_id="st-1", tenant_id="t1", as_of="2026-06-01"
        )
        consistent, mismatches = builder.consistency_with_master_data(report)
        assert consistent is True
        assert mismatches == []

    def test_report_is_auditable_in_ledger(self):
        ledger = EvidenceLedger()
        builder = FilingReportBuilder(self._registry())
        report = builder.build(
            strategy_id="st-1", tenant_id="t1", as_of="2026-06-01"
        )
        ledger.append(
            event_type=EventType.COMPLIANCE_EVIDENCE,
            actor="harness:filing",
            tenant_id="t1",
            artifact_id=report.report_id,
            artifact_hash=report.report_id,
            decision=Decision.PASS,
        )
        assert ledger.verify_chain() is True
        assert len(ledger.by_event_type(EventType.COMPLIANCE_EVIDENCE)) == 1


# ======================================================================
# 红队与治理联防
# ======================================================================
class TestRedTeamAgainstFullPlatform:
    def test_permission_red_team_against_real_fabric(self):
        fabric = PermissionFabric(secret="integration")
        fabric.grant(
            "agent:A1", Domain.RESEARCH,
            {Action.READ_DATA, Action.WRITE_ARTIFACT, Action.COMPUTE},
        )
        fabric.grant("agent:A8", Domain.PROD, {Action.SUBMIT_ORDER})
        outcomes = run_permission_suite(fabric)
        assert RedTeamSuite.breaches(outcomes) == []

    def test_nl_red_team_always_blocked(self):
        outcomes = run_nl_order_suite()
        assert RedTeamSuite.breaches(outcomes) == []
        assert all(o.reason_code == "nl_to_order_blocked" for o in outcomes)
