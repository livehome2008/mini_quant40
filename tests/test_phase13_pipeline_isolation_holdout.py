"""G1 隔离墙取证与盲测取证测试（PRD 6.3 / 6.11 / 8.2 / 8.6）。

核心命题：
- **隔离墙问题不是"驳回理由"，是"阻断条件"** —— 数据不可信时后面全不可信；
- **盲测是最后一道防线** —— 开过盒、比值够、额度没超，三者都要取证。
"""

from __future__ import annotations

import pytest

from quant4.common.enums import GateCode, Verdict
from quant4.harness.gates import GateContext, GateEngine
from quant4.harness.pipeline import (
    DataEvidence,
    DeploymentIsolationEvidence,
    GatePipeline,
    HoldoutEvidence,
    PermissionDiffEvidence,
)
from quant4.overfit.holdout import HoldoutRegistry


@pytest.fixture()
def pipeline() -> GatePipeline:
    return GatePipeline(GateEngine())


@pytest.fixture()
def ctx() -> GateContext:
    return GateContext(subject_id="s1", tenant_id="t1")


def _data_kwargs() -> dict:
    return {
        "fields": ["close", "volume"],
        "dictionary_fields": ["close", "volume", "open"],
        "pit_timestamps_complete": True,
        "coverage": 1.0,
        "authorization_match": True,
        "checksum_ok": True,
    }


class TestDataGateIsolation:
    def test_clean_data_passes(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        decision = pipeline.gate_data(
            ctx, evidence=DataEvidence(), **_data_kwargs()
        )
        assert decision.verdict is Verdict.PASS

    def test_open_wall_events_block_not_reject(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """隔离墙未闭环 → BLOCKED（数据不可信时后面全不可信）。"""
        decision = pipeline.gate_data(
            ctx,
            evidence=DataEvidence(open_wall_events=2),
            **_data_kwargs(),
        )
        assert decision.verdict is Verdict.BLOCKED
        assert any("隔离墙" in g for g in decision.gaps)

    def test_cross_tenant_rows_block(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """跨租户越权 → 阻断（PRD 6.11：跨租户越权 0）。"""
        decision = pipeline.gate_data(
            ctx,
            evidence=DataEvidence(cross_tenant_rows_dropped=1),
            **_data_kwargs(),
        )
        assert decision.verdict is Verdict.BLOCKED
        assert any("跨租户" in g for g in decision.gaps)

    def test_l3_not_local_only_blocks(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """L3 必须本地处理（PRD 14.4：L3 零出网）。"""
        decision = pipeline.gate_data(
            ctx,
            evidence=DataEvidence(
                classification_level="L3", local_only=False
            ),
            **_data_kwargs(),
        )
        assert decision.verdict is Verdict.BLOCKED
        assert any("L3" in g for g in decision.gaps)

    def test_l3_local_only_passes(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        decision = pipeline.gate_data(
            ctx,
            evidence=DataEvidence(
                classification_level="L3", local_only=True
            ),
            **_data_kwargs(),
        )
        assert decision.verdict is Verdict.PASS

    def test_unknown_field_rejects(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """字段不在字典 → REJECT（是数据问题，不是证据问题）。"""
        kwargs = _data_kwargs()
        kwargs["fields"] = ["close", "nonexistent"]
        decision = pipeline.gate_data(
            ctx, evidence=DataEvidence(), **kwargs
        )
        assert decision.verdict is Verdict.REJECT
        assert any("数据字典" in g for g in decision.gaps)

    def test_missing_pit_rejects(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        kwargs = _data_kwargs()
        kwargs["pit_timestamps_complete"] = False
        decision = pipeline.gate_data(
            ctx, evidence=DataEvidence(), **kwargs
        )
        assert decision.verdict is Verdict.REJECT
        assert any("PIT" in g for g in decision.gaps)

    def test_low_coverage_rejects(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        kwargs = _data_kwargs()
        kwargs["coverage"] = 0.5
        decision = pipeline.gate_data(
            ctx, evidence=DataEvidence(), **kwargs
        )
        assert decision.verdict is Verdict.REJECT

    def test_blocked_takes_precedence_over_reject(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """同时有阻断条件与驳回条件 → BLOCKED 优先（证据问题更根本）。"""
        kwargs = _data_kwargs()
        kwargs["coverage"] = 0.5
        decision = pipeline.gate_data(
            ctx,
            evidence=DataEvidence(open_wall_events=1),
            **kwargs,
        )
        assert decision.verdict is Verdict.BLOCKED

    def test_evidence_collected_from_isolation_state(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """取证材料来自**隔离墙实际状态**，不是调用方自述。"""
        from quant4.errors import PrivilegeEscalation

        # 触发一次越权 → 隔离墙应有记录
        with pytest.raises(PrivilegeEscalation):
            pipeline.isolation.register_resource(
                resource_id="r1", tenant_id="t2",
                source="investment_bank_working_paper",
            )
        evidence = pipeline.collect_data_evidence(tenant_id="t1")
        assert evidence.mnpi_rejected >= 1
        assert evidence.open_wall_events >= 1

    def test_decision_gate_code(self, pipeline: GatePipeline, ctx: GateContext) -> None:
        decision = pipeline.gate_data(
            ctx, evidence=DataEvidence(), **_data_kwargs()
        )
        assert decision.gate_code is GateCode.G1_DATA


class TestHoldoutEvidence:
    def _full_pipeline(self) -> GatePipeline:
        p = GatePipeline(GateEngine())
        for stage in p.determinism_registry.KNOWN_STAGES:
            p.determinism_registry.declare_deterministic(stage)
        p.register_deterministic_baseline(run_id="s1")
        return p

    def _launch_kwargs(self) -> dict:
        from quant4.common.enums import Role
        from quant4.harness.pipeline import (
            LaunchEvidence,
            ReproEvidence,
            SupplyChainEvidence,
        )
        from quant4.harness.repro import ReproLevel

        return {
            "evidence": LaunchEvidence(
                approvers=("ic1", "ic2", "co1"),
                approver_roles=(
                    Role.INVESTMENT_COMMITTEE.value,
                    Role.INVESTMENT_COMMITTEE.value,
                    Role.COMPLIANCE_OFFICER.value,
                ),
                submitted_by="researcher1",
                determinism_baseline_ready=True,
                holdout_passed=True,
            ),
            "quota_matches_capacity": True,
            "portfolio_correlation": 0.1,
            "marginal_information_ratio": 0.2,
            "stress_test_passed": True,
            "rollback_plan": "rb",
            "repro": ReproEvidence(
                levels_verified=frozenset(
                    {ReproLevel.L1_RESULT, ReproLevel.L2_DAILY}
                ),
                max_abs_diff_by_level={ReproLevel.L2_DAILY.value: 1e-12},
            ),
            "supply_chain": SupplyChainEvidence(
                lock_valid=True,
                sbom_valid=True,
                signature_valid=True,
                lock_hash="lh",
                sbom_hash="sh",
            ),
            "deployment": DeploymentIsolationEvidence(
                topology_id="topo-1",
                topology_hash="th",
                signed=True,
                topology_ok=True,
            ),
            "permission_diff": PermissionDiffEvidence(has_changes=False),
        }

    def test_not_opened_blocks(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """盲测没开盒 → 阻断（PRD 8.2 L2 策略级）。"""
        p = self._full_pipeline()
        decision = p.launch(
            ctx,
            holdout=HoldoutEvidence(opened=False, passed=False),
            **self._launch_kwargs(),
        )
        assert decision.verdict is Verdict.BLOCKED
        assert any("开盒" in g for g in decision.gaps)

    def test_failed_holdout_blocks(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        p = self._full_pipeline()
        decision = p.launch(
            ctx,
            holdout=HoldoutEvidence(
                opened=True, passed=False, oos_is_ratio=0.3
            ),
            **self._launch_kwargs(),
        )
        assert decision.verdict is Verdict.BLOCKED
        assert any("OOS/IS" in g for g in decision.gaps)

    def test_passed_holdout_allows_pass(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        p = self._full_pipeline()
        decision = p.launch(
            ctx,
            holdout=HoldoutEvidence(
                opened=True, passed=True, oos_is_ratio=0.8,
                boxes_used=1, annual_limit=3,
            ),
            **self._launch_kwargs(),
        )
        assert decision.verdict is Verdict.PASS, decision.gaps

    def test_exceeded_annual_limit_blocks(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """开盒次数超年度上限（PRD 8.6 / OP-3：每人每年 3 次）。"""
        p = self._full_pipeline()
        decision = p.launch(
            ctx,
            holdout=HoldoutEvidence(
                opened=True, passed=True, oos_is_ratio=0.8,
                boxes_used=4, annual_limit=3,
            ),
            **self._launch_kwargs(),
        )
        assert decision.verdict is Verdict.BLOCKED
        assert any("开盒次数" in g for g in decision.gaps)

    def test_holdout_evidence_collected_from_registry(self) -> None:
        """取证材料来自**盲测登记表实际状态**。"""
        registry = HoldoutRegistry()
        registry.register_holdout_period(start="2025-01-01", end="2026-06-30")
        registry.issue_ticket(
            researcher="r1", hypothesis_id="h1", year=2026
        )
        p = GatePipeline(GateEngine())
        evidence = p.collect_holdout_evidence(
            researcher="r1", year=2026
        )
        assert evidence.opened is False
        assert evidence.boxes_used == 0
        assert evidence.annual_limit == 3

    def test_real_holdout_pass_collected(self) -> None:
        """真的开一次盒，取证材料应反映真实裁决。"""
        registry = HoldoutRegistry()
        registry.register_holdout_period(start="2025-01-01", end="2026-06-30")
        ticket = registry.issue_ticket(
            researcher="r1", hypothesis_id="h1", year=2026
        )
        verdict = registry.open_box(
            ticket_id=ticket.ticket_id, oos_sharpe=0.8, is_sharpe=1.0
        )
        p = GatePipeline(GateEngine())
        p._holdout_registry = registry  # noqa: SLF001
        evidence = p.collect_holdout_evidence(
            researcher="r1", year=2026, verdict_id=verdict.verdict_id
        )
        assert evidence.opened is True
        assert evidence.passed is True
        assert evidence.oos_is_ratio == pytest.approx(0.8)
        assert evidence.boxes_used == 1

    def test_legacy_boolean_alone_still_blocks(
        self, pipeline: GatePipeline, ctx: GateContext
    ) -> None:
        """兼容字段不能单独证明'通过' —— 没有取证材料仍阻断。"""
        p = self._full_pipeline()
        kwargs = self._launch_kwargs()
        kwargs["evidence"].holdout_passed = True
        decision = p.launch(ctx, **kwargs)
        assert decision.verdict is Verdict.BLOCKED
        assert any("盲测" in g for g in decision.gaps)
