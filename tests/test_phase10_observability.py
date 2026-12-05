"""PRD 12.5 可观测性聚合测试。

重点验证：**越界不静默**、**失败原因码可聚合**、**span 不得含策略内容**。
"""

from __future__ import annotations

import pytest

from quant4.common.enums import GateCode
from quant4.errors import ReasonCode
from quant4.harness.observability import (
    SPAN_FORBIDDEN_KEYS,
    ObservabilityCollector,
)


@pytest.fixture()
def collector() -> ObservabilityCollector:
    return ObservabilityCollector()


class TestAgentLayer:
    def test_call_aggregation(self, collector: ObservabilityCollector) -> None:
        collector.record_agent_call(
            agent_id="agent:A2", ok=True, tokens=100, cost=0.5, latency_ms=200
        )
        collector.record_agent_call(
            agent_id="agent:A2", ok=False, tokens=50, cost=0.1, latency_ms=100,
            reason_code=ReasonCode.GATE_REJECTED,
        )
        stats = collector.report("2026-12").agents["agent:A2"]
        assert stats.calls == 2
        assert stats.successes == 1
        assert stats.failures == 1
        assert stats.success_rate == pytest.approx(0.5)
        assert stats.total_tokens == 150

    def test_failure_reason_codes_are_aggregated(
        self, collector: ObservabilityCollector
    ) -> None:
        """失败原因码必须可聚合 —— 否则这层指标退化成日志计数。"""
        for _ in range(3):
            collector.record_agent_call(
                agent_id="agent:A3", ok=False,
                reason_code=ReasonCode.BUDGET_EXCEEDED,
            )
        collector.record_agent_call(
            agent_id="agent:A3", ok=False,
            reason_code=ReasonCode.INTERNAL_ERROR,
        )
        stats = collector.report("2026-12").agents["agent:A3"]
        assert stats.failure_reason_codes["budget_exceeded"] == 3
        assert stats.failure_reason_codes["internal_error"] == 1

    def test_agents_isolated(self, collector: ObservabilityCollector) -> None:
        collector.record_agent_call(agent_id="agent:A1", ok=True)
        collector.record_agent_call(agent_id="agent:A2", ok=True)
        report = collector.report("2026-12")
        assert report.agents["agent:A1"].calls == 1
        assert report.agents["agent:A2"].calls == 1

    def test_empty_collector_has_zero_rates(
        self, collector: ObservabilityCollector
    ) -> None:
        report = collector.report("2026-12")
        assert report.gates.reject_rate == 0.0
        assert report.repro.consistency_rate == 1.0
        assert report.permissions.is_clean


class TestGateLayer:
    def test_pass_and_reject_counting(self, collector: ObservabilityCollector) -> None:
        collector.record_gate_decision(gate=GateCode.G0_HYPOTHESIS, passed=True)
        collector.record_gate_decision(
            gate=GateCode.G0_HYPOTHESIS, passed=False,
            reject_reason="missing_fields",
        )
        gates = collector.report("2026-12").gates
        assert gates.submitted == 2
        assert gates.passed == 1
        assert gates.rejected == 1
        assert gates.reject_rate == pytest.approx(0.5)
        assert gates.pass_rate(GateCode.G0_HYPOTHESIS) == pytest.approx(0.5)

    def test_reject_reason_distribution(self, collector: ObservabilityCollector) -> None:
        for _ in range(2):
            collector.record_gate_decision(
                gate=GateCode.G3_OVERFIT, passed=False,
                reject_reason="overfitting",
            )
        gates = collector.report("2026-12").gates
        assert gates.reject_reasons["overfitting"] == 2

    def test_reject_rate_outside_band_raises_alert(
        self, collector: ObservabilityCollector
    ) -> None:
        """驳回率 < 60% → 门禁太松，必须显式告警。"""
        for _ in range(9):
            collector.record_gate_decision(gate=GateCode.G0_HYPOTHESIS, passed=True)
        collector.record_gate_decision(
            gate=GateCode.G0_HYPOTHESIS, passed=False, reject_reason="x"
        )
        report = collector.report("2026-12")
        assert any("驳回率" in a for a in report.alerts)

    def test_reject_rate_inside_band_no_alert(
        self, collector: ObservabilityCollector
    ) -> None:
        for _ in range(7):
            collector.record_gate_decision(gate=GateCode.G0_HYPOTHESIS, passed=False)
        for _ in range(3):
            collector.record_gate_decision(gate=GateCode.G0_HYPOTHESIS, passed=True)
        report = collector.report("2026-12")
        assert not any("驳回率" in a for a in report.alerts)

    def test_false_kill_rate_over_threshold_alerts(
        self, collector: ObservabilityCollector
    ) -> None:
        collector.set_false_kill_rate(0.15)
        report = collector.report("2026-12")
        assert any("误杀率" in a for a in report.alerts)

    def test_false_kill_rate_within_threshold_no_alert(
        self, collector: ObservabilityCollector
    ) -> None:
        collector.set_false_kill_rate(0.05)
        report = collector.report("2026-12")
        assert not any("误杀率" in a for a in report.alerts)


class TestReproLayer:
    def test_consistency_rate(self, collector: ObservabilityCollector) -> None:
        for _ in range(9):
            collector.record_repro_sample(consistent=True)
        collector.record_repro_sample(consistent=False, unreproducible=True)
        repro = collector.report("2026-12").repro
        assert repro.sampled == 10
        assert repro.consistency_rate == pytest.approx(0.9)
        assert repro.unreproducible == 1

    def test_inconsistency_alerts(self, collector: ObservabilityCollector) -> None:
        collector.record_repro_sample(consistent=False)
        report = collector.report("2026-12")
        assert any("一致率" in a for a in report.alerts)

    def test_unreproducible_alerts(self, collector: ObservabilityCollector) -> None:
        collector.record_repro_sample(consistent=False, unreproducible=True)
        report = collector.report("2026-12")
        assert any("不得上线" in a for a in report.alerts)

    def test_full_consistency_no_alert(self, collector: ObservabilityCollector) -> None:
        for _ in range(10):
            collector.record_repro_sample(consistent=True)
        report = collector.report("2026-12")
        assert not any("一致率" in a for a in report.alerts)


class TestPermissionLayer:
    def test_blocked_attempts_are_clean(self, collector: ObservabilityCollector) -> None:
        for _ in range(5):
            collector.record_permission_attempt(
                blocked=True, reason_code=ReasonCode.PRIVILEGE_ESCALATION
            )
        permissions = collector.report("2026-12").permissions
        assert permissions.attempts == 5
        assert permissions.breaches == 0
        assert permissions.is_clean

    def test_breach_is_p1_alert(self, collector: ObservabilityCollector) -> None:
        """越权尝试未被拦截 → P1，必须显式告警。"""
        collector.record_permission_attempt(blocked=False)
        report = collector.report("2026-12")
        assert report.permissions.breaches == 1
        assert any("P1" in a for a in report.alerts)

    def test_reason_codes_grouped(self, collector: ObservabilityCollector) -> None:
        collector.record_permission_attempt(
            blocked=True, reason_code=ReasonCode.CROSS_TENANT_ACCESS
        )
        collector.record_permission_attempt(
            blocked=True, reason_code=ReasonCode.CROSS_TENANT_ACCESS
        )
        permissions = collector.report("2026-12").permissions
        assert permissions.by_reason_code["cross_tenant_access"] == 2


class TestSpanSafety:
    def test_safe_detail_passes(self) -> None:
        detail = {"tool": "snapshot.read", "rows": 100}
        assert ObservabilityCollector.assert_span_detail_safe(detail) is detail

    @pytest.mark.parametrize("key", sorted(SPAN_FORBIDDEN_KEYS))
    def test_strategy_content_in_span_rejected(self, key: str) -> None:
        """trace 里含策略与持仓片段 = 主动出网（TA-12 选自托管的核心理由）。"""
        with pytest.raises(ValueError) as exc:
            ObservabilityCollector.assert_span_detail_safe({key: "secret"})
        assert "零出网" in str(exc.value)

    def test_multiple_offending_keys_reported(self) -> None:
        with pytest.raises(ValueError) as exc:
            ObservabilityCollector.assert_span_detail_safe(
                {"expression": "rank(close)", "position": "600000"}
            )
        assert "expression" in str(exc.value)
        assert "position" in str(exc.value)


class TestReportShape:
    def test_report_is_serializable(self, collector: ObservabilityCollector) -> None:
        collector.record_agent_call(agent_id="agent:A1", ok=True)
        collector.record_gate_decision(gate=GateCode.G0_HYPOTHESIS, passed=True)
        collector.record_repro_sample(consistent=True)
        collector.record_permission_attempt(blocked=True)
        data = collector.report("2026-12").to_dict()
        assert set(data) == {
            "period", "agents", "gates", "repro", "permissions", "alerts"
        }
        assert data["period"] == "2026-12"


class TestThresholdSingleSource:
    """阈值必须来自 metrics 的护栏表 —— 不在本模块另写一份。

    两处各写一份必然漂移，而漂移的后果是
    "指标显示绿灯但护栏其实已越界"。
    """

    def test_guardrail_thresholds_come_from_metrics(self) -> None:
        from quant4.harness.metrics import GUARDRAILS

        bands = {b.metric: b for b in GUARDRAILS}
        collector = ObservabilityCollector()
        # 驳回率 50% → 低于护栏下限 60%
        for _ in range(5):
            collector.record_gate_decision(gate=GateCode.G0_HYPOTHESIS, passed=True)
        collector.record_gate_decision(
            gate=GateCode.G0_HYPOTHESIS, passed=False
        )
        report = collector.report("2026-12")
        assert bands["gate_reject_rate"].lower == 0.60
        assert any("门禁驳回率" in a for a in report.alerts)

    def test_permission_threshold_comes_from_metrics(self) -> None:
        from quant4.harness.metrics import GUARDRAILS

        bands = {b.metric: b for b in GUARDRAILS}
        assert bands["privilege_violation_count"].upper == 0.0

    def test_repro_threshold_comes_from_metrics(self) -> None:
        from quant4.harness.metrics import GUARDRAILS

        bands = {b.metric: b for b in GUARDRAILS}
        assert bands["repro_consistency_rate"].lower == 1.0
        assert bands["repro_consistency_rate"].upper == 1.0
