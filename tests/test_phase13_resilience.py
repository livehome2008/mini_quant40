"""PRD 12.3 可用性与容灾测试。

核心断言：
- **RPO=0 是同步复制**，不是"每小时备份一次" —— 副本不可用则写入必须失败；
- **门禁 fail-closed 是架构选择**，不是"处理异常" ——
  门禁挂了拒绝新动作，但生产域既有策略继续运行；
- **演练必须能失败** —— 三条独立的失败路径。
"""

from __future__ import annotations

import pytest

from quant4.errors import ReasonCode, ValidationError
from quant4.harness.ledger import EventType
from quant4.harness.resilience import (
    RTO_BUDGET_SECONDS,
    AvailabilityTracker,
    ReplicatedLedger,
    RecoveryDrill,
    SLA_TARGETS,
    ServiceDomain,
)


def _append(ledger: ReplicatedLedger, artifact_id: str = "a1") -> None:
    ledger.append(
        event_type=EventType.GATE_DECISION,
        actor="tester",
        tenant_id="t1",
        artifact_id=artifact_id,
        artifact_hash="h1",
    )


class TestRPOZero:
    def test_replica_unavailable_rejects_write(self) -> None:
        """副本不可用 → 写入失败。RPO=0 不允许单副本写入。"""
        ledger = ReplicatedLedger()
        ledger.set_replica_healthy(False)
        with pytest.raises(ValidationError) as exc:
            _append(ledger)
        assert exc.value.reason_code is ReasonCode.LEDGER_REPLICA_UNAVAILABLE

    def test_rejected_write_leaves_no_trace_on_primary(self) -> None:
        """被拒的写入不能留在主副本上 —— 那正是 RPO>0 的来源。"""
        ledger = ReplicatedLedger()
        ledger.set_replica_healthy(False)
        with pytest.raises(ValidationError):
            _append(ledger)
        assert len(ledger.primary) == 0
        assert len(ledger.replica) == 0

    def test_successful_write_reaches_both(self) -> None:
        ledger = ReplicatedLedger()
        _append(ledger)
        assert len(ledger.primary) == 1
        assert len(ledger.replica) == 1

    def test_replica_entry_hash_matches_primary(self) -> None:
        """同步复制的本质：两边逐字节一致。"""
        ledger = ReplicatedLedger()
        _append(ledger)
        assert (
            ledger.primary.entries[0].entry_hash
            == ledger.replica.entries[0].entry_hash
        )

    def test_event_id_is_shared_between_replicas(self) -> None:
        ledger = ReplicatedLedger()
        _append(ledger)
        assert (
            ledger.primary.entries[0].event_id
            == ledger.replica.entries[0].event_id
        )

    def test_consistency_assert_passes(self) -> None:
        ledger = ReplicatedLedger()
        for i in range(5):
            _append(ledger, f"a{i}")
        ledger.assert_consistent()

    def test_consistency_detects_length_mismatch(self) -> None:
        ledger = ReplicatedLedger()
        _append(ledger)
        # 手工破坏副本
        ledger.replica._entries.clear()  # noqa: SLF001
        with pytest.raises(ValidationError):
            ledger.assert_consistent()

    def test_report_shows_rpo_zero(self) -> None:
        ledger = ReplicatedLedger()
        _append(ledger)
        assert ledger.to_dict()["rpo"] == 0

    def test_multiple_appends_stay_in_sync(self) -> None:
        ledger = ReplicatedLedger()
        for i in range(10):
            _append(ledger, f"a{i}")
        assert len(ledger.primary) == len(ledger.replica) == 10
        ledger.assert_consistent()

    def test_chain_valid_after_writes(self) -> None:
        ledger = ReplicatedLedger()
        for i in range(3):
            _append(ledger, f"a{i}")
        assert ledger.primary.verify_chain()
        assert ledger.replica.verify_chain()


class TestAvailabilityTracking:
    def test_sla_targets_match_prd(self) -> None:
        """PRD 12.3 的三个域目标必须精确匹配。"""
        assert SLA_TARGETS[ServiceDomain.RESEARCH] == 0.995
        assert SLA_TARGETS[ServiceDomain.PRODUCTION] == 0.9995
        assert SLA_TARGETS[ServiceDomain.GATE] == 0.999

    def test_no_outage_means_full_availability(self) -> None:
        tracker = AvailabilityTracker()
        tracker.record_health_check(ServiceDomain.RESEARCH, at=1000.0)
        tracker.record_health_check(ServiceDomain.RESEARCH, at=2000.0)
        assert tracker.availability(ServiceDomain.RESEARCH) == 1.0

    def test_outage_reduces_availability(self) -> None:
        tracker = AvailabilityTracker()
        tracker.record_health_check(ServiceDomain.PRODUCTION, at=1000.0)
        tracker.record_health_check(ServiceDomain.PRODUCTION, at=2100.0)
        tracker.record_outage(
            ServiceDomain.PRODUCTION, start=2000.0, end=2100.0, reason="宕机"
        )
        # 1100 秒窗口，100 秒不可用
        assert tracker.availability(ServiceDomain.PRODUCTION) < 1.0
        assert tracker.availability(ServiceDomain.PRODUCTION) > 0.90

    def test_sla_violation_detected(self) -> None:
        tracker = AvailabilityTracker()
        tracker.record_health_check(ServiceDomain.PRODUCTION, at=1000.0)
        tracker.record_health_check(ServiceDomain.PRODUCTION, at=2600.0)
        tracker.record_outage(
            ServiceDomain.PRODUCTION, start=2000.0, end=2600.0
        )
        ok, actual, target = tracker.check_sla(ServiceDomain.PRODUCTION)
        assert ok is False
        assert actual < target

    def test_domains_tracked_independently(self) -> None:
        """**必须分域** —— 混算会掩盖门禁 SLA 违约。"""
        tracker = AvailabilityTracker()
        tracker.record_health_check(ServiceDomain.RESEARCH, at=1000.0)
        tracker.record_health_check(ServiceDomain.RESEARCH, at=2600.0)
        tracker.record_health_check(ServiceDomain.PRODUCTION, at=1000.0)
        tracker.record_health_check(ServiceDomain.PRODUCTION, at=2600.0)
        tracker.record_health_check(ServiceDomain.GATE, at=1000.0)
        tracker.record_health_check(ServiceDomain.GATE, at=2600.0)
        tracker.record_outage(
            ServiceDomain.RESEARCH, start=2000.0, end=2600.0
        )
        # 研究域违约，但生产域与门禁域完全正常
        assert tracker.check_sla(ServiceDomain.RESEARCH)[0] is False
        assert tracker.check_sla(ServiceDomain.PRODUCTION)[0] is True
        assert tracker.check_sla(ServiceDomain.GATE)[0] is True

    def test_gate_down_production_up_is_detected(self) -> None:
        """'门禁挂了但生产还在跑' —— 最需要被发现的组合。"""
        tracker = AvailabilityTracker()
        tracker.record_health_check(ServiceDomain.GATE, at=1000.0)
        tracker.record_health_check(ServiceDomain.GATE, at=2400.0)
        tracker.record_health_check(ServiceDomain.PRODUCTION, at=1000.0)
        tracker.record_health_check(ServiceDomain.PRODUCTION, at=2400.0)
        tracker.record_outage(
            ServiceDomain.GATE, start=2000.0, end=2400.0
        )
        assert tracker.gate_down_production_down() is True

    def test_research_down_is_not_gate_down(self) -> None:
        tracker = AvailabilityTracker()
        tracker.record_health_check(ServiceDomain.RESEARCH, at=1000.0)
        tracker.record_health_check(ServiceDomain.RESEARCH, at=2600.0)
        tracker.record_outage(
            ServiceDomain.RESEARCH, start=2000.0, end=2600.0
        )
        assert tracker.gate_down_production_down() is False

    def test_degradation_state_d3_when_gate_down(self) -> None:
        """PRD 18.3：门禁异常 → D3 fail-closed。"""
        tracker = AvailabilityTracker()
        tracker.record_health_check(ServiceDomain.GATE, at=1000.0)
        tracker.record_health_check(ServiceDomain.GATE, at=2400.0)
        tracker.record_outage(
            ServiceDomain.GATE, start=2000.0, end=2400.0
        )
        assert tracker.degradation_state() == "D3"

    def test_degradation_state_d0_when_all_healthy(self) -> None:
        tracker = AvailabilityTracker()
        assert tracker.degradation_state() == "D0"

    def test_report_shape(self) -> None:
        tracker = AvailabilityTracker()
        data = tracker.to_dict()
        assert set(data) == {
            "windows", "sla", "degradation_level",
            "gate_down_production_up", "total_outages",
        }
        assert set(data["sla"]) == {"research", "production", "gate"}


class TestRecoveryDrill:
    def test_rto_budget_is_15_minutes(self) -> None:
        assert RTO_BUDGET_SECONDS == 900.0

    def test_drill_passes_within_budget(self) -> None:
        drill = RecoveryDrill()
        result = drill.run(simulated_recovery_seconds=100.0)
        assert result.within_rto is True
        assert result.passed is True

    def test_drill_fails_over_budget(self) -> None:
        """演练必须能失败 —— 否则它证明不了任何事。"""
        drill = RecoveryDrill()
        result = drill.run(simulated_recovery_seconds=1000.0)
        assert result.within_rto is False
        assert result.passed is False

    def test_drill_detects_chain_corruption(self) -> None:
        """恢复后链校验不通过 → 演练失败。"""
        ledger = ReplicatedLedger()
        _append(ledger)
        # 篡改主副本
        ledger.primary.entries[0].metadata["tampered"] = True
        drill = RecoveryDrill()
        result = drill.run(ledger=ledger)
        assert result.chain_valid is False
        assert result.passed is False

    def test_drill_detects_inconsistency(self) -> None:
        """恢复后主副本与副本不一致 → 演练失败。"""
        ledger = ReplicatedLedger()
        _append(ledger)
        ledger.replica._entries.clear()  # noqa: SLF001
        drill = RecoveryDrill()
        result = drill.run(ledger=ledger)
        assert result.consistent is False
        assert result.passed is False

    def test_drill_measures_real_time(self) -> None:
        """演练耗时是实测的，不是编的。"""
        drill = RecoveryDrill()
        result = drill.run(simulated_recovery_seconds=1.0)
        assert result.detail["simulated"] is True
        assert "measured_seconds" in result.detail

    def test_assert_all_passed_raises_on_failure(self) -> None:
        drill = RecoveryDrill()
        drill.run(simulated_recovery_seconds=1000.0)
        with pytest.raises(ValidationError) as exc:
            drill.assert_all_passed()
        assert exc.value.reason_code is ReasonCode.RECOVERY_DRILL_FAILED

    def test_assert_all_passed_ok_when_all_green(self) -> None:
        drill = RecoveryDrill()
        drill.run(simulated_recovery_seconds=100.0)
        drill.assert_all_passed()

    def test_results_recorded(self) -> None:
        drill = RecoveryDrill()
        drill.run(simulated_recovery_seconds=100.0)
        drill.run(simulated_recovery_seconds=100.0)
        assert len(drill.results) == 2

    def test_recovery_action_is_invoked(self) -> None:
        """恢复动作必须真的被调用 —— 不能只是走过场。"""
        called = []
        drill = RecoveryDrill()
        drill.run(recovery_action=lambda: called.append(1))
        assert called == [1]
