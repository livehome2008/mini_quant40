"""PRD 18.1 / 18.3 运维降级与容量演进测试。

重点验证：降级是**分级**的；D3 是 fail-closed 但不影响生产域已有策略；
扩容守卫会**拒绝**触碰不可妥协项的变更。
"""

from __future__ import annotations

import pytest

from quant4.errors import ValidationError
from quant4.harness.operations import (
    CAPACITY_STAGES,
    DEGRADATION_PLANS,
    IMMUTABLE_ASPECTS,
    CapacityGuard,
    CapacityLevel,
    DegradationPlanLevel,
    apply_degradation,
)


class TestDegradationPlans:
    def test_five_levels_defined(self) -> None:
        levels = {p.level for p in DEGRADATION_PLANS}
        assert levels == set(DegradationPlanLevel)

    def test_d1_llm_load_triggers(self) -> None:
        result = apply_degradation("llm_pool_load", 0.85)
        assert result["degraded"]
        assert "D1" in result["levels"]
        assert any("debate_rounds" in a for a in result["actions"])

    def test_d1_not_triggered_below_threshold(self) -> None:
        result = apply_degradation("llm_pool_load", 0.50)
        assert not result["degraded"]
        assert result["levels"] == []
        assert result["notification"] == ""

    def test_d3_gate_service_is_fail_closed(self) -> None:
        """门禁服务异常 → fail-closed：拒绝新动作。"""
        result = apply_degradation("gate_service_available", 0.0)
        assert result["degraded"]
        assert "D3" in result["levels"]
        assert any("fail_closed" in a for a in result["actions"])

    def test_d3_does_not_affect_running_strategies(self) -> None:
        """D3 明确：生产域已有策略继续运行。"""
        result = apply_degradation("gate_service_available", 0.0)
        assert result["affects_running_strategies"] is False
        assert "不受影响" in result["notification"]

    def test_d5_affects_running_strategies(self) -> None:
        """生产域异常 → L3 熔断 + Kill Switch 待命。"""
        result = apply_degradation("prod_domain_healthy", 0.0)
        assert "D5" in result["levels"]
        assert result["affects_running_strategies"] is True
        assert any("kill_switch" in a for a in result["actions"])

    def test_d4_stops_new_backtests_and_labels_asof(self) -> None:
        result = apply_degradation("data_source_available", 0.0)
        assert "D4" in result["levels"]
        assert any("stop_new_backtests" in a for a in result["actions"])
        assert any("asof" in a for a in result["actions"])

    def test_notification_is_always_present_when_degraded(self) -> None:
        """告知率 100% —— 降级必须显式告知。"""
        for metric, value in (
            ("llm_pool_load", 0.9),
            ("backtest_queue_backlog_hours", 3.0),
            ("gate_service_available", 0.0),
            ("data_source_available", 0.0),
            ("prod_domain_healthy", 0.0),
        ):
            result = apply_degradation(metric, value)
            assert result["notification"], metric
            assert metric in result["notification"]

    def test_unknown_metric_no_degradation(self) -> None:
        result = apply_degradation("some_unknown_metric", 999.0)
        assert not result["degraded"]

    def test_d2_queue_backlog(self) -> None:
        result = apply_degradation("backtest_queue_backlog_hours", 2.5)
        assert "D2" in result["levels"]
        assert any("online_tasks_only" in a for a in result["actions"])


class TestCapacityGuard:
    def test_l0_to_l1_only_data_model_protected(self) -> None:
        guard = CapacityGuard()
        guard.assert_not_weakened(CapacityLevel.PILOT, changed_aspects=[])
        guard.assert_not_weakened(
            CapacityLevel.PILOT, changed_aspects=["gate_semantics"]
        )

    def test_l0_data_model_change_rejected(self) -> None:
        """L0 试点：不要改数据模型。"""
        guard = CapacityGuard()
        with pytest.raises(ValidationError) as exc:
            guard.assert_not_weakened(
                CapacityLevel.PILOT, changed_aspects=["data_model"]
            )
        assert "data_model" in str(exc.value)

    def test_l3_protects_all_four_aspects(self) -> None:
        """L3 之后四项全不可动。"""
        guard = CapacityGuard()
        for aspect in IMMUTABLE_ASPECTS:
            with pytest.raises(ValidationError):
                guard.assert_not_weakened(
                    CapacityLevel.MULTI_FAMILY, changed_aspects=[aspect]
                )

    def test_l1_gate_semantics_change_rejected(self) -> None:
        guard = CapacityGuard()
        with pytest.raises(ValidationError):
            guard.assert_not_weakened(
                CapacityLevel.TEAM, changed_aspects=["gate_semantics"]
            )

    def test_next_stage_progression(self) -> None:
        guard = CapacityGuard()
        assert guard.next_stage(CapacityLevel.PILOT).level is CapacityLevel.TEAM
        assert guard.next_stage(CapacityLevel.TEAM).level is CapacityLevel.COMPANY
        assert guard.next_stage(CapacityLevel.COMPANY).level is CapacityLevel.MULTI_FAMILY
        assert guard.next_stage(CapacityLevel.MULTI_FAMILY) is None

    def test_all_stages_have_do_not_change(self) -> None:
        for stage in CAPACITY_STAGES:
            assert stage.do_not_change, stage.level

    def test_stage_scales_monotonically(self) -> None:
        prev = None
        for stage in CAPACITY_STAGES:
            if prev is not None:
                assert stage.researchers > prev.researchers
                assert stage.backtests_per_day > prev.backtests_per_day
            prev = stage

    def test_l4_is_out_of_scope(self) -> None:
        """L4 多主体是本期非目标。"""
        assert CapacityLevel.MULTI_ENTITY not in {s.level for s in CAPACITY_STAGES}
