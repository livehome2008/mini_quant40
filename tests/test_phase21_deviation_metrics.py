"""A5 偏离类监控指标测试（PRD 5.5 ①）。

核心命题：
- **① 偏离是独立的一类指标**，不能被"衰减"吸收；
- **目标为 0 却有持仓 = P0** —— 不能因除零保护被降级；
- **行业偏离相对基准**，不自己编基准；
- **只报 P0/P1** —— P3 不打扰人（PRD 5.5 误报 ≤15%）。
"""

from __future__ import annotations

import pytest

from quant4.agents.deviation_metrics import (
    DEVIATION_METRICS,
    DeviationCalculator,
    DeviationType,
)
from quant4.agents.monitoring_agent import MonitoringAgent
from quant4.errors import ValidationError


class TestRelativeDeviation:
    def test_normal_relative(self) -> None:
        dev, breach = DeviationCalculator.relative_deviation(0.10, 0.12)
        assert abs(dev - 0.2) < 1e-9
        assert breach is False

    def test_zero_target_is_breach(self) -> None:
        """**目标为 0 却有持仓 = 突破禁投池**。"""
        dev, breach = DeviationCalculator.relative_deviation(0.0, 0.01)
        assert breach is True
        assert dev == 0.01

    def test_zero_target_no_position_is_clean(self) -> None:
        dev, breach = DeviationCalculator.relative_deviation(0.0, 0.0)
        assert breach is False
        assert dev == 0.0

    def test_zero_target_breach_not_downgraded(self) -> None:
        """**突破零目标不能被除零保护降级** —— 一律 P0。"""
        calc = DeviationCalculator()
        obs = calc.observe(
            deviation_type=DeviationType.POSITION.value,
            target=0.0, actual=0.001, subject="600000",
        )
        assert obs.level == "P0"
        assert obs.zero_target_breach is True


class TestClassification:
    def test_within_tolerance_is_p3(self) -> None:
        calc = DeviationCalculator()
        obs = calc.observe(
            deviation_type=DeviationType.POSITION.value,
            target=0.10, actual=0.101,
        )
        assert obs.level == "P3"
        assert obs.suggested_action == "record_only"

    def test_warn_is_p1(self) -> None:
        calc = DeviationCalculator()
        obs = calc.observe(
            deviation_type=DeviationType.POSITION.value,
            target=0.10, actual=0.103,   # 3% > warn 2%
        )
        assert obs.level == "P1"
        assert obs.suggested_action == "notify_requester"

    def test_critical_is_p0(self) -> None:
        calc = DeviationCalculator()
        obs = calc.observe(
            deviation_type=DeviationType.POSITION.value,
            target=0.10, actual=0.106,   # 6% > critical 5%
        )
        assert obs.level == "P0"
        assert obs.suggested_action == "reduce_position"

    def test_unknown_type_rejected(self) -> None:
        with pytest.raises(ValidationError):
            DeviationCalculator().observe(
                deviation_type="not_a_metric", target=1.0, actual=1.0
            )

    def test_all_three_types_registered(self) -> None:
        """PRD 5.5 ① 偏离：持仓 / 行业 / 总仓位。"""
        assert set(DEVIATION_METRICS) == {
            "position_drift", "industry_exposure", "exposure_drift",
        }


class TestPositionDeviation:
    def test_both_directions_checked(self) -> None:
        """**两个方向都要看** —— 超配与低配都是偏离。"""
        obs = DeviationCalculator().observe_positions(
            target_weights={"A": 0.10, "B": 0.10},
            actual_weights={"A": 0.13, "B": 0.07},
        )
        by_subject = {o.subject: o for o in obs}
        assert by_subject["A"].level == "P0"   # 超配 30%
        assert by_subject["B"].level == "P0"   # 低配 30%

    def test_symbol_only_in_actual_is_flagged(self) -> None:
        """目标里没有但实际持有 → 禁投池突破。"""
        obs = DeviationCalculator().observe_positions(
            target_weights={},
            actual_weights={"X": 0.02},
        )
        assert len(obs) == 1
        assert obs[0].zero_target_breach is True
        assert obs[0].level == "P0"

    def test_symbol_only_in_target_is_flagged(self) -> None:
        """目标里有但没持仓 → 低配。"""
        obs = DeviationCalculator().observe_positions(
            target_weights={"X": 0.10},
            actual_weights={},
        )
        assert len(obs) == 1
        assert obs[0].actual == 0.0
        assert obs[0].level == "P0"


class TestIndustryDeviation:
    def test_relative_to_benchmark(self) -> None:
        """**行业偏离相对基准**，不是相对 0。"""
        obs = DeviationCalculator().observe_industries(
            target_industry_weights={"银行": 0.30},
            actual_industry_weights={"银行": 0.36},
            benchmark_weights={"银行": 0.25},
        )
        bank = next(o for o in obs if o.subject == "银行")
        # 目标行业 0.30 - 基准 0.25 = 0.05；实际 0.36 - 0.25 = 0.11
        assert abs(bank.target - 0.05) < 1e-9
        assert abs(bank.actual - 0.11) < 1e-9
        assert abs(bank.deviation - 1.2) < 1e-6

    def test_neutral_industry_not_flagged(self) -> None:
        """与基准一致 → 无偏离。"""
        obs = DeviationCalculator().observe_industries(
            target_industry_weights={"银行": 0.25},
            actual_industry_weights={"银行": 0.25},
            benchmark_weights={"银行": 0.25},
        )
        bank = next(o for o in obs if o.subject == "银行")
        assert bank.deviation == 0.0
        assert bank.level == "P3"


class TestExposureDeviation:
    def test_exposure(self) -> None:
        obs = DeviationCalculator().observe_exposure(
            target_exposure=0.95, actual_exposure=0.80
        )
        assert abs(obs.deviation - 0.1578947368) < 1e-6
        assert obs.level == "P0"


class TestSummary:
    def test_empty_summary(self) -> None:
        s = DeviationCalculator().summary([])
        assert s["count"] == 0
        assert s["max_deviation"] == 0.0

    def test_summary_counts(self) -> None:
        obs = DeviationCalculator().observe_positions(
            target_weights={"A": 0.10, "B": 0.10},
            actual_weights={"A": 0.13, "B": 0.101},
        )
        s = DeviationCalculator().summary(obs)
        assert s["count"] == 2
        assert s["p0_count"] == 1
        assert s["p1_count"] == 0

    def test_worst(self) -> None:
        obs = DeviationCalculator().observe_positions(
            target_weights={"A": 0.10, "B": 0.10},
            actual_weights={"A": 0.13, "B": 0.11},
        )
        worst = DeviationCalculator().worst(obs)
        assert worst is not None
        assert worst.subject == "A"


# ======================================================================
# A5 集成
# ======================================================================
class TestMonitoringAgentIntegration:
    def test_deviation_alert(self) -> None:
        agent = MonitoringAgent()
        alert = agent.monitor_deviation(
            tenant_id="t1", strategy_id="s1",
            deviation_type="position_drift", target=0.10, actual=0.13,
            subject="600000",
        )
        assert alert.level == "P0"
        assert alert.metric == "position_drift"
        assert "600000" in alert.message

    def test_zero_target_breach_alert_says_so(self) -> None:
        """告警文案要说明是禁投池突破 —— 人要看懂才知道怎么处理。"""
        agent = MonitoringAgent()
        alert = agent.monitor_deviation(
            tenant_id="t1", strategy_id="s1",
            deviation_type="position_drift", target=0.0, actual=0.01,
            subject="600000",
        )
        assert alert.level == "P0"
        assert "禁投池" in alert.message

    def test_position_monitor_only_reports_p0_p1(self) -> None:
        """**P3 不打扰人**（PRD 5.5：误报 ≤15%）。"""
        agent = MonitoringAgent()
        alerts = agent.monitor_positions(
            tenant_id="t1", strategy_id="s1",
            target_weights={"A": 0.10, "B": 0.10},
            actual_weights={"A": 0.101, "B": 0.13},
        )
        assert len(alerts) == 1
        assert alerts[0].level == "P0"
        assert "B" in alerts[0].message

    def test_industry_monitor(self) -> None:
        agent = MonitoringAgent()
        alerts = agent.monitor_industries(
            tenant_id="t1", strategy_id="s1",
            target_industry_weights={"银行": 0.30},
            actual_industry_weights={"银行": 0.40},
            benchmark_weights={"银行": 0.25},
        )
        assert len(alerts) == 1
        assert alerts[0].level == "P0"

    def test_suggested_action_is_brake_only(self) -> None:
        """Q-8：监控只有刹车没有油门 —— 建议动作也只能是减速。"""
        agent = MonitoringAgent()
        alert = agent.monitor_deviation(
            tenant_id="t1", strategy_id="s1",
            deviation_type="position_drift", target=0.10, actual=0.20,
        )
        assert alert.action_taken in {
            "reduce_position", "notify_requester", "record_only",
        }
        assert "increase" not in alert.action_taken
        assert "resume" not in alert.action_taken


class TestMetricCoverage:
    def test_all_four_prd_categories_present(self) -> None:
        """PRD 5.5 四类指标都要有。"""
        from quant4.agents.monitoring_agent import MONITORED_METRICS

        # ① 偏离
        assert set(DEVIATION_METRICS) == {
            "position_drift", "industry_exposure", "exposure_drift",
        }
        # ② 衰减
        assert {"ic_decay", "turnover_spike", "win_rate_drop", "crowding"} <= set(
            MONITORED_METRICS
        )
        # ③ 执行
        assert {"slippage_ratio", "fill_rate_drop", "impact_cost"} <= set(
            MONITORED_METRICS
        )
        # ④ 异常
        assert {"drawdown", "daily_loss", "concentration", "liquidity_drop"} <= set(
            MONITORED_METRICS
        )
