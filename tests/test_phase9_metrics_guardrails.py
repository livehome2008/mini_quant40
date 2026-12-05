"""PRD 15.4 指标体系与护栏测试。

重点验证：护栏是**区间**不是单值；越界不静默；北极星分母是"研究员·月"。
"""

from __future__ import annotations

import pytest

from quant4.errors import ValidationError
from quant4.harness.metrics import (
    GUARDRAILS,
    NORTH_STAR,
    FactorOutcome,
    FactorOutcomeRegistry,
    GuardrailBand,
    MetricRegistry,
    MetricStatus,
)


class TestGuardrailBands:
    def test_reject_rate_is_a_band_not_a_point(self) -> None:
        """驳回率是 60%–80% 区间 —— 太松太严都不合格。"""
        band = next(b for b in GUARDRAILS if b.metric == "gate_reject_rate")
        assert band.lower == 0.60
        assert band.upper == 0.80
        assert band.classify(0.70) is MetricStatus.ON_TARGET
        assert band.classify(0.50) is MetricStatus.BELOW_TARGET
        assert band.classify(0.90) is MetricStatus.ABOVE_TARGET

    def test_zero_violation_guardrail(self) -> None:
        band = next(
            b for b in GUARDRAILS if b.metric == "privilege_violation_count"
        )
        assert band.lower == 0.0 and band.upper == 0.0
        assert band.classify(0.0) is MetricStatus.ON_TARGET
        assert band.classify(1.0) is MetricStatus.ABOVE_TARGET

    def test_repro_consistency_must_be_100pct(self) -> None:
        band = next(
            b for b in GUARDRAILS if b.metric == "repro_consistency_rate"
        )
        assert band.classify(1.0) is MetricStatus.ON_TARGET
        assert band.classify(0.99) is MetricStatus.BELOW_TARGET

    def test_north_star_is_lower_bounded(self) -> None:
        assert NORTH_STAR.lower == 0.8
        assert NORTH_STAR.upper is None
        assert NORTH_STAR.classify(0.9) is MetricStatus.ON_TARGET
        assert NORTH_STAR.classify(0.5) is MetricStatus.BELOW_TARGET

    def test_all_bands_have_description(self) -> None:
        for band in GUARDRAILS:
            assert band.description, band.metric


class TestMetricRegistry:
    def test_observe_and_report(self) -> None:
        registry = MetricRegistry()
        registry.observe(metric="gate_reject_rate", value=0.70, period="2026-11")
        registry.observe(
            metric="privilege_violation_count", value=0, period="2026-11"
        )
        report = registry.report("2026-11")
        assert report.status_of("gate_reject_rate") is MetricStatus.ON_TARGET
        assert report.status_of("privilege_violation_count") is MetricStatus.ON_TARGET
        assert report.breaches() == []

    def test_breach_is_not_silent(self) -> None:
        """护栏越界必须被列出来。"""
        registry = MetricRegistry()
        registry.observe(metric="gate_reject_rate", value=0.95, period="2026-11")
        report = registry.report("2026-11")
        assert report.breaches()
        assert any("gate_reject_rate" in b for b in report.breaches())

    def test_unknown_metric_rejected(self) -> None:
        registry = MetricRegistry()
        with pytest.raises(ValidationError):
            registry.observe(metric="不存在的指标", value=1.0)

    def test_missing_metric_is_no_data(self) -> None:
        registry = MetricRegistry()
        report = registry.report("2026-11")
        assert report.status_of("gate_reject_rate") is MetricStatus.NO_DATA

    def test_report_takes_latest_observation(self) -> None:
        registry = MetricRegistry()
        registry.observe(metric="gate_reject_rate", value=0.95, period="2026-11")
        registry.observe(metric="gate_reject_rate", value=0.70, period="2026-11")
        report = registry.report("2026-11")
        assert report.status_of("gate_reject_rate") is MetricStatus.ON_TARGET

    def test_period_isolation(self) -> None:
        registry = MetricRegistry()
        registry.observe(metric="gate_reject_rate", value=0.95, period="2026-10")
        registry.observe(metric="gate_reject_rate", value=0.70, period="2026-11")
        assert registry.report("2026-11").breaches() == []
        assert registry.report("2026-10").breaches()


class TestNorthStar:
    def test_denominator_is_researcher_months(self) -> None:
        """分母是研究员·月，不是绝对产出量。"""
        reg = FactorOutcomeRegistry()
        for i in range(3):
            reg.record(
                FactorOutcome(
                    factor_id=f"f{i}",
                    researcher="研究员A",
                    passed_all_gates=True,
                    survived_oos_3m=True,
                    month="2026-11",
                )
            )
        # 1 名研究员 × 1 月 = 1 分母，3 个有效因子
        assert reg.researcher_months(month="2026-11") == 1.0
        assert reg.effective_count(month="2026-11") == 3
        assert reg.north_star(month="2026-11") == pytest.approx(3.0)

    def test_failed_gates_not_counted(self) -> None:
        reg = FactorOutcomeRegistry()
        reg.record(
            FactorOutcome(
                factor_id="f0", researcher="A", passed_all_gates=False,
                survived_oos_3m=True, month="2026-11",
            )
        )
        assert reg.effective_count(month="2026-11") == 0

    def test_not_survived_not_counted(self) -> None:
        reg = FactorOutcomeRegistry()
        reg.record(
            FactorOutcome(
                factor_id="f0", researcher="A", passed_all_gates=True,
                survived_oos_3m=False, month="2026-11",
            )
        )
        assert reg.effective_count(month="2026-11") == 0

    def test_zero_denominator_returns_zero(self) -> None:
        reg = FactorOutcomeRegistry()
        assert reg.north_star(month="2026-11") == 0.0

    def test_multiple_researchers_scale_denominator(self) -> None:
        reg = FactorOutcomeRegistry()
        reg.record(
            FactorOutcome(
                factor_id="f0", researcher="A", passed_all_gates=True,
                survived_oos_3m=True, month="2026-11",
            )
        )
        reg.record(
            FactorOutcome(
                factor_id="f1", researcher="B", passed_all_gates=True,
                survived_oos_3m=True, month="2026-11",
            )
        )
        assert reg.researcher_months(month="2026-11") == 2.0
        assert reg.north_star(month="2026-11") == pytest.approx(1.0)

    def test_is_effective_requires_both(self) -> None:
        outcome = FactorOutcome(
            factor_id="f", researcher="A",
            passed_all_gates=True, survived_oos_3m=False,
        )
        assert not outcome.is_effective
