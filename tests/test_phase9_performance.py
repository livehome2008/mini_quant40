"""PRD 12.1 延迟预算分解测试。

重点验证：**区分"单阶段超支"与"总超但各阶段正常"** —— 二者处置完全不同。
"""

from __future__ import annotations

import pytest

from quant4.errors import ValidationError
from quant4.harness.performance import (
    LATENCY_BUDGETS,
    N1_BACKTEST,
    N2_DEBATE,
    N4_INTRADAY_MONITOR,
    PerfClass,
    check_stages,
    get_budget,
)


class TestBudgets:
    def test_four_budgets_registered(self) -> None:
        assert set(LATENCY_BUDGETS) == {"N1", "N2", "N3", "N4"}

    def test_n1_has_six_stages(self) -> None:
        assert len(N1_BACKTEST.stages) == 6

    def test_n1_stage_budgets_match_prd(self) -> None:
        budgets = {s.name: s.budget_seconds for s in N1_BACKTEST.stages}
        assert budgets["快照加载"] == 8.0
        assert budgets["因子计算"] == 30.0
        assert budgets["中性化 + 打分"] == 10.0
        assert budgets["组合构建"] == 12.0
        assert budgets["撮合"] == 18.0
        assert budgets["归因 + 报告生成"] == 7.0

    def test_n1_factor_cache_budget(self) -> None:
        """同因子第二次计算走结果缓存（30s → 6s）。"""
        stage = next(
            s for s in N1_BACKTEST.stages if s.name == "因子计算"
        )
        assert stage.cached_budget_seconds == 6.0

    def test_n1_total_exceeds_target(self) -> None:
        """PRD：合计 85 s → 目标 75 s（需要优化）。"""
        assert N1_BACKTEST.total_budget_seconds == 85.0
        assert N1_BACKTEST.p95_target_seconds == 75.0

    def test_n2_stage_budgets_match_prd(self) -> None:
        budgets = {s.name: s.budget_seconds for s in N2_DEBATE.stages}
        assert budgets == {"提案": 25.0, "批判": 20.0, "修正": 35.0, "裁判": 8.0}

    def test_n4_alert_budget_is_60s(self) -> None:
        assert N4_INTRADAY_MONITOR.p95_target_seconds == 60.0
        assert sum(s.budget_seconds for s in N4_INTRADAY_MONITOR.stages) == 19.0

    def test_n4_has_headroom(self) -> None:
        """留出余量 —— 余量不足意味着高峰期必然违约。"""
        assert N4_INTRADAY_MONITOR.headroom_seconds > 0

    def test_every_stage_has_optimization_hint(self) -> None:
        for budget in LATENCY_BUDGETS.values():
            for stage in budget.stages:
                assert stage.optimization, f"{budget.code}/{stage.name}"

    def test_unknown_budget_rejected(self) -> None:
        with pytest.raises(ValidationError):
            get_budget("N9")


class TestCheckStages:
    def test_within_budget(self) -> None:
        result = check_stages(
            "N4",
            {
                "行情摄入 + 持仓快照": 2.0,
                "偏离/暴露计算": 4.0,
                "阈值判定 + 分级": 0.5,
                "告警投递": 8.0,
            },
        )
        assert result["perf_class"] == PerfClass.WITHIN_BUDGET.value
        assert result["within_target"]
        assert result["overrunning_stages"] == []

    def test_stage_overrun_detected(self) -> None:
        """单阶段超预算 → STAGE_OVERRUN（实现问题）。"""
        result = check_stages(
            "N4",
            {
                "行情摄入 + 持仓快照": 2.0,
                "偏离/暴露计算": 30.0,   # 预算 5s
                "阈值判定 + 分级": 0.5,
                "告警投递": 8.0,
            },
        )
        assert result["perf_class"] == PerfClass.STAGE_OVERRUN.value
        assert result["overrunning_stages"] == ["偏离/暴露计算"]
        assert not result["within_target"]

    def test_aggregate_overrun_distinguished(self) -> None:
        """各阶段正常但合计超总预算 → AGGREGATE_OVERRUN（并行化/排队问题）。"""
        # N1 各阶段都在预算内，但合计 85s > 目标 75s
        actual = {s.name: s.budget_seconds for s in N1_BACKTEST.stages}
        result = check_stages("N1", actual)
        assert result["perf_class"] == PerfClass.AGGREGATE_OVERRUN.value
        assert result["overrunning_stages"] == []
        assert not result["within_target"]
        assert "并行化" in result["diagnosis"]

    def test_cached_budget_relaxes_limit(self) -> None:
        """缓存命中时因子计算按 6s 判定。"""
        actual = {s.name: s.budget_seconds for s in N1_BACKTEST.stages}
        actual["因子计算"] = 8.0  # 超过 6s 但未超 30s
        result = check_stages("N1", actual, cached=True)
        assert "因子计算" in result["overrunning_stages"]
        result_nocache = check_stages("N1", actual, cached=False)
        assert "因子计算" not in result_nocache["overrunning_stages"]

    def test_missing_stage_reported(self) -> None:
        result = check_stages("N4", {"告警投递": 5.0})
        assert result["missing_stages"]
        assert result["perf_class"] == PerfClass.STAGE_OVERRUN.value

    def test_slowest_stage_identified(self) -> None:
        """定位瓶颈的第一嫌疑。"""
        result = check_stages(
            "N4",
            {
                "行情摄入 + 持仓快照": 1.0,
                "偏离/暴露计算": 20.0,
                "阈值判定 + 分级": 0.5,
                "告警投递": 5.0,
            },
        )
        assert result["slowest_stage"] == "偏离/暴露计算"

    def test_diagnosis_mentions_optimization_hint(self) -> None:
        result = check_stages(
            "N4",
            {
                "行情摄入 + 持仓快照": 1.0,
                "偏离/暴露计算": 30.0,
                "阈值判定 + 分级": 0.5,
                "告警投递": 5.0,
            },
        )
        assert "增量计算" in result["diagnosis"]
