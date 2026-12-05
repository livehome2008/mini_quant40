"""A5 ②③④ 三类指标的计算路径（PRD 5.5）。

## 本文件要证明的核心命题

**旧实现只有阈值，没有计算。**

`MonitoringAgent` 有 `MONITORED_METRICS`（阈值表）和 `classify()`（定级），
但**没有任何地方把指标算出来**。

于是：A5 只能对调用方塞进来的数字定级，
而那个数字是**自证** —— 调用方说胜率跌了 30%，A5 就报 P1。

这正是本项目要消灭的「自证取代取证」，
只不过这次藏在一个**看起来很完整**的模块里：
阈值表齐全、分类函数齐全、告警构造齐全，
唯独**没有计算**。

## 重点测的方向性陷阱

②③④ 里有两个"数值方向相反"的陷阱，
不测就会**静默误报**：

1. **`daily_loss` 单边** —— 涨 5% 不是"单日亏损"。
   不钳制的话涨幅变成负的亏损 → 误报 P1。
2. **`drawdown` 单边** —— 净值新高时不是"负回撤"。

还有两个"分母为零"的陷阱，
用 `max(x, epsilon)` 保护会把"无法计算"变成一个很小的数，
**静默地把最严重的情况降级**：

3. `turnover_spike` 基准换手为 0；
4. `slippage_ratio` 假设滑点为 0。

本模块一律**显式抛错**。
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from quant4.agents.artifacts import Fill
from quant4.agents.health_metrics import (
    ANOMALY_METRICS,
    DECAY_METRICS,
    EXECUTION_METRICS,
    HEALTH_METRICS,
    HealthCalculator,
    MetricCategory,
)
from quant4.agents.monitoring_agent import MONITORED_METRICS, MonitoringAgent
from quant4.errors import ValidationError

T = "tenant-1"
S = "strat-1"


@dataclass
class _Fill:
    """带冲击成本的成交。"""

    qty: float
    price: float
    impact_cost: float


# ======================================================================
# 阈值表一致性
# ======================================================================
class TestThresholdSingleSource:
    def test_monitored_metrics_equals_health_metrics(self) -> None:
        """`MONITORED_METRICS` 不得与 `HEALTH_METRICS` 走散。

        两份表迟早会走散，而走散的那份没人会去核对。
        """
        assert MONITORED_METRICS == HEALTH_METRICS

    def test_all_eleven_metrics_present(self) -> None:
        """②③④ 共 11 个指标（4 + 3 + 4）。"""
        assert len(DECAY_METRICS) == 4
        assert len(EXECUTION_METRICS) == 3
        assert len(ANOMALY_METRICS) == 4
        assert len(HEALTH_METRICS) == 11

    def test_every_metric_has_warn_and_critical(self) -> None:
        for name, th in HEALTH_METRICS.items():
            assert "warn" in th, name
            assert "critical" in th, name
            assert th["warn"] < th["critical"], name


# ======================================================================
# ② 衰减
# ======================================================================
class TestDecayMetrics:
    def test_ic_decay(self) -> None:
        assert HealthCalculator.ic_decay(0.50, 0.20) == pytest.approx(0.30)

    def test_ic_decay_rejects_non_positive_baseline(self) -> None:
        """早期 IC 非正 → 无法计算衰减 → 显式失败。"""
        with pytest.raises(ValidationError):
            HealthCalculator.ic_decay(0.0, 0.1)

    def test_ic_decay_rejects_negative_baseline(self) -> None:
        """负 IC（负因子）不能作为衰减基准。"""
        with pytest.raises(ValidationError):
            HealthCalculator.ic_decay(-0.2, -0.1)

    def test_turnover_spike(self) -> None:
        assert HealthCalculator.turnover_spike(0.6, 0.2) == pytest.approx(3.0)

    def test_turnover_spike_rejects_zero_baseline(self) -> None:
        """基准为 0 → 比值无意义 → 显式失败（不得 epsilon 保护）。"""
        with pytest.raises(ValidationError):
            HealthCalculator.turnover_spike(0.6, 0.0)

    def test_win_rate_drop(self) -> None:
        assert HealthCalculator.win_rate_drop(0.60, 0.45) == pytest.approx(0.15)

    def test_win_rate_increase_is_not_a_drop(self) -> None:
        """胜率**上升**不是问题 —— 必须钳到 0，不得误报。"""
        assert HealthCalculator.win_rate_drop(0.45, 0.60) == 0.0

    def test_crowding(self) -> None:
        assert HealthCalculator.crowding(0.72) == pytest.approx(0.72)

    def test_crowding_rejects_out_of_range(self) -> None:
        """拥挤度是**分位数**，必须在 [0,1]。"""
        with pytest.raises(ValidationError):
            HealthCalculator.crowding(1.5)
        with pytest.raises(ValidationError):
            HealthCalculator.crowding(-0.1)


# ======================================================================
# ③ 执行
# ======================================================================
class TestExecutionMetrics:
    def test_slippage_ratio(self) -> None:
        assert HealthCalculator.slippage_ratio(0.003, 0.001) == pytest.approx(3.0)

    def test_slippage_ratio_rejects_zero_assumption(self) -> None:
        """假设滑点为 0 → 比值无意义 → 显式失败。"""
        with pytest.raises(ValidationError):
            HealthCalculator.slippage_ratio(0.003, 0.0)

    def test_fill_rate_drop(self) -> None:
        assert HealthCalculator.fill_rate_drop(0.95, 0.70) == pytest.approx(0.25)

    def test_fill_rate_above_expectation_is_not_a_drop(self) -> None:
        """成交率高于预期 → 钳到 0。"""
        assert HealthCalculator.fill_rate_drop(0.70, 0.95) == 0.0

    def test_impact_cost_is_notional_weighted(self) -> None:
        """冲击成本按**成交额**加权，不是简单平均。

        大单的成本才是真正拖累组合的成本。
        """
        fills = [
            _Fill(qty=100, price=10.0, impact_cost=0.001),   # notional 1000
            _Fill(qty=900, price=10.0, impact_cost=0.010),   # notional 9000
        ]
        # (0.001*1000 + 0.010*9000) / 10000 = 0.0091
        assert HealthCalculator.impact_cost(fills) == pytest.approx(0.0091)

    def test_impact_cost_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            HealthCalculator.impact_cost([])

    def test_impact_cost_rejects_zero_notional(self) -> None:
        with pytest.raises(ValidationError):
            HealthCalculator.impact_cost([_Fill(qty=0, price=10.0,
                                                impact_cost=0.001)])


# ======================================================================
# ④ 异常
# ======================================================================
class TestAnomalyMetrics:
    def test_drawdown(self) -> None:
        assert HealthCalculator.drawdown(1.0, 0.9) == pytest.approx(0.10)

    def test_drawdown_at_new_high_is_zero(self) -> None:
        """净值新高 → 没有回撤，不是**负回撤**。"""
        assert HealthCalculator.drawdown(1.0, 1.1) == 0.0

    def test_drawdown_rejects_non_positive_peak(self) -> None:
        with pytest.raises(ValidationError):
            HealthCalculator.drawdown(0.0, 0.9)

    def test_daily_loss(self) -> None:
        assert HealthCalculator.daily_loss(-0.03) == pytest.approx(0.03)

    def test_daily_gain_is_not_a_loss(self) -> None:
        """涨 5% 不是"单日亏损" —— 钳到 0，不得误报 P1。"""
        assert HealthCalculator.daily_loss(0.05) == 0.0

    def test_concentration_max(self) -> None:
        weights = {"A": 0.10, "B": 0.35, "C": 0.20}
        assert HealthCalculator.concentration(weights) == pytest.approx(0.35)

    def test_concentration_specific_symbol(self) -> None:
        weights = {"A": 0.10, "B": 0.35}
        assert HealthCalculator.concentration(weights, "A") == pytest.approx(0.10)

    def test_concentration_uses_absolute_value(self) -> None:
        """空头集中度同样是集中度。"""
        assert HealthCalculator.concentration({"A": -0.30}) == pytest.approx(0.30)

    def test_concentration_rejects_unknown_symbol(self) -> None:
        with pytest.raises(ValidationError):
            HealthCalculator.concentration({"A": 0.1}, "Z")

    def test_concentration_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            HealthCalculator.concentration({})

    def test_liquidity_drop(self) -> None:
        assert HealthCalculator.liquidity_drop(1000.0, 500.0) == pytest.approx(0.5)

    def test_liquidity_increase_is_not_a_drop(self) -> None:
        assert HealthCalculator.liquidity_drop(1000.0, 2000.0) == 0.0

    def test_liquidity_drop_rejects_zero_baseline(self) -> None:
        with pytest.raises(ValidationError):
            HealthCalculator.liquidity_drop(0.0, 500.0)


# ======================================================================
# 定级
# ======================================================================
class TestClassification:
    def test_below_warn_is_p3(self) -> None:
        level, action = HealthCalculator.classify("ic_decay", 0.1)
        assert level == "P3"
        assert action == "record_only"

    def test_between_thresholds_is_p1(self) -> None:
        level, action = HealthCalculator.classify("ic_decay", 0.40)
        assert level == "P1"
        assert action == "notify_requester"

    def test_above_critical_is_p0(self) -> None:
        level, action = HealthCalculator.classify("ic_decay", 0.60)
        assert level == "P0"
        assert action == "escalate_to_risk_manager"

    def test_unknown_metric_rejected(self) -> None:
        with pytest.raises(ValidationError):
            HealthCalculator.classify("not_a_metric", 1.0)

    def test_category_mapping(self) -> None:
        obs = HealthCalculator().observe("ic_decay", 0.4)
        assert obs.category == MetricCategory.DECAY.value
        obs = HealthCalculator().observe("slippage_ratio", 1.6)
        assert obs.category == MetricCategory.EXECUTION.value
        obs = HealthCalculator().observe("drawdown", 0.06)
        assert obs.category == MetricCategory.ANOMALY.value


# ======================================================================
# 运行时路径
# ======================================================================
class TestRuntimeMonitoring:
    def test_monitor_decay_detects_ic_decay(self) -> None:
        """IC 衰减 + 换手放大 → 告警。

        注意换手倍数要真的超过 warn 阈值（2.0×）才会报 ——
        0.30/0.20 = 1.5× 只是 P3。
        """
        a = MonitoringAgent()
        alerts = a.monitor_decay(
            tenant_id=T, strategy_id=S,
            early_ic=0.60, recent_ic=0.10,
            early_win_rate=0.55, recent_win_rate=0.53,
            actual_turnover=0.60, baseline_turnover=0.20,
            crowding_percentile=0.30,
        )
        metrics = {al.metric for al in alerts}
        assert "ic_decay" in metrics
        assert "turnover_spike" in metrics

    def test_turnover_below_threshold_is_p3(self) -> None:
        """换手 1.5× 不到 warn(2.0×) → 不报。"""
        a = MonitoringAgent()
        alerts = a.monitor_decay(
            tenant_id=T, strategy_id=S,
            early_ic=0.60, recent_ic=0.58,
            early_win_rate=0.55, recent_win_rate=0.53,
            actual_turnover=0.30, baseline_turnover=0.20,
            crowding_percentile=0.30,
        )
        assert {al.metric for al in alerts} == set()

    def test_monitor_decay_no_alert_when_healthy(self) -> None:
        """健康时不报 —— 误报率 ≤15% 是硬指标（PRD 5.5）。"""
        a = MonitoringAgent()
        alerts = a.monitor_decay(
            tenant_id=T, strategy_id=S,
            early_ic=0.60, recent_ic=0.58,
            early_win_rate=0.55, recent_win_rate=0.54,
            actual_turnover=0.20, baseline_turnover=0.20,
            crowding_percentile=0.30,
        )
        assert alerts == []

    def test_monitor_execution_detects_slippage(self) -> None:
        a = MonitoringAgent()
        alerts = a.monitor_execution(
            tenant_id=T, strategy_id=S,
            actual_slippage=0.004, assumed_slippage=0.001,
            expected_fill_rate=0.95, actual_fill_rate=0.90,
        )
        metrics = {al.metric for al in alerts}
        assert "slippage_ratio" in metrics

    def test_monitor_execution_detects_fill_rate_drop(self) -> None:
        a = MonitoringAgent()
        alerts = a.monitor_execution(
            tenant_id=T, strategy_id=S,
            actual_slippage=0.001, assumed_slippage=0.001,
            expected_fill_rate=0.95, actual_fill_rate=0.50,
        )
        metrics = {al.metric for al in alerts}
        assert "fill_rate_drop" in metrics

    def test_monitor_execution_includes_impact_cost(self) -> None:
        a = MonitoringAgent()
        fills = [
            Fill(tenant_id=T, order_id="o1", ts="t1", symbol="A",
                 side="BUY", price=10.0, qty=100),
        ]
        # Fill 工件没有 impact_cost 字段 → 用 dataclass 替身
        from dataclasses import dataclass as _dc

        @_dc
        class F:
            qty: float
            price: float
            impact_cost: float

        alerts = a.monitor_execution(
            tenant_id=T, strategy_id=S,
            actual_slippage=0.001, assumed_slippage=0.001,
            expected_fill_rate=0.95, actual_fill_rate=0.95,
            fills=[F(qty=100, price=10.0, impact_cost=0.008)],
        )
        metrics = {al.metric for al in alerts}
        assert "impact_cost" in metrics

    def test_monitor_anomaly_detects_all(self) -> None:
        a = MonitoringAgent()
        alerts = a.monitor_anomaly(
            tenant_id=T, strategy_id=S,
            peak_nav=1.0, current_nav=0.85,
            daily_return=-0.06,
            weights={"A": 0.60, "B": 0.40},
            avg_volume_before=1000.0, avg_volume_now=300.0,
        )
        metrics = {al.metric for al in alerts}
        assert metrics == {"drawdown", "daily_loss", "concentration",
                           "liquidity_drop"}

    def test_monitor_anomaly_no_false_positive_on_gains(self) -> None:
        """净值新高 + 当日上涨 + 流动性改善 → 不得报任何告警。

        这是最容易出误报的地方（方向性 bug）。
        """
        a = MonitoringAgent()
        alerts = a.monitor_anomaly(
            tenant_id=T, strategy_id=S,
            peak_nav=1.0, current_nav=1.05,
            daily_return=0.05,
            weights={"A": 0.10, "B": 0.09},
            avg_volume_before=1000.0, avg_volume_now=2000.0,
        )
        assert alerts == []

    def test_alerts_carry_computed_value(self) -> None:
        """告警里的 actual 必须是**算出来的**值。"""
        a = MonitoringAgent()
        alerts = a.monitor_anomaly(
            tenant_id=T, strategy_id=S,
            peak_nav=1.0, current_nav=0.85,
            daily_return=0.0,
            weights={"A": 0.10},
            avg_volume_before=1000.0, avg_volume_now=1000.0,
        )
        dd = next(al for al in alerts if al.metric == "drawdown")
        assert dd.actual == pytest.approx(0.15)
        assert dd.threshold == ANOMALY_METRICS["drawdown"]["critical"]

    def test_alerts_have_action_taken(self) -> None:
        """告警必须带动作 —— 但动作只能是刹车。"""
        a = MonitoringAgent()
        alerts = a.monitor_anomaly(
            tenant_id=T, strategy_id=S,
            peak_nav=1.0, current_nav=0.50,
            daily_return=0.0,
            weights={"A": 0.10},
            avg_volume_before=1000.0, avg_volume_now=1000.0,
        )
        for al in alerts:
            assert al.action_taken in {
                "record_only", "notify_requester", "escalate_to_risk_manager",
            }


# ======================================================================
# 元测试：计算路径真的在工作
# ======================================================================
class TestMetaCalculatorReallyComputes:
    """把输入改坏 → 输出必须跟着变。

    如果这些能通过，说明计算根本没接上（或者算的是常数）。
    """

    def test_meta_ic_decay_responds_to_recent_ic(self) -> None:
        a = HealthCalculator.ic_decay(0.60, 0.10)
        b = HealthCalculator.ic_decay(0.60, 0.50)
        assert a > b

    def test_meta_turnover_responds_to_actual(self) -> None:
        assert (HealthCalculator.turnover_spike(0.4, 0.2)
                > HealthCalculator.turnover_spike(0.2, 0.2))

    def test_meta_slippage_responds_to_actual(self) -> None:
        assert (HealthCalculator.slippage_ratio(0.004, 0.001)
                > HealthCalculator.slippage_ratio(0.002, 0.001))

    def test_meta_liquidity_responds_to_now(self) -> None:
        assert (HealthCalculator.liquidity_drop(1000.0, 200.0)
                > HealthCalculator.liquidity_drop(1000.0, 800.0))

    def test_meta_runtime_path_uses_computed_values(self) -> None:
        """反证运行时路径真的在算 —— 改输入必须改告警值。"""
        a = MonitoringAgent()
        severe = a.monitor_anomaly(
            tenant_id=T, strategy_id=S,
            peak_nav=1.0, current_nav=0.70,
            daily_return=0.0, weights={"A": 0.10},
            avg_volume_before=1000.0, avg_volume_now=1000.0)
        mild = a.monitor_anomaly(
            tenant_id=T, strategy_id=S,
            peak_nav=1.0, current_nav=0.95,
            daily_return=0.0, weights={"A": 0.10},
            avg_volume_before=1000.0, avg_volume_now=1000.0)
        s = next(al for al in severe if al.metric == "drawdown")
        m = next(al for al in mild if al.metric == "drawdown")
        assert s.actual > m.actual

    def test_meta_runtime_path_responds_to_turnover(self) -> None:
        a = MonitoringAgent()
        high = a.monitor_decay(
            tenant_id=T, strategy_id=S,
            early_ic=0.5, recent_ic=0.5,
            early_win_rate=0.5, recent_win_rate=0.5,
            actual_turnover=0.8, baseline_turnover=0.2,
            crowding_percentile=0.1)
        low = a.monitor_decay(
            tenant_id=T, strategy_id=S,
            early_ic=0.5, recent_ic=0.5,
            early_win_rate=0.5, recent_win_rate=0.5,
            actual_turnover=0.2, baseline_turnover=0.2,
            crowding_percentile=0.1)
        assert len(high) > len(low)
