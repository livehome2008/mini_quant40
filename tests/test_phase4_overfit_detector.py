"""Phase 4：过拟合检测器（DSR/PBO/PurgedCV/参数高原/L4 拥挤度）+ 前视扫描器。"""

from __future__ import annotations

import math

import pytest

from quant4.overfit.detector import OverfitDetector, OverfitThresholds
from quant4.overfit.lookahead import LookaheadScanner


def _returns(n: int = 500, mu: float = 0.0008, sigma: float = 0.01, seed: int = 7) -> list[float]:
    """确定性伪随机收益序列（线性同余发生器，保证可复现）。"""
    state = seed
    out = []
    for _ in range(n):
        state = (1103515245 * state + 12345) % (2**31)
        u = state / (2**31)
        v1 = (state * 7 % 1000) / 1000.0 + 1e-9
        z = math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v1)
        out.append(mu + sigma * z)
    return out


# ======================================================================
# DSR
# ======================================================================
def test_dsr_requires_trial_count():
    det = OverfitDetector()
    result = det.deflated_sharpe(_returns(), trial_count=1)
    assert result.trial_count == 1
    assert result.expected_max_sharpe == 0.0


def test_dsr_penalizes_more_trials():
    """试验次数越多，期望最大夏普门槛越高（PRD 8.4："你试了这么多次"）。"""
    det = OverfitDetector()
    rets = _returns()
    few = det.deflated_sharpe(rets, trial_count=10)
    many = det.deflated_sharpe(rets, trial_count=1000)
    assert many.expected_max_sharpe > few.expected_max_sharpe
    # 对弱信号，N 越大 DSR 越低
    weak = _returns(mu=0.0006, sigma=0.01, seed=13)
    dsr_few = det.deflated_sharpe(weak, trial_count=5).deflated_sharpe
    dsr_many = det.deflated_sharpe(weak, trial_count=2000).deflated_sharpe
    assert dsr_many < dsr_few


def test_dsr_passes_for_strong_signal_with_few_trials():
    det = OverfitDetector()
    rets = _returns(mu=0.004, sigma=0.005, seed=3)
    result = det.deflated_sharpe(rets, trial_count=5)
    assert result.deflated_sharpe > 0.95
    assert result.passed is True


def test_dsr_fails_for_weak_signal_with_many_trials():
    det = OverfitDetector()
    rets = _returns(mu=0.0002, sigma=0.01, seed=11)
    result = det.deflated_sharpe(rets, trial_count=5000)
    assert result.passed is False


def test_expected_max_sharpe_increases_with_n():
    det = OverfitDetector()
    values = [det.expected_max_sharpe(n, n_obs=500) for n in (2, 10, 100, 1000)]
    assert values == sorted(values)


def test_dsr_of_short_series_is_not_passed():
    det = OverfitDetector()
    result = det.deflated_sharpe([0.01, 0.02], trial_count=10)
    assert result.passed is False


# ======================================================================
# PBO (CSCV)
# ======================================================================
def test_pbo_on_noise_is_bounded():
    det = OverfitDetector()
    matrix = [_returns(400, mu=0.0002, sigma=0.01, seed=100 + i) for i in range(8)]
    result = det.probability_of_backtest_overfitting(matrix, n_splits=8)
    assert 0.0 <= result.pbo <= 1.0
    assert result.n_combinations > 0


def test_pbo_of_single_column_is_max_fail():
    det = OverfitDetector()
    result = det.probability_of_backtest_overfitting([_returns(100)], n_splits=4)
    assert result.passed is False


def test_pbo_result_reports_combination_count():
    det = OverfitDetector()
    matrix = [_returns(300, seed=200 + i) for i in range(5)]
    result = det.probability_of_backtest_overfitting(matrix, n_splits=4)
    assert result.n_combinations == (4 * 3) // 2


# ======================================================================
# 多重检验校正 t 值
# ======================================================================
def test_adjusted_t_stat_drops_with_more_trials():
    det = OverfitDetector()
    rets = _returns(mu=0.002, sigma=0.008, seed=5)
    few = det.adjusted_t_stat(rets, trial_count=10)
    many = det.adjusted_t_stat(rets, trial_count=2000)
    assert many < few


def test_adjusted_t_stat_requires_3_samples():
    det = OverfitDetector()
    assert det.adjusted_t_stat([0.01], trial_count=10) == 0.0


# ======================================================================
# OOS / IS
# ======================================================================
def test_oos_is_ratio_halves_when_signal_decays():
    det = OverfitDetector()
    is_ret = _returns(300, mu=0.002, sigma=0.01, seed=1)
    oos_ret = _returns(300, mu=0.0005, sigma=0.01, seed=2)
    ratio = det.oos_is_ratio(is_ret, oos_ret)
    assert ratio < 0.5


def test_oos_is_ratio_zero_when_no_is_signal():
    det = OverfitDetector()
    flat = [0.01, -0.01, 0.01, -0.01]
    assert det.oos_is_ratio(flat, flat) == 0.0


# ======================================================================
# 参数高原
# ======================================================================
def test_needle_parameter_is_detected():
    det = OverfitDetector()
    grid = {"center": 3.0, "n1": 0.5, "n2": 0.6, "n3": 0.55}
    result = det.parameter_plateau(grid)
    assert result.is_needle is True
    assert result.passed is False
    assert result.decay > 0.4


def test_plateau_parameter_passes():
    det = OverfitDetector()
    grid = {"center": 3.0, "n1": 2.9, "n2": 3.1, "n3": 2.95}
    result = det.parameter_plateau(grid)
    assert result.is_needle is False
    assert result.passed is True


def test_empty_grid_is_needle():
    det = OverfitDetector()
    result = det.parameter_plateau({})
    assert result.passed is False


# ======================================================================
# 分年度稳定性
# ======================================================================
def test_yearly_stability_requires_70_percent_same_sign():
    det = OverfitDetector()
    yearly = {"2020": 0.03, "2021": 0.02, "2022": 0.04, "2023": -0.01, "2024": 0.03}
    result = det.yearly_stability(yearly)
    assert result.same_sign_ratio == pytest.approx(0.8)
    assert result.passed is True


def test_yearly_stability_fails_when_sign_flips():
    det = OverfitDetector()
    yearly = {"2020": 0.03, "2021": -0.04, "2022": 0.02, "2023": -0.05}
    result = det.yearly_stability(yearly)
    assert result.passed is False


def test_yearly_stability_requires_min_abs_ic():
    det = OverfitDetector()
    yearly = {"2020": 0.005, "2021": 0.004, "2022": 0.006}
    result = det.yearly_stability(yearly)
    assert result.passed is False


# ======================================================================
# Purged K-Fold
# ======================================================================
def test_purged_kfold_runs_with_embargo():
    det = OverfitDetector()
    result = det.purged_kfold(_returns(200), n_folds=5, embargo=2)
    assert result.folds
    assert 0.0 <= result.same_sign_ratio <= 1.0


def test_purged_kfold_needs_enough_data():
    det = OverfitDetector()
    result = det.purged_kfold(_returns(5), n_folds=5)
    assert result.folds == []
    assert result.passed is False


# ======================================================================
# L1 综合
# ======================================================================
def test_factor_evaluation_collects_failed_checks():
    det = OverfitDetector()
    result = det.evaluate_factor(
        returns=_returns(mu=0.0001, sigma=0.01, seed=9),
        trial_count=3000,
        parameter_grid={"c": 1.0, "n1": 0.1, "n2": 0.2},
        yearly_ic={"2020": 0.001, "2021": -0.03, "2022": 0.002},
    )
    assert result.failed_checks
    assert result.passed is False


def test_factor_evaluation_detects_high_correlation_with_existing():
    det = OverfitDetector()
    base = _returns(mu=0.003, sigma=0.005, seed=4)
    result = det.evaluate_factor(
        returns=base,
        trial_count=3,
        existing_factor_returns=[list(base)],
    )
    assert result.max_correlation_existing > 0.99
    assert result.correlation_passed is False


# ======================================================================
# L2 策略级
# ======================================================================
def test_strategy_capacity_must_exceed_target_by_1_5x():
    det = OverfitDetector()
    result = det.evaluate_strategy(
        oos_is_ratio=0.8,
        plateau_passed=True,
        cost_sensitivity_passed=True,
        capacity_aum=100e6,
        target_aum=100e6,
        stress_periods_ok=2,
    )
    assert result.capacity_passed is False
    assert any("容量" in f for f in result.failed_checks)


def test_strategy_passes_all_checks():
    det = OverfitDetector()
    result = det.evaluate_strategy(
        oos_is_ratio=0.8,
        plateau_passed=True,
        cost_sensitivity_passed=True,
        capacity_aum=200e6,
        target_aum=100e6,
        stress_periods_ok=2,
        annual_turnover=5.0,
        crowding_percentile=0.3,
    )
    assert result.passed is True


def test_strategy_turnover_over_15x_fails():
    det = OverfitDetector()
    result = det.evaluate_strategy(
        oos_is_ratio=0.8,
        plateau_passed=True,
        cost_sensitivity_passed=True,
        capacity_aum=200e6,
        target_aum=100e6,
        stress_periods_ok=2,
        annual_turnover=20.0,
    )
    assert result.turnover_passed is False


# ======================================================================
# L3 组合级
# ======================================================================
def test_portfolio_pseudo_diversification_breach_detected():
    det = OverfitDetector()
    result = det.evaluate_portfolio(
        strategy_correlations=[0.2, 0.3],
        marginal_information_ratio=0.4,
        risk_budget_usage=0.5,
        top5_risk_concentration_before=0.40,
        top5_risk_concentration_after=0.60,
    )
    assert result.pseudo_diversification_breached is True
    assert result.passed is False


def test_portfolio_requires_positive_marginal_ir():
    det = OverfitDetector()
    result = det.evaluate_portfolio(
        strategy_correlations=[0.2],
        marginal_information_ratio=-0.1,
        risk_budget_usage=0.5,
        top5_risk_concentration_before=0.4,
        top5_risk_concentration_after=0.4,
    )
    assert any("边际信息比率" in f for f in result.failed_checks)


# ======================================================================
# L4 组织级
# ======================================================================
def test_org_level_detects_single_cluster_concentration():
    det = OverfitDetector()
    result = det.evaluate_org_level(
        factor_return_series=[],
        cluster_sizes=[80, 10, 10],
        operator_combination_counts={"a": 50, "b": 30, "c": 15, "d": 5},
        strategy_prediction_correlations=[0.2],
        residual_ic=0.05,
    )
    assert result.single_cluster_ratio > 0.30
    assert result.passed is False
    assert result.budget_reallocation_suggestion is not None


def test_org_level_passes_when_diverse():
    det = OverfitDetector()
    result = det.evaluate_org_level(
        factor_return_series=[],
        cluster_sizes=[10, 10, 10, 10],
        operator_combination_counts={
            "a": 12, "b": 12, "c": 12, "d": 12, "e": 12, "f": 12, "g": 12, "h": 16
        },
        strategy_prediction_correlations=[0.2, 0.3],
        residual_ic=0.05,
    )
    assert result.passed is True


def test_org_level_detects_model_homogenization():
    det = OverfitDetector()
    result = det.evaluate_org_level(
        factor_return_series=[],
        cluster_sizes=[10, 10],
        operator_combination_counts={"a": 50, "b": 50},
        strategy_prediction_correlations=[0.85],
        residual_ic=0.05,
    )
    assert any("同质化" in f for f in result.failed_checks)


def test_org_level_requires_residual_ic():
    det = OverfitDetector()
    result = det.evaluate_org_level(
        factor_return_series=[],
        cluster_sizes=[10, 10],
        operator_combination_counts={"a": 50, "b": 50},
        strategy_prediction_correlations=[0.2],
        residual_ic=0.001,
    )
    assert any("残差 IC" in f for f in result.failed_checks)


# ======================================================================
# 前视扫描器
# ======================================================================
def test_field_level_scanner_detects_publish_after_decision():
    scanner = LookaheadScanner()
    rows = [
        {"publish_time": "2024-01-05", "decision_time": "2024-01-04", "field": "eps"},
        {"publish_time": "2024-01-03", "decision_time": "2024-01-04", "field": "close"},
    ]
    findings = scanner.scan_field_level(rows)
    assert len(findings) == 1
    assert findings[0].field == "eps"


def test_field_level_scanner_clean():
    scanner = LookaheadScanner()
    rows = [{"publish_time": "2024-01-03", "decision_time": "2024-01-04"}]
    assert scanner.scan_field_level(rows) == []


def test_logic_level_scanner_detects_full_sample_ops():
    scanner = LookaheadScanner()
    config = {
        "full_sample_standardization": True,
        "full_sample_neutralization": True,
        "lookahead_fill": True,
    }
    findings = scanner.scan_logic_level(config)
    assert len(findings) == 3


def test_combined_report_is_clean_when_nothing_detected():
    scanner = LookaheadScanner()
    report = scanner.scan(
        rows=[{"publish_time": "2024-01-01", "decision_time": "2024-01-02"}],
        config={},
    )
    assert report.clean is True
    assert report.total == 0


def test_combined_report_counts_both_levels():
    scanner = LookaheadScanner()
    report = scanner.scan(
        rows=[{"publish_time": "2024-01-05", "decision_time": "2024-01-04"}],
        config={"lookahead_fill": True},
    )
    assert report.field_level_count == 1
    assert report.logic_level_count == 1
    assert report.total == 2


def test_thresholds_defaults_match_prd():
    t = OverfitThresholds()
    assert t.dsr_min == 0.95
    assert t.pbo_max == 0.20
    assert t.t_stat_min == 3.0
    assert t.oos_is_ratio_min == 0.50
    assert t.plateau_max_decay == 0.40
    assert t.max_factor_correlation == 0.70
    assert t.capacity_aum_multiplier == 1.5
    assert t.max_single_cluster_ratio == 0.30
    assert t.max_top3_operator_combo_ratio == 0.50
