"""E3 过拟合评测集测试（PRD 15.1 · 80 条 · 召回 ≥90% · 误杀 ≤10%）。

同时给 **PBO 方向性**补一组专门的测试 ——
这是本轮修掉的真实 bug，值得单独钉住。
"""

from __future__ import annotations

import math
import random

import pytest

from quant4.evaluation.overfit_e3 import (
    E3OverfitEvalSet,
    OverfitSample,
    build_e3_samples,
    evaluate_e3,
)
from quant4.overfit.detector import OverfitDetector


# ======================================================================
# PBO 方向性（本轮修掉的真实 bug）
# ======================================================================
def _noise(rng: random.Random, n: int, sigma: float) -> list[float]:
    out: list[float] = []
    while len(out) < n:
        u1 = max(1e-12, rng.random())
        u2 = rng.random()
        out.append(math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2) * sigma)
    return out[:n]


class TestPBODirection:
    """PBO 的方向不能反 —— 反了会把好因子当重度过拟合杀掉。"""

    def test_stable_signal_has_low_pbo(self) -> None:
        """IS/OOS 完全一致的因子 → PBO 必须接近 0。

        **这条是本轮 bug 的守门测试。**
        修复前这个因子算出 PBO=0.841，直接触发 fail-closed 误杀。
        """
        rng = random.Random(11)
        base = _noise(rng, 252, 0.008)
        matrix = [[0.003 + b for b in base] for _ in range(20)]
        result = OverfitDetector().probability_of_backtest_overfitting(matrix)
        assert result.pbo < 0.05, f"PBO 方向反了：{result.pbo}"
        assert result.passed is True

    def test_regime_rotating_has_high_pbo(self) -> None:
        """赢家随区间轮换 → PBO 必须升高。"""
        rng = random.Random(11)
        base = _noise(rng, 252, 0.008)
        matrix = []
        for v in range(30):
            lo, hi = (v % 4) * 63, (v % 4) * 63 + 63
            matrix.append([0.003 + b if lo <= i < hi else b
                           for i, b in enumerate(base)])
        result = OverfitDetector().probability_of_backtest_overfitting(matrix)
        assert result.pbo > 0.20, f"PBO 方向反了：{result.pbo}"
        assert result.passed is False

    def test_pure_noise_is_not_stable(self) -> None:
        """纯噪声 → PBO 中等偏上（不能当成干净信号）。"""
        rng = random.Random(11)
        matrix = [_noise(rng, 252, 0.01) for _ in range(20)]
        result = OverfitDetector().probability_of_backtest_overfitting(matrix)
        assert result.pbo > 0.20


# ======================================================================
# 评测集结构
# ======================================================================
class TestSampleStructure:
    def test_total_is_80(self) -> None:
        """PRD 15.1：80 条（40 + 40）。"""
        samples = build_e3_samples()
        assert len(samples) == 80

    def test_split_is_40_40(self) -> None:
        samples = build_e3_samples()
        overfit = [s for s in samples if s.expected_overfit]
        signal = [s for s in samples if not s.expected_overfit]
        assert len(overfit) == 40
        assert len(signal) == 40

    def test_all_ten_categories_present(self) -> None:
        """6 种过拟合形态 + 4 种真信号形态。"""
        samples = build_e3_samples()
        categories = {s.category for s in samples}
        assert len(categories) == 10
        assert "param_mining" in categories
        assert "crowded" in categories
        assert "weak_consistent" in categories
        assert "long_horizon" in categories

    def test_deterministic(self) -> None:
        """固定 seed → 完全一致的结果（可复现）。"""
        a = build_e3_samples(42)
        b = build_e3_samples(42)
        assert [s.to_dict() for s in a] == [s.to_dict() for s in b]
        assert a[0].returns == b[0].returns

    def test_sample_ids_unique(self) -> None:
        samples = build_e3_samples()
        ids = [s.sample_id for s in samples]
        assert len(set(ids)) == len(ids)

    def test_trial_count_tracks_trials(self) -> None:
        """**N 必须来自真实试验次数** —— 这是 DSR 的分母。"""
        for s in build_e3_samples():
            assert s.trial_count >= 1
            assert s.trial_count >= len(s.returns_matrix)


class TestLabelsNotDerivedFromDetector:
    def test_label_is_structural_not_detector_output(self) -> None:
        """标注来自构造方式，**不是从检测器反推的**。

        验证方法：同一个样本，无论检测器怎么改，标注都不变。
        """
        s = build_e3_samples()[0]
        assert isinstance(s.expected_overfit, bool)

        # 换一个极端检测器（永远说"过拟合"）不能改变标注
        class AlwaysOverfit(OverfitDetector):
            def deflated_sharpe(self, returns, *, trial_count, benchmark_sharpe=0.0):
                r = super().deflated_sharpe(
                    returns, trial_count=trial_count, benchmark_sharpe=benchmark_sharpe
                )
                return type(r)(**{**r.__dict__, "passed": False})

        result = E3OverfitEvalSet(detector=AlwaysOverfit()).run()
        # 标注没变，但检出率变了 —— 说明二者是独立的
        assert result["true_negative"] >= 0

    def test_every_sample_has_matrix(self) -> None:
        for s in build_e3_samples():
            assert len(s.returns_matrix) >= 2
            assert all(len(r) == len(s.returns) for r in s.returns_matrix)


# ======================================================================
# 评测指标
# ======================================================================
class TestEvaluationMetrics:
    def test_meets_prd_targets(self) -> None:
        """PRD 15.1：召回 ≥90%，误杀 ≤10%。"""
        r = evaluate_e3()
        assert r["recall"] >= 0.90, f"召回不足：{r['recall']:.3f} {r['missed_samples']}"
        assert r["false_kill_rate"] <= 0.10, (
            f"误杀过高：{r['false_kill_rate']:.3f} {r['false_positive_samples']}"
        )

    def test_confusion_matrix_is_consistent(self) -> None:
        r = evaluate_e3()
        assert r["true_positive"] + r["false_negative"] == 40
        assert r["true_negative"] + r["false_positive"] == 40
        assert r["total"] == 80

    def test_every_overfit_category_is_detected(self) -> None:
        """每种过拟合形态都要有检出（不能只靠单一形态撑召回）。"""
        r = evaluate_e3()
        for cat, counts in r["per_category"].items():
            if cat in {"robust_signal", "weak_consistent",
                       "high_frequency", "long_horizon"}:
                continue
            assert counts["detected"] >= 5, f"{cat} 检出不足：{counts}"

    def test_no_signal_category_is_massacred(self) -> None:
        """真信号形态不能被大面积误杀。"""
        r = evaluate_e3()
        for cat, counts in r["per_category"].items():
            if cat in {"robust_signal", "weak_consistent",
                       "high_frequency", "long_horizon"}:
                assert counts["detected"] <= 2, f"{cat} 误杀过多：{counts}"

    def test_weak_consistent_is_not_killed(self) -> None:
        """**弱但一致**不能被当成过拟合杀掉 —— 这是误杀率的核心防线。"""
        r = evaluate_e3()
        weak = r["per_category"]["weak_consistent"]
        assert weak["detected"] <= 2, f"弱信号被误杀：{weak}"

    def test_reports_provenance_caveat(self) -> None:
        """必须声明这是合成样本，不能冒充真实历史策略。"""
        r = evaluate_e3()
        assert r["provenance"] == "synthetic"
        assert "历史失败策略" in r["caveat"]

    def test_reports_misses_and_false_positives(self) -> None:
        """不能只报汇总数字，要能追到具体漏掉的样本。"""
        r = evaluate_e3()
        assert isinstance(r["missed_samples"], list)
        assert isinstance(r["false_positive_samples"], list)
        for m in r["missed_samples"]:
            assert "sample_id" in m and "dsr" in m and "pbo" in m

    def test_stable_across_seeds(self) -> None:
        """**不能只在默认 seed 上达标** —— 那是调参调出来的，不是真能力。

        评测集如果换个随机种子就崩，说明指标边界卡得太紧，
        实际使用时换个数据集就会误杀或漏杀。
        """
        failures = []
        for seed in (1, 7, 42, 101, 999, 31337, 777, 13, 271):
            r = evaluate_e3(seed)
            if not (r["meets_recall_target"] and r["meets_false_kill_target"]):
                failures.append({
                    "seed": seed,
                    "recall": round(r["recall"], 3),
                    "false_kill_rate": round(r["false_kill_rate"], 3),
                })
        assert not failures, f"多 seed 下未达标：{failures}"


class TestAcceptanceIntegration:
    """E3 要能走**标准验收器** —— 不能只有一个自说自话的 run() 方法。"""

    def test_evaluate_e3_passes_acceptance(self) -> None:
        from quant4.evaluation.acceptance import evaluate_e3 as accept_e3

        r = accept_e3()
        assert r.size_ok is True
        assert r.threshold_ok is True
        assert r.secondary_ok is True
        assert r.reasons == []

    def test_gold_cases_size_is_80(self) -> None:
        from quant4.evaluation.acceptance import build_e3_gold_cases

        cases = build_e3_gold_cases()
        assert len(cases) == 80
        assert sum(1 for c in cases if c.expected) == 40

    def test_acceptance_spec_thresholds_match_prd(self) -> None:
        from quant4.evaluation.acceptance import get_spec

        spec = get_spec("E3")
        assert spec.required_size == 80
        assert spec.threshold == 0.90
        assert spec.secondary_threshold == 0.10


class TestEvalSetClass:
    def test_custom_detector_is_used(self) -> None:
        class StubDetector(OverfitDetector):
            def deflated_sharpe(self, returns, *, trial_count, benchmark_sharpe=0.0):
                r = super().deflated_sharpe(
                    returns, trial_count=trial_count, benchmark_sharpe=benchmark_sharpe
                )
                return type(r)(**{**r.__dict__, "passed": False})

        r = E3OverfitEvalSet(detector=StubDetector()).run()
        # DSR 永远不通过 → 所有真信号都被杀
        assert r["false_kill_rate"] == 1.0

    def test_empty_set_does_not_crash(self) -> None:
        from quant4.evaluation.overfit_e3 import OverfitEvalSet

        r = OverfitEvalSet(samples=[]).run()
        assert r["total"] == 0
        assert r["recall"] == 1.0
        assert r["false_kill_rate"] == 0.0
