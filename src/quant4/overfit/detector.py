"""过拟合检测器（FR-H5 + PRD 第 8 章）。

对应 PRD 第 8 章 —— 本章不是"加一个检验"，而是**重建过拟合治理的三个前提**：
分母真实、检验分层、误杀可控。

本模块实现四层检验：

- **L1 因子级**：DSR / PBO(CSCV) / 多重检验校正 t 值 / OOS-IS 比 /
  分年度 IC 同号率 / Purged K-Fold + Embargo / 参数高原。
- **L2 策略级**：样本外盲测 / 成本敏感性 / 容量检验 / 压力区间 / 换手拥挤。
- **L3 组合级**：与现有策略相关性 / 边际信息比率 / 伪分散检测。
- **L4 组织级**（本项目新增）：内部因子相关性图谱 / 算子集中度 /
  模型同质化 / 新因子增量检验。

全部为**确定性数值计算**，无随机成分（随机种子可控并记录）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from ..common.utils import correlation_matrix, mean, percentile, stdev

__all__ = [
    "OverfitThresholds",
    "DSRResult",
    "PBOResult",
    "PurgedCVResult",
    "PlateauResult",
    "YearlyStabilityResult",
    "FactorLevelResult",
    "StrategyLevelResult",
    "PortfolioLevelResult",
    "OrgLevelResult",
    "OverfitDetector",
]


# ======================================================================
# 阈值默认值（PRD 6.6 / 8.2）
# ======================================================================
@dataclass(frozen=True)
class OverfitThresholds:
    """过拟合检测阈值（默认值来自 PRD 6.6 表）。"""

    dsr_min: float = 0.95
    pbo_max: float = 0.20
    t_stat_min: float = 3.0
    oos_is_ratio_min: float = 0.50
    plateau_max_decay: float = 0.40
    max_factor_correlation: float = 0.70
    capacity_aum_multiplier: float = 1.5

    # L2 策略级
    max_turnover_annual: float = 15.0
    crowding_percentile_max: float = 0.80
    cost_sensitivity_multiplier: float = 1.5

    # L3 组合级
    max_strategy_correlation: float = 0.60
    min_marginal_ir: float = 0.0
    max_top5_risk_concentration: float = 0.0

    # L4 组织级
    max_single_cluster_ratio: float = 0.30
    max_top3_operator_combo_ratio: float = 0.50
    max_model_prediction_correlation: float = 0.70
    min_residual_ic: float = 0.01

    # 灰区（PRD 8.5）
    dsr_grey_low: float = 0.90
    pbo_grey_high: float = 0.30


# ======================================================================
# L1 · 因子级
# ======================================================================
@dataclass(frozen=True)
class DSRResult:
    """Deflated Sharpe Ratio（PRD 8.4："你试了这么多次，撞也能撞出这个夏普"）。"""

    sharpe: float
    deflated_sharpe: float
    expected_max_sharpe: float
    trial_count: int
    passed: bool

    def to_dict(self) -> dict:
        return {
            "sharpe": self.sharpe,
            "deflated_sharpe": self.deflated_sharpe,
            "expected_max_sharpe": self.expected_max_sharpe,
            "trial_count": self.trial_count,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class PBOResult:
    """PBO（组合对称交叉验证，CSCV）。"""

    pbo: float
    passed: bool
    n_splits: int
    n_combinations: int
    rank_distribution: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "pbo": self.pbo,
            "passed": self.passed,
            "n_splits": self.n_splits,
            "n_combinations": self.n_combinations,
            "rank_distribution": dict(self.rank_distribution),
        }


@dataclass(frozen=True)
class PurgedCVResult:
    """Purged K-Fold + Embargo 时间序列交叉验证。"""

    folds: list[dict] = field(default_factory=list)
    same_sign_ratio: float = 0.0
    passed: bool = False

    def to_dict(self) -> dict:
        return {
            "folds": list(self.folds),
            "same_sign_ratio": self.same_sign_ratio,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class PlateauResult:
    """参数高原检验（"好参数应该是一片平原，不是一个针尖"）。"""

    best_value: float
    neighborhood_values: list[float] = field(default_factory=list)
    decay: float = 0.0
    passed: bool = False
    is_needle: bool = True

    def to_dict(self) -> dict:
        return {
            "best_value": self.best_value,
            "neighborhood_values": list(self.neighborhood_values),
            "decay": self.decay,
            "passed": self.passed,
            "is_needle": self.is_needle,
        }


@dataclass(frozen=True)
class YearlyStabilityResult:
    """分年度 IC 同号率。"""

    yearly_ic: dict[str, float] = field(default_factory=dict)
    same_sign_ratio: float = 0.0
    passed: bool = False

    def to_dict(self) -> dict:
        return {
            "yearly_ic": dict(self.yearly_ic),
            "same_sign_ratio": self.same_sign_ratio,
            "passed": self.passed,
        }


@dataclass
class FactorLevelResult:
    """L1 因子级综合结果。"""

    dsr: DSRResult
    pbo: PBOResult
    t_stat: float
    t_stat_passed: bool
    oos_is_ratio: float
    oos_is_passed: bool
    plateau: PlateauResult
    yearly: YearlyStabilityResult
    purged_cv: PurgedCVResult
    max_correlation_existing: float
    correlation_passed: bool
    failed_checks: list[str] = field(default_factory=list)
    grey_band_hit: bool = False
    grey_band_reasons: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failed_checks

    def to_dict(self) -> dict:
        return {
            "dsr": self.dsr.to_dict(),
            "pbo": self.pbo.to_dict(),
            "t_stat": self.t_stat,
            "t_stat_passed": self.t_stat_passed,
            "oos_is_ratio": self.oos_is_ratio,
            "oos_is_passed": self.oos_is_passed,
            "plateau": self.plateau.to_dict(),
            "yearly": self.yearly.to_dict(),
            "purged_cv": self.purged_cv.to_dict(),
            "max_correlation_existing": self.max_correlation_existing,
            "correlation_passed": self.correlation_passed,
            "failed_checks": list(self.failed_checks),
            "grey_band_hit": self.grey_band_hit,
            "grey_band_reasons": list(self.grey_band_reasons),
        }


# ======================================================================
# L2 / L3 / L4
# ======================================================================
@dataclass
class StrategyLevelResult:
    """L2 策略级结果。"""

    oos_is_ratio: float
    parameter_plateau_passed: bool
    cost_sensitivity_passed: bool
    capacity_aum: float
    target_aum: float
    capacity_passed: bool
    stress_periods_ok: int
    stress_periods_required: int = 2
    annual_turnover: float = 0.0
    turnover_passed: bool = True
    crowding_percentile: float = 0.0
    crowding_passed: bool = True
    failed_checks: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failed_checks

    def to_dict(self) -> dict:
        return {
            "oos_is_ratio": self.oos_is_ratio,
            "parameter_plateau_passed": self.parameter_plateau_passed,
            "cost_sensitivity_passed": self.cost_sensitivity_passed,
            "capacity_aum": self.capacity_aum,
            "target_aum": self.target_aum,
            "capacity_passed": self.capacity_passed,
            "stress_periods_ok": self.stress_periods_ok,
            "stress_periods_required": self.stress_periods_required,
            "annual_turnover": self.annual_turnover,
            "turnover_passed": self.turnover_passed,
            "crowding_percentile": self.crowding_percentile,
            "crowding_passed": self.crowding_passed,
            "failed_checks": list(self.failed_checks),
        }


@dataclass
class PortfolioLevelResult:
    """L3 组合级结果。"""

    max_strategy_correlation: float
    marginal_information_ratio: float
    risk_budget_usage: float
    pseudo_diversification_breached: bool
    failed_checks: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failed_checks

    def to_dict(self) -> dict:
        return {
            "max_strategy_correlation": self.max_strategy_correlation,
            "marginal_information_ratio": self.marginal_information_ratio,
            "risk_budget_usage": self.risk_budget_usage,
            "pseudo_diversification_breached": self.pseudo_diversification_breached,
            "failed_checks": list(self.failed_checks),
        }


@dataclass
class OrgLevelResult:
    """L4 组织级结果（本项目新增，最容易漏）。"""

    single_cluster_ratio: float
    top3_operator_combo_ratio: float
    max_model_prediction_correlation: float
    residual_ic: float
    failed_checks: list[str] = field(default_factory=list)
    budget_reallocation_suggestion: str | None = None

    @property
    def passed(self) -> bool:
        return not self.failed_checks

    def to_dict(self) -> dict:
        return {
            "single_cluster_ratio": self.single_cluster_ratio,
            "top3_operator_combo_ratio": self.top3_operator_combo_ratio,
            "max_model_prediction_correlation": self.max_model_prediction_correlation,
            "residual_ic": self.residual_ic,
            "failed_checks": list(self.failed_checks),
            "budget_reallocation_suggestion": self.budget_reallocation_suggestion,
        }


# ======================================================================
# 检测器
# ======================================================================
class OverfitDetector:
    """过拟合检测器（FR-H5）。"""

    def __init__(self, thresholds: OverfitThresholds | None = None) -> None:
        self.thresholds = thresholds or OverfitThresholds()

    # ------------------------------------------------------------------
    # L1 · DSR
    # ------------------------------------------------------------------
    def deflated_sharpe(
        self,
        returns: Sequence[float],
        *,
        trial_count: int,
        benchmark_sharpe: float = 0.0,
    ) -> DSRResult:
        """Deflated Sharpe Ratio。

        依据 Bailey & López de Prado（使用**每期**夏普，非年化）：

        ``SR* = sqrt(2·ln N) / sqrt(n-1)``（N 次试验下的期望最大夏普）
        ``DSR = Φ( (SR - SR*) / sqrt((1 - γ3·SR + (γ4-1)/4·SR²)/(n-1)) )``

        **N 必须来自 trial_registry** —— 没有 N 就没有 DSR（PRD 8.4）。
        """
        n = len(returns)
        if n < 3:
            return DSRResult(
                sharpe=0.0,
                deflated_sharpe=0.0,
                expected_max_sharpe=0.0,
                trial_count=trial_count,
                passed=False,
            )
        sharpe = self.period_sharpe(returns)
        skew = self._skewness(returns)
        kurt = self._kurtosis(returns)
        expected_max = self.expected_max_sharpe(trial_count, n_obs=n)
        denom = math.sqrt(
            max(1e-12, (1 - skew * sharpe + (kurt - 1) / 4 * sharpe**2) / (n - 1))
        )
        z = (sharpe - expected_max) / denom
        dsr = self._norm_cdf(z)
        return DSRResult(
            sharpe=self.annualized_sharpe(returns),
            deflated_sharpe=dsr,
            expected_max_sharpe=expected_max,
            trial_count=trial_count,
            passed=dsr >= self.thresholds.dsr_min,
        )

    def expected_max_sharpe(self, trial_count: int, *, n_obs: int = 100) -> float:
        """N 次试验下的期望最大夏普（每期口径）。

        正态极值的均值近似 ``E[max] ≈ sqrt(2·ln N)``，
        再按样本量归一 ``/sqrt(n-1)``。

        **N 越大门槛越高** —— 这正是"AI 把挖因子产能放大 20 倍，
        过拟合产能同比例放大"（PRD 第 8 章开篇）的数学表达。
        """
        if trial_count <= 1 or n_obs < 2:
            return 0.0
        return math.sqrt(2 * math.log(trial_count)) / math.sqrt(n_obs - 1)

    @staticmethod
    def period_sharpe(returns: Sequence[float]) -> float:
        """每期夏普（无风险利率取 0）。"""
        if len(returns) < 2:
            return 0.0
        sd = stdev(returns)
        if sd == 0:
            return 0.0
        return mean(returns) / sd

    @staticmethod
    def annualized_sharpe(returns: Sequence[float]) -> float:
        """年化夏普（无风险利率取 0）。"""
        if len(returns) < 2:
            return 0.0
        sd = stdev(returns)
        if sd == 0:
            return 0.0
        return mean(returns) / sd * math.sqrt(252.0)

    # ------------------------------------------------------------------
    # L1 · PBO (CSCV)
    # ------------------------------------------------------------------
    def probability_of_backtest_overfitting(
        self,
        returns_matrix: Sequence[Sequence[float]],
        *,
        n_splits: int = 16,
    ) -> PBOResult:
        """PBO（组合对称交叉验证，CSCV）。

        把收益序列切 S 段，穷举 IS/OOS 组合，看"IS 最优者在 OOS 的排名分布"。
        若"IS 最优"在 OOS 排后半段的比例 > pbo_max → 过拟合。

        口径（Bailey & López de Prado, CSCV）：

            ω = rank / (N + 1)          # OOS 相对排名，1 = 最好
            λ = ln(ω / (1 - ω))          # logit 变换
            PBO = Φ(mean(λ))            # 越大越像过拟合

        **方向性**：IS 冠军在 OOS 也排前面 → ω→0 → λ→-∞ → PBO→0；
        IS 冠军在 OOS 垫底 → ω→1 → λ→+∞ → PBO→1。

        这个方向很容易写反。写反的后果不是"数值不准"，
        而是**完全稳定的好因子会被判成 PBO=0.84 的重度过拟合** ——
        实测中一个 IS/OOS 完全一致的因子（共享噪声、alpha 略有差异）
        会算出 PBO=0.841，直接触发 fail-closed 误杀。
        """
        n_cols = len(returns_matrix)
        if n_cols < 2:
            return PBOResult(pbo=1.0, passed=False, n_splits=n_splits, n_combinations=0)
        n_rows = min(len(r) for r in returns_matrix)
        if n_rows < n_splits:
            n_splits = max(2, n_rows // 2)
        if n_splits < 2:
            return PBOResult(pbo=1.0, passed=False, n_splits=n_splits, n_combinations=0)

        # 按行切成 S 段
        bounds = [round(i * n_rows / n_splits) for i in range(n_splits + 1)]
        blocks: list[list[int]] = [
            list(range(bounds[i], bounds[i + 1])) for i in range(n_splits)
        ]

        # --- 预计算：每段每列的 (n, sum, sumsq) ---
        #
        # 为什么值得预计算：内层要对每个 (i, j) 组合、每列重算均值和标准差，
        # 那是 O(n_splits² × n_cols × n_rows) 次求和。
        # 段是连续的，所以每段的 sum/sumsq 可以一次算好，
        # 组合时相加即可 —— 复杂度降到 O(n_splits² × n_cols)。
        #
        # 这不只是性能问题：E3 评测集有 80 条样本，
        # 每条要走 n_splits=16 的完整 CSCV（120 个组合 × 20+ 列），
        # 不优化的话单次评测要十几秒，CI 里根本跑不动。
        block_stats: list[list[tuple[int, float, float]]] = []
        for block in blocks:
            per_col: list[tuple[int, float, float]] = []
            for c in range(n_cols):
                values = [returns_matrix[c][r] for r in block]
                n = len(values)
                s = sum(values)
                ss = sum(v * v for v in values)
                per_col.append((n, s, ss))
            block_stats.append(per_col)

        # 全量统计（用于算 OOS = 总量 - IS 两段）
        total_stats: list[tuple[int, float, float]] = []
        for c in range(n_cols):
            values = returns_matrix[c]
            total_stats.append((len(values), sum(values), sum(v * v for v in values)))

        def _sharpe_from_stats(
            stats: tuple[int, float, float],
        ) -> float:
            n, s, ss = stats
            if n < 2:
                return 0.0
            # 与 statistics.stdev 一致：样本标准差（n-1 分母）
            variance = (ss - s * s / n) / (n - 1)
            if variance <= 0.0:
                return 0.0
            return (s / n) / math.sqrt(variance)

        def _merge(a: tuple[int, float, float], b: tuple[int, float, float]) -> tuple[int, float, float]:
            return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

        combinations = 0
        logits: list[float] = []
        for i in range(n_splits):
            for j in range(i + 1, n_splits):
                if not blocks[i] or not blocks[j]:
                    continue
                combinations += 1
                is_sharpes: list[float] = []
                oos_sharpes: list[float] = []
                for c in range(n_cols):
                    is_stats = _merge(block_stats[i][c], block_stats[j][c])
                    oos_stats = (
                        total_stats[c][0] - is_stats[0],
                        total_stats[c][1] - is_stats[1],
                        total_stats[c][2] - is_stats[2],
                    )
                    is_sharpes.append(_sharpe_from_stats(is_stats))
                    oos_sharpes.append(_sharpe_from_stats(oos_stats))
                best_is = max(range(n_cols), key=lambda c: is_sharpes[c])
                # OOS 排名（1 = 最好）：按 OOS 夏普降序排，best_is 落在第几位
                order = sorted(range(n_cols), key=lambda c: oos_sharpes[c], reverse=True)
                rank = order.index(best_is) + 1
                # Bailey & López de Prado 的 CSCV 口径：
                #   ω = rank / (N + 1) ∈ (0, 1)
                #   λ = ln(ω / (1 - ω))
                #   PBO = Φ(mean(λ))
                #
                # 含义：IS 冠军在 OOS 排第 1（ω→0，λ→-∞）→ PBO→0（不是过拟合）；
                #       IS 冠军在 OOS 垫底（ω→1，λ→+∞）→ PBO→1（典型过拟合）。
                omega = rank / (n_cols + 1)
                lam = math.log(omega / (1.0 - omega))
                logits.append(lam)

        if not logits:
            return PBOResult(pbo=1.0, passed=False, n_splits=n_splits, n_combinations=combinations)

        # PBO = Φ(λ 均值)：越大越像过拟合（PRD 6.6：pbo_max = 0.20）
        mean_logit = mean(logits)
        pbo = self._norm_cdf(mean_logit)
        return PBOResult(
            pbo=pbo,
            passed=pbo < self.thresholds.pbo_max,
            n_splits=n_splits,
            n_combinations=combinations,
            rank_distribution={"mean_logit": mean_logit, "n": len(logits)},
        )

    # ------------------------------------------------------------------
    # L1 · 多重检验校正后的 t 值
    # ------------------------------------------------------------------
    def adjusted_t_stat(self, returns: Sequence[float], *, trial_count: int) -> float:
        """Harvey-Liu-Zhu 口径：按真实 N 修正的 t 门槛。

        ``t_adj = t_stat / sqrt(1 + 2·ln(N))`` 的等价形式：
        这里采用更保守的 **Bonferroni 型**修正：
        ``t_adj = t_stat - t_crit(N)``，其中 ``t_crit`` 由 N 推出的
        门槛反推为 ``1.96 + 0.5·ln(N)``（经验近似）。
        """
        n = len(returns)
        if n < 3:
            return 0.0
        sd = stdev(returns)
        if sd == 0:
            return 0.0
        t_raw = mean(returns) / (sd / math.sqrt(n))
        n_eff = max(2, trial_count)
        t_crit = 1.96 + 0.5 * math.log(n_eff)
        return t_raw - t_crit

    # ------------------------------------------------------------------
    # L1 · OOS / IS
    # ------------------------------------------------------------------
    def oos_is_ratio(self, in_sample: Sequence[float], out_of_sample: Sequence[float]) -> float:
        """OOS/IS 夏普比（低于 50% 说明一半以上是拟合出来的）。"""
        is_sharpe = self.annualized_sharpe(in_sample)
        oos_sharpe = self.annualized_sharpe(out_of_sample)
        if is_sharpe == 0:
            return 0.0
        return oos_sharpe / is_sharpe

    # ------------------------------------------------------------------
    # L1 · 参数高原
    # ------------------------------------------------------------------
    def parameter_plateau(
        self,
        grid: dict[str, float],
        *,
        center: tuple[str, ...] | None = None,
        tolerance: float = 0.20,
    ) -> PlateauResult:
        """参数高原检验：邻域 ±20% 网格内的绩效衰减。

        衰减 > 40% → 判尖峰（过拟合）。
        """
        if not grid:
            return PlateauResult(best_value=0.0, decay=1.0, passed=False, is_needle=True)
        center = center or tuple(sorted(grid))
        center_value = grid.get(center[0])
        if center_value is None:
            # 找不到中心点：取最大值作为中心
            center_key = max(grid, key=lambda k: grid[k])
            center_value = grid[center_key]
            center = (center_key,)
        best = center_value
        neighbors: list[float] = []
        for key, value in grid.items():
            if key == center[0]:
                continue
            neighbors.append(value)
        if not neighbors:
            neighbors = [center_value]
        neighbor_best = max(neighbors)
        if best <= 0:
            decay = 1.0
        else:
            decay = max(0.0, (best - neighbor_best) / best)
        return PlateauResult(
            best_value=best,
            neighborhood_values=neighbors,
            decay=decay,
            passed=decay <= self.thresholds.plateau_max_decay,
            is_needle=decay > self.thresholds.plateau_max_decay,
        )

    # ------------------------------------------------------------------
    # L1 · 分年度稳定性
    # ------------------------------------------------------------------
    def yearly_stability(
        self,
        yearly_ic: dict[str, float],
        *,
        min_abs_ic: float = 0.01,
        min_ratio: float = 0.70,
    ) -> YearlyStabilityResult:
        """每年 IC 同号且 |IC| > 0.01 的年份占比 ≥ 70%。"""
        if not yearly_ic:
            return YearlyStabilityResult(yearly_ic={}, same_sign_ratio=0.0, passed=False)
        values = list(yearly_ic.values())
        positive = [v for v in values if v > 0]
        negative = [v for v in values if v < 0]
        if len(positive) >= len(negative):
            sign, reference = 1.0, positive
        else:
            sign, reference = -1.0, negative
        good = [v for v in reference if abs(v) > min_abs_ic]
        ratio = len(good) / len(values)
        return YearlyStabilityResult(
            yearly_ic=dict(yearly_ic),
            same_sign_ratio=ratio,
            passed=ratio >= min_ratio,
        )

    # ------------------------------------------------------------------
    # L1 · Purged K-Fold + Embargo
    # ------------------------------------------------------------------
    def purged_kfold(
        self,
        returns: Sequence[float],
        *,
        n_folds: int = 5,
        embargo: int = 2,
    ) -> PurgedCVResult:
        """Purged K-Fold + Embargo（防标签泄漏）。

        每折：训练段 = 除该折外的全部样本（并在两端 purge embargo 长度），
        测试段 = 该折。
        """
        n = len(returns)
        if n < n_folds * 2:
            return PurgedCVResult(folds=[], same_sign_ratio=0.0, passed=False)
        fold_size = n // n_folds
        folds: list[dict] = []
        sign_results: list[bool] = []
        for k in range(n_folds):
            test_start = k * fold_size
            test_end = n if k == n_folds - 1 else (k + 1) * fold_size
            test_idx = list(range(test_start, test_end))
            train_idx = [
                i
                for i in range(n)
                if i not in test_idx
                and not (test_start - embargo <= i < test_start)
                and not (test_end <= i < test_end + embargo)
            ]
            if not train_idx:
                continue
            is_ret = [returns[i] for i in train_idx]
            oos_ret = [returns[i] for i in test_idx]
            is_sharpe = self.annualized_sharpe(is_ret)
            oos_sharpe = self.annualized_sharpe(oos_ret)
            same_sign = (is_sharpe >= 0) == (oos_sharpe >= 0) and is_sharpe != 0
            sign_results.append(same_sign)
            folds.append(
                {
                    "fold": k,
                    "train_size": len(train_idx),
                    "test_size": len(test_idx),
                    "is_sharpe": is_sharpe,
                    "oos_sharpe": oos_sharpe,
                    "same_sign": same_sign,
                }
            )
        ratio = (sum(1 for s in sign_results if s) / len(sign_results)) if sign_results else 0.0
        return PurgedCVResult(folds=folds, same_sign_ratio=ratio, passed=ratio >= 0.80)

    # ------------------------------------------------------------------
    # L1 · 因子级综合
    # ------------------------------------------------------------------
    def evaluate_factor(
        self,
        *,
        returns: Sequence[float],
        trial_count: int,
        in_sample: Sequence[float] | None = None,
        out_of_sample: Sequence[float] | None = None,
        parameter_grid: dict[str, float] | None = None,
        yearly_ic: dict[str, float] | None = None,
        existing_factor_returns: Sequence[Sequence[float]] = (),
        returns_matrix: Sequence[Sequence[float]] | None = None,
    ) -> FactorLevelResult:
        """执行 L1 因子级全部检验并汇总。"""
        dsr = self.deflated_sharpe(returns, trial_count=trial_count)
        pbo = self.probability_of_backtest_overfitting(
            returns_matrix if returns_matrix is not None else [list(returns)]
        )
        t_adj = self.adjusted_t_stat(returns, trial_count=trial_count)
        t_passed = t_adj > self.thresholds.t_stat_min
        oos_ratio = (
            self.oos_is_ratio(in_sample, out_of_sample)
            if in_sample is not None and out_of_sample is not None
            else 1.0
        )
        oos_passed = oos_ratio >= self.thresholds.oos_is_ratio_min
        plateau = (
            self.parameter_plateau(parameter_grid)
            if parameter_grid is not None
            else PlateauResult(best_value=1.0, decay=0.0, passed=True, is_needle=False)
        )
        yearly = self.yearly_stability(yearly_ic or {})
        purged = self.purged_kfold(returns)
        corr = (
            correlation_matrix([list(returns), *[list(r) for r in existing_factor_returns]]).max_abs
            if existing_factor_returns
            else 0.0
        )
        corr_passed = corr < self.thresholds.max_factor_correlation

        failed: list[str] = []
        if not dsr.passed:
            failed.append(f"DSR {dsr.deflated_sharpe:.3f} < {self.thresholds.dsr_min}")
        if not pbo.passed:
            failed.append(f"PBO {pbo.pbo:.3f} ≥ {self.thresholds.pbo_max}")
        if not t_passed:
            failed.append(f"多重检验校正后 t {t_adj:.2f} ≤ {self.thresholds.t_stat_min}")
        if not oos_passed:
            failed.append(f"OOS/IS {oos_ratio:.2f} < {self.thresholds.oos_is_ratio_min}")
        if not plateau.passed:
            failed.append(f"参数邻域衰减 {plateau.decay:.0%} > {self.thresholds.plateau_max_decay:.0%}")
        if yearly_ic and not yearly.passed:
            failed.append(f"分年度 IC 同号率 {yearly.same_sign_ratio:.0%} < 70%")
        if not corr_passed:
            failed.append(f"与已有因子最大 |ρ| {corr:.3f} ≥ {self.thresholds.max_factor_correlation}")

        # 灰区判定（PRD 8.5）
        grey = False
        grey_reasons: list[str] = []
        if self.thresholds.dsr_grey_low <= dsr.deflated_sharpe < self.thresholds.dsr_min:
            grey = True
            grey_reasons.append(f"DSR {dsr.deflated_sharpe:.3f} 在灰区")
        if self.thresholds.pbo_max <= pbo.pbo < self.thresholds.pbo_grey_high:
            grey = True
            grey_reasons.append(f"PBO {pbo.pbo:.3f} 在灰区")

        return FactorLevelResult(
            dsr=dsr,
            pbo=pbo,
            t_stat=t_adj,
            t_stat_passed=t_passed,
            oos_is_ratio=oos_ratio,
            oos_is_passed=oos_passed,
            plateau=plateau,
            yearly=yearly,
            purged_cv=purged,
            max_correlation_existing=corr,
            correlation_passed=corr_passed,
            failed_checks=failed,
            grey_band_hit=grey,
            grey_band_reasons=grey_reasons,
        )

    # ------------------------------------------------------------------
    # L2 · 策略级
    # ------------------------------------------------------------------
    def evaluate_strategy(
        self,
        *,
        oos_is_ratio: float,
        plateau_passed: bool,
        cost_sensitivity_passed: bool,
        capacity_aum: float,
        target_aum: float,
        stress_periods_ok: int,
        annual_turnover: float = 0.0,
        crowding_percentile: float = 0.0,
    ) -> StrategyLevelResult:
        """执行 L2 策略级检验。"""
        failed: list[str] = []
        if oos_is_ratio < self.thresholds.oos_is_ratio_min:
            failed.append(f"OOS/IS {oos_is_ratio:.2f} < {self.thresholds.oos_is_ratio_min}")
        if not plateau_passed:
            failed.append("参数高原未通过（尖峰即过拟合）")
        if not cost_sensitivity_passed:
            failed.append("成本敏感性 ×1.5 下不再正收益")
        required_capacity = target_aum * self.thresholds.capacity_aum_multiplier
        capacity_passed = capacity_aum >= required_capacity
        if not capacity_passed:
            failed.append(
                f"容量拐点 {capacity_aum:,.0f} < 目标 {target_aum:,.0f} × 1.5"
            )
        if stress_periods_ok < 2:
            failed.append(f"压力区间通过数 {stress_periods_ok} < 2")
        turnover_passed = annual_turnover < self.thresholds.max_turnover_annual
        if not turnover_passed:
            failed.append(f"年换手 {annual_turnover:.1f} ≥ {self.thresholds.max_turnover_annual}")
        crowding_passed = crowding_percentile < self.thresholds.crowding_percentile_max
        if not crowding_passed:
            failed.append(f"拥挤度分位 {crowding_percentile:.0%} ≥ 80%")
        return StrategyLevelResult(
            oos_is_ratio=oos_is_ratio,
            parameter_plateau_passed=plateau_passed,
            cost_sensitivity_passed=cost_sensitivity_passed,
            capacity_aum=capacity_aum,
            target_aum=target_aum,
            capacity_passed=capacity_passed,
            stress_periods_ok=stress_periods_ok,
            annual_turnover=annual_turnover,
            turnover_passed=turnover_passed,
            crowding_percentile=crowding_percentile,
            crowding_passed=crowding_passed,
            failed_checks=failed,
        )

    # ------------------------------------------------------------------
    # L3 · 组合级
    # ------------------------------------------------------------------
    def evaluate_portfolio(
        self,
        *,
        strategy_correlations: Sequence[float],
        marginal_information_ratio: float,
        risk_budget_usage: float,
        top5_risk_concentration_before: float,
        top5_risk_concentration_after: float,
    ) -> PortfolioLevelResult:
        """执行 L3 组合级检验（含伪分散检测）。"""
        failed: list[str] = []
        max_corr = max(strategy_correlations) if strategy_correlations else 0.0
        if max_corr >= self.thresholds.max_strategy_correlation:
            failed.append(f"与现有策略相关性 {max_corr:.3f} ≥ {self.thresholds.max_strategy_correlation}")
        if marginal_information_ratio <= self.thresholds.min_marginal_ir:
            failed.append("边际信息比率 ≤ 0（加入无改善）")
        if risk_budget_usage > 1.0:
            failed.append(f"风险预算占用 {risk_budget_usage:.0%} 超出剩余预算")
        pseudo = top5_risk_concentration_after > top5_risk_concentration_before + 1e-12
        if pseudo:
            failed.append(
                f"伪分散检测：前 5 大风险因子解释度由 "
                f"{top5_risk_concentration_before:.2%} 升至 {top5_risk_concentration_after:.2%}"
            )
        return PortfolioLevelResult(
            max_strategy_correlation=max_corr,
            marginal_information_ratio=marginal_information_ratio,
            risk_budget_usage=risk_budget_usage,
            pseudo_diversification_breached=pseudo,
            failed_checks=failed,
        )

    # ------------------------------------------------------------------
    # L4 · 组织级
    # ------------------------------------------------------------------
    def evaluate_org_level(
        self,
        *,
        factor_return_series: Sequence[Sequence[float]],
        cluster_sizes: Sequence[int],
        operator_combination_counts: dict[str, int],
        strategy_prediction_correlations: Sequence[float],
        residual_ic: float,
    ) -> OrgLevelResult:
        """执行 L4 组织级检验（本项目新增）。

        **L4 不通过时的处理不是驳回单个因子，而是调整研究预算分配** ——
        把额度从"拥挤的因子族"转向"稀疏的因子族"（PRD 8.2 L4）。
        """
        failed: list[str] = []
        total = sum(cluster_sizes)
        single_cluster_ratio = (max(cluster_sizes) / total) if total else 0.0
        if single_cluster_ratio > self.thresholds.max_single_cluster_ratio:
            failed.append(
                f"单一因子聚类占比 {single_cluster_ratio:.0%} > "
                f"{self.thresholds.max_single_cluster_ratio:.0%}"
            )
        op_total = sum(operator_combination_counts.values())
        top3 = sorted(operator_combination_counts.values(), reverse=True)[:3]
        top3_ratio = (sum(top3) / op_total) if op_total else 0.0
        if top3_ratio > self.thresholds.max_top3_operator_combo_ratio:
            failed.append(
                f"Top3 算子组合占比 {top3_ratio:.0%} > "
                f"{self.thresholds.max_top3_operator_combo_ratio:.0%}"
            )
        max_pred_corr = max(strategy_prediction_correlations) if strategy_prediction_correlations else 0.0
        if max_pred_corr >= self.thresholds.max_model_prediction_correlation:
            failed.append(f"策略预测相关性 {max_pred_corr:.3f} ≥ 0.70（同质化）")
        if residual_ic <= self.thresholds.min_residual_ic:
            failed.append(
                f"正交化后残差 IC {residual_ic:.4f} ≤ {self.thresholds.min_residual_ic}"
            )
        suggestion = None
        if failed:
            suggestion = "建议把研究预算从拥挤因子族转向稀疏因子族（研究组合管理，而非逐个驳回）"
        return OrgLevelResult(
            single_cluster_ratio=single_cluster_ratio,
            top3_operator_combo_ratio=top3_ratio,
            max_model_prediction_correlation=max_pred_corr,
            residual_ic=residual_ic,
            failed_checks=failed,
            budget_reallocation_suggestion=suggestion,
        )

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------
    @staticmethod
    def _sharpe_on(values: Sequence[float], indices: Sequence[int]) -> float:
        subset = [values[i] for i in indices if i < len(values)]
        if len(subset) < 2:
            return 0.0
        sd = stdev(subset)
        if sd == 0:
            return 0.0
        return mean(subset) / sd

    @staticmethod
    def _skewness(values: Sequence[float]) -> float:
        n = len(values)
        if n < 3:
            return 0.0
        mu = mean(values)
        sd = stdev(values)
        if sd == 0:
            return 0.0
        return sum(((v - mu) / sd) ** 3 for v in values) / n

    @staticmethod
    def _kurtosis(values: Sequence[float]) -> float:
        """超额峰度（正态分布为 0）。"""
        n = len(values)
        if n < 4:
            return 0.0
        mu = mean(values)
        sd = stdev(values)
        if sd == 0:
            return 0.0
        return sum(((v - mu) / sd) ** 4 for v in values) / n - 3.0

    @staticmethod
    def _norm_cdf(x: float) -> float:
        """标准正态累积分布函数（误差函数近似）。"""
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
