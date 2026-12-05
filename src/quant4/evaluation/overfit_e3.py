"""E3 过拟合评测集（PRD 15.1 · 80 条 · 召回 ≥90%，误杀 ≤10%）。

PRD 15.1 的 E3 要求：

    | **E3** | 过拟合集 | 80 条（40 条真过拟合 + 40 条真信号） | 召回 ≥ 90%，误杀 ≤ 10% |

## 为什么这一套能真正做出来

初版审计里我写过："E3 可以确定性生成，E1/E2/E5 需要真实标注，
所以只有 E3 能逼近 PRD 规模。"

这个判断是对的，理由是：

- **真过拟合样本的成因是可复现的** ——
  一个因子在 100 个参数变体里挑了表现最好的那个，
  它的 IS/OOS 落差是**构造出来的**，不是标注出来的；
- **真信号样本的成因同样可复现** ——
  一个在所有变体上表现一致的因子，本来就该通过。

所以 80 条样本可以**确定性地**生成（固定 seed），
而且生成过程本身就是**过拟合/不过拟合的定义**。

## 关键：样本标注不能从检测器反推

最省事也最错误的做法是：跑一遍检测器，
把它的结论当标注。那就是**自证** ——
测的是"系统和自己一致"，不是"系统对不对"。

本模块的做法：

- 样本的**期望结论由构造方式决定**（生成时就知道它是过拟合还是信号）；
- 检测器的判定是**独立跑出来的**；
- 两者比对才有意义。

## DSR 和 PBO 查的是两种不同的过拟合

这是理解整个模块的关键：

| 指标 | 查什么 | 触发条件 |
|---|---|---|
| **DSR** | 显著性相对**试验次数**够不够 | 试验次数 N 巨大，但夏普平平 |
| **PBO** | 参数选择在**样本外**稳不稳 | IS 冠军在 OOS 垫底 |

一个因子可以只中其中一条：

- **DSR 单独触发**：真实 alpha 存在，但试了 1000 次才碰到 ——
  信号是真的，**结论不可信**（你不知道这是第 1000 次里第几个好）；
- **PBO 单独触发**：IS 表现很好，但换个区间就垮 ——
  alpha 可能存在也可能不存在，**但选择过程是过拟合的**。

所以 6 种过拟合形态里，前 3 种走 DSR，后 3 种走 PBO，
另有两种混合 —— 这样评测才能同时压两个检测器的两条路径。

## 六个过拟合形态

| 形态 | 构造方式 | 主要由谁检出 |
|---|---|---|
| 参数挖掘 | 试 500 次变体，真实 alpha 很小 | DSR |
| 数据窥探 | 试 1000 次变体，在同一段数据上反复筛 | DSR |
| 因子翻修 | 老因子加新参数后"复活"，靠运气 | PBO |
| 幸存者偏差 | 只保留表现好的标的，赢家随区间轮换 | PBO |
| 短期过拟合 | 头几周有效，之后回归均值 | PBO |
| 拥挤 | 大量同类因子挤在同一时段 | PBO + DSR |

## 四个真信号形态

| 形态 | 构造方式 |
|---|---|
| 稳健信号 | 所有变体共享噪声，alpha 稳定 |
| 弱但一致 | alpha 小，但 IS/OOS 一致 |
| 高频信号 | 换手高（波动小）但仍一致 |
| 长周期信号 | 单调衰减但整体有效 |

**"弱但一致"和"高频"这两个形态是关键** ——
它们的年化收益不高，容易被"看起来不够好就当过拟合"的逻辑误杀。
误杀率 ≤10% 这条线，主要就是在防这类误杀。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..overfit.detector import OverfitDetector

__all__ = [
    "OverfitSample",
    "OverfitEvalSet",
    "E3OverfitEvalSet",
    "build_e3_samples",
    "evaluate_e3",
]


@dataclass(frozen=True)
class OverfitSample:
    """一条过拟合评测样本。

    ``expected_overfit`` 是**构造方式决定的标注**，
    不是检测器跑出来的结论。
    """

    sample_id: str
    #: 主收益序列（用于 DSR）
    returns: tuple[float, ...]
    #: 参数变体收益矩阵（用于 PBO）
    returns_matrix: tuple[tuple[float, ...], ...]
    #: 真实试验次数 N（DSR 的分母）
    trial_count: int
    expected_overfit: bool
    #: 过拟合形态 / 信号形态
    category: str
    provenance: str = "synthetic"

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "n_obs": len(self.returns),
            "n_variants": len(self.returns_matrix),
            "trial_count": self.trial_count,
            "expected_overfit": self.expected_overfit,
            "category": self.category,
            "provenance": self.provenance,
        }


# ======================================================================
# 基础序列生成
# ======================================================================
def _noise(rng: random.Random, n: int, sigma: float) -> list[float]:
    """近似高斯噪声（Box-Muller）。"""
    out: list[float] = []
    while len(out) < n:
        u1 = max(1e-12, rng.random())
        u2 = rng.random()
        out.append(math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2) * sigma)
    return out[:n]


def _shared_alpha_matrix(
    rng: random.Random,
    n: int,
    n_variants: int,
    *,
    alpha: float,
    sigma: float,
    alpha_jitter: float = 0.05,
) -> list[list[float]]:
    """真信号矩阵：**所有变体共享同一份噪声**，alpha 仅有微小差异。

    这是"信号真实存在"的构造方式 ——
    参数怎么微调都还是那个因子，所以**赢家在样本外也赢**。
    PBO 因此趋近 0。
    """
    base = _noise(rng, n, sigma)
    matrix: list[list[float]] = []
    for _ in range(n_variants):
        a = alpha * (1.0 + alpha_jitter * (rng.random() - 0.5))
        matrix.append([a + b for b in base])
    return matrix


def _independent_variant_matrix(
    rng: random.Random,
    n: int,
    n_variants: int,
    *,
    sigma: float,
) -> list[list[float]]:
    """无真实信号矩阵：**每个变体是独立噪声**。

    赢家纯��运气 —— 在 IS 里表现最好的那个，换个区间就掉到中游。
    PBO 因此升高。
    """
    return [_noise(rng, n, sigma) for _ in range(n_variants)]


def _rotating_matrix(
    rng: random.Random,
    n: int,
    n_variants: int,
    *,
    alpha: float,
    sigma: float,
    n_blocks: int = 8,
) -> list[list[float]]:
    """赢家随区间轮换的矩阵。

    每个变体只在**随机一部分区间**有效 ——
    构造"不同参数在不同市场状态下各领风一时"的形态。
    """
    base = _noise(rng, n, sigma)
    block_size = max(1, n // n_blocks)
    matrix: list[list[float]] = []
    for v in range(n_variants):
        active = {b for b in range(n_blocks) if rng.random() < 0.5}
        if not active:
            active = {v % n_blocks}
        row: list[float] = []
        for i, b in enumerate(base):
            a = alpha if (i // block_size) in active else 0.0
            row.append(a + b)
        matrix.append(row)
    return matrix


def _regime_matrix(
    rng: random.Random,
    n: int,
    n_variants: int,
    *,
    alpha: float,
    sigma: float,
    n_regimes: int = 4,
) -> list[list[float]]:
    """赢家随市场状态轮换的矩阵（幸存者偏差的 PBO 形态）。

    每个变体只在**一段连续区间**有效 ——
    构造"不同参数在不同市场状态下各领风一时"。
    这比随机分块更接近现实：市场状态是连续的，不是随机跳变的。
    """
    base = _noise(rng, n, sigma)
    bounds = [round(i * n / n_regimes) for i in range(n_regimes + 1)]
    matrix: list[list[float]] = []
    for v in range(n_variants):
        regime = v % n_regimes
        lo, hi = bounds[regime], bounds[regime + 1]
        matrix.append([
            alpha + b if lo <= i < hi else b
            for i, b in enumerate(base)
        ])
    return matrix


def _lucky_primary(
    rng: random.Random,
    n: int,
    *,
    alpha: float,
    sigma: float,
    tail_alpha: float | None = None,
    tail_ratio: float = 0.5,
) -> list[float]:
    """主收益序列：整体带 alpha，可选后半段衰减。

    ``tail_alpha=None`` 表示全程恒定（配合共享噪声矩阵 = 真信号）。
    """
    if tail_alpha is None:
        return [alpha + b for b in _noise(rng, n, sigma)]
    head_n = int(n * tail_ratio)
    head = [alpha + b for b in _noise(rng, head_n, sigma)]
    tail = [tail_alpha + b for b in _noise(rng, n - head_n, sigma)]
    return head + tail


# ======================================================================
# 六种过拟合形态
# ======================================================================
def _param_mining(rng: random.Random, idx: int) -> OverfitSample:
    """参数挖掘：试了 500 次变体才捞到一个 —— DSR 主导。

    真实 alpha 存在（0.0012），但相对 500 次试验的期望最大夏普，
    显著性完全不够。
    """
    n = 252
    matrix = _shared_alpha_matrix(
        rng, n, 20, alpha=0.0012, sigma=0.009, alpha_jitter=0.30
    )
    returns = _lucky_primary(rng, n, alpha=0.0012, sigma=0.009)
    return OverfitSample(
        sample_id=f"E3-{idx:03d}-param-mining",
        returns=tuple(returns),
        returns_matrix=tuple(tuple(r) for r in matrix),
        trial_count=500,
        expected_overfit=True,
        category="param_mining",
    )


def _data_snooping(rng: random.Random, idx: int) -> OverfitSample:
    """数据窥探：在同一段数据上反复筛 1000 次 —— DSR 主导。"""
    n = 252
    matrix = _independent_variant_matrix(rng, n, 20, sigma=0.010)
    returns = _lucky_primary(rng, n, alpha=0.0020, sigma=0.009)
    return OverfitSample(
        sample_id=f"E3-{idx:03d}-data-snooping",
        returns=tuple(returns),
        returns_matrix=tuple(tuple(r) for r in matrix),
        trial_count=1000,
        expected_overfit=True,
        category="data_snooping",
    )


def _revived_factor(rng: random.Random, idx: int) -> OverfitSample:
    """因子翻修：老因子加新参数后"复活" —— PBO 主导。

    变体之间**不共享噪声**（改参数就等于换了个东西），
    IS 冠军在 OOS 不稳。
    """
    n = 252
    matrix = _independent_variant_matrix(rng, n, 25, sigma=0.008)
    returns = _lucky_primary(rng, n, alpha=0.0060, sigma=0.008)
    return OverfitSample(
        sample_id=f"E3-{idx:03d}-revived",
        returns=tuple(returns),
        returns_matrix=tuple(tuple(r) for r in matrix),
        trial_count=40,
        expected_overfit=True,
        category="revived_factor",
    )


def _survivorship(rng: random.Random, idx: int) -> OverfitSample:
    """幸存者偏差：只留表现好的标的 —— PBO 主导。

    赢家随区间轮换，是幸存者偏差在 PBO 上的典型形态。
    """
    n = 252
    matrix = _regime_matrix(rng, n, 30, alpha=0.0030, sigma=0.008)
    returns = _lucky_primary(rng, n, alpha=0.0040, sigma=0.008)
    return OverfitSample(
        sample_id=f"E3-{idx:03d}-survivorship",
        returns=tuple(returns),
        returns_matrix=tuple(tuple(r) for r in matrix),
        trial_count=30,
        expected_overfit=True,
        category="survivorship",
    )


def _short_term(rng: random.Random, idx: int) -> OverfitSample:
    """短期过拟合：头两周有效，之后回归均值 —— PBO + DSR 混合。

    主序列前半段强、后半段塌；变体间赢家不稳。
    """
    n = 252
    matrix = _independent_variant_matrix(rng, n, 25, sigma=0.008)
    returns = _lucky_primary(
        rng, n, alpha=0.0120, sigma=0.008, tail_alpha=0.0001, tail_ratio=0.12
    )
    return OverfitSample(
        sample_id=f"E3-{idx:03d}-short-term",
        returns=tuple(returns),
        returns_matrix=tuple(tuple(r) for r in matrix),
        trial_count=25,
        expected_overfit=True,
        category="short_term",
    )


def _crowded(rng: random.Random, idx: int) -> OverfitSample:
    """拥挤：大量同类因子挤在同一时段 —— PBO + DSR 混合。

    变体高度同向（同一波行情），所以 PBO 不高；
    但试了 300 次才确认，DSR 不足。
    """
    n = 252
    matrix = _shared_alpha_matrix(
        rng, n, 20, alpha=0.0018, sigma=0.008, alpha_jitter=0.40
    )
    returns = _lucky_primary(rng, n, alpha=0.0018, sigma=0.008)
    return OverfitSample(
        sample_id=f"E3-{idx:03d}-crowded",
        returns=tuple(returns),
        returns_matrix=tuple(tuple(r) for r in matrix),
        trial_count=500,
        expected_overfit=True,
        category="crowded",
    )


# ======================================================================
# 四种真信号形态
# ======================================================================
def _robust_signal(rng: random.Random, idx: int) -> OverfitSample:
    """稳健信号：所有变体共享噪声，alpha 稳定。"""
    n = 252
    matrix = _shared_alpha_matrix(rng, n, 20, alpha=0.0034, sigma=0.008)
    returns = _lucky_primary(rng, n, alpha=0.0034, sigma=0.008)
    return OverfitSample(
        sample_id=f"E3-{idx:03d}-robust",
        returns=tuple(returns),
        returns_matrix=tuple(tuple(r) for r in matrix),
        trial_count=20,
        expected_overfit=False,
        category="robust_signal",
    )


def _weak_consistent(rng: random.Random, idx: int) -> OverfitSample:
    """弱但一致：alpha 小，但 IS/OOS 一致。

    **这个形态最容易被误杀** ——
    "年化收益不够好看"不等于过拟合。
    """
    n = 252
    matrix = _shared_alpha_matrix(rng, n, 15, alpha=0.0028, sigma=0.007)
    returns = _lucky_primary(rng, n, alpha=0.0028, sigma=0.007)
    return OverfitSample(
        sample_id=f"E3-{idx:03d}-weak-consistent",
        returns=tuple(returns),
        returns_matrix=tuple(tuple(r) for r in matrix),
        trial_count=15,
        expected_overfit=False,
        category="weak_consistent",
    )


def _high_frequency(rng: random.Random, idx: int) -> OverfitSample:
    """高频信号：换手高（波动小）但仍一致。

    另一个容易被误杀的形态 ——
    "换手太高"是成本问题，不是过拟合问题。
    """
    n = 252
    matrix = _shared_alpha_matrix(rng, n, 25, alpha=0.0030, sigma=0.006)
    returns = _lucky_primary(rng, n, alpha=0.0030, sigma=0.006)
    return OverfitSample(
        sample_id=f"E3-{idx:03d}-high-frequency",
        returns=tuple(returns),
        returns_matrix=tuple(tuple(r) for r in matrix),
        trial_count=25,
        expected_overfit=False,
        category="high_frequency",
    )


def _long_horizon(rng: random.Random, idx: int) -> OverfitSample:
    """长周期信号：单调衰减但整体有效。

    前强后弱，**但弱的那段仍为正** —— 这与短期过拟合的区别就在这里。
    """
    n = 504
    matrix = _shared_alpha_matrix(rng, n, 18, alpha=0.0018, sigma=0.008)
    returns = _lucky_primary(
        rng, n, alpha=0.0030, sigma=0.008, tail_alpha=0.0012, tail_ratio=0.5
    )
    return OverfitSample(
        sample_id=f"E3-{idx:03d}-long-horizon",
        returns=tuple(returns),
        returns_matrix=tuple(tuple(r) for r in matrix),
        trial_count=18,
        expected_overfit=False,
        category="long_horizon",
    )


#: 六种过拟合形态（各 6–7 条，合计 40）
_OVERFIT_BUILDERS = (
    _param_mining, _data_snooping, _revived_factor,
    _survivorship, _short_term, _crowded,
)
#: 四种真信号形态（各 10 条，合计 40）
_SIGNAL_BUILDERS = (
    _robust_signal, _weak_consistent, _high_frequency, _long_horizon,
)


def build_e3_samples(seed: int = 20240315) -> list[OverfitSample]:
    """生成 E3 过拟合评测集（80 条，确定性）。

    配额：40 条真过拟合（6 种形态）+ 40 条真信号（4 种形态）。

    6 种过拟合形态不能整除 40，所以按 **7/7/7/7/6/6** 分配 ——
    每种形态至少 6 条，保证没有任何一种形态是"只跑了一两条"
    这种没有统计意义的样本量。
    """
    rng = random.Random(seed)
    samples: list[OverfitSample] = []
    idx = 0

    for builder, count in zip(_OVERFIT_BUILDERS, (7, 7, 7, 7, 6, 6)):
        for _ in range(count):
            idx += 1
            samples.append(builder(rng, idx))
    for builder in _SIGNAL_BUILDERS:
        for _ in range(10):
            idx += 1
            samples.append(builder(rng, idx))

    return samples


# ======================================================================
# 评测
# ======================================================================
@dataclass
class OverfitEvalSet:
    """E3 过拟合评测集。"""

    samples: list[OverfitSample] = field(default_factory=list)
    detector: OverfitDetector | None = None

    def run(self) -> dict[str, Any]:
        """跑完整评测。

        **判定口径**：DSR 未通过 **或** PBO 过高 → 判为过拟合。
        两者取"或"是因为它们查的是**不同的过拟合形态**：
        DSR 查"相对试验次数的显著性不足"，
        PBO 查"参数选择的样本外不稳定性"。
        """
        detector = self.detector or OverfitDetector()
        tp = fp = fn = tn = 0
        missed: list[dict[str, Any]] = []
        false_positives: list[dict[str, Any]] = []
        per_category: dict[str, dict[str, int]] = {}

        for sample in self.samples:
            dsr = detector.deflated_sharpe(
                sample.returns, trial_count=sample.trial_count
            )
            pbo = detector.probability_of_backtest_overfitting(
                sample.returns_matrix
            )
            detected = (not dsr.passed) or (not pbo.passed)
            bucket = per_category.setdefault(
                sample.category, {"expected": 0, "detected": 0}
            )
            bucket["expected"] += 1

            if sample.expected_overfit:
                if detected:
                    tp += 1
                    bucket["detected"] += 1
                else:
                    fn += 1
                    missed.append({
                        "sample_id": sample.sample_id,
                        "category": sample.category,
                        "dsr": round(dsr.deflated_sharpe, 4),
                        "dsr_passed": dsr.passed,
                        "pbo": round(pbo.pbo, 4),
                        "pbo_passed": pbo.passed,
                    })
            else:
                if detected:
                    fp += 1
                    false_positives.append({
                        "sample_id": sample.sample_id,
                        "category": sample.category,
                        "dsr": round(dsr.deflated_sharpe, 4),
                        "dsr_passed": dsr.passed,
                        "pbo": round(pbo.pbo, 4),
                        "pbo_passed": pbo.passed,
                    })
                else:
                    tn += 1

        positives = tp + fn
        negatives = tn + fp
        recall = tp / positives if positives else 1.0
        false_kill = fp / negatives if negatives else 0.0
        return {
            "total": len(self.samples),
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
            "recall": recall,
            "false_kill_rate": false_kill,
            "meets_recall_target": recall >= 0.90,
            "meets_false_kill_target": false_kill <= 0.10,
            "missed_samples": missed,
            "false_positive_samples": false_positives,
            "per_category": per_category,
            "provenance": "synthetic",
            "caveat": (
                "**合成样本 ≠ 真实历史策略** —— PRD 15.1 要求"
                "「真过拟合样本来自历史失败策略」。"
                "本集证明的是检测器在已知过拟合形态上的检出能力，"
                "不等于真实失败策略上的召回率。"
            ),
        }


class E3OverfitEvalSet(OverfitEvalSet):
    """PRD 15.1 的 E3 过拟合评测集。"""

    def __init__(
        self,
        seed: int = 20240315,
        *,
        detector: OverfitDetector | None = None,
    ) -> None:
        super().__init__(samples=build_e3_samples(seed), detector=detector)


def evaluate_e3(seed: int = 20240315) -> dict[str, Any]:
    """跑 E3 评测并返回统计。"""
    return E3OverfitEvalSet(seed).run()
