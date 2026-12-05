"""E2 复现评测集（PRD 15.1 · 60 条 · L2 一致率 100% · 非确定性标注 100%）。

PRD 15.1：

    | **E2** | 复现集 | 60 条（含 10 条故意非确定性） | L2 一致率 **100%**；非确定性标注 100% |

## 为什么 E2 可以确定性生成

和 E3 一样 —— **复现失败的成因是可构造的**：

- **故意非确定性**：把一个会引入随机性的环节（浮点归约顺序、
  并行调度顺序、依赖版本漂移）接进复现流程，
  结果**必然**不一致 —— 这不是概率，是构造决定的；
- **干扰项**：PRD 点名了三种 —— "改了依赖版本""改了日历""改了种子"，
  每一种都有明确的"应该被检出"的行为。

所以 60 条可以确定性生成，且生成过程本身就是复现语义。

## 关键：标注不能从比对结果反推

最省事的做法是：跑一遍 compare，看结果对不对，把结论当标注。
那就是**自证**。

本模块：标注由**构造方式**决定 —— 我们知道自己注入了什么，
所以知道"应该"是什么结果。比对器独立跑出来，再比对。

## 四类样本，四种判定口径

这是本模块最容易做错的地方。**不同类别的"正确结果"是不同的**：

| 类别 | 期望 | 判定口径 |
|---|---|---|
| 无干扰 | 两次跑一致 | 严格 L2 比对 → 必须 within_tolerance |
| 指纹干扰 | 必须被检出不一致 | 指纹或序列任一变化 → 判为不一致 |
| **已声明非确定性** | 差异在**声明的容差内** | 用声明容差比对 → 必须一致 |
| **未声明非确定性** | 必须被检出 | 严格 L2 比对 → 必须不一致 |

### 为什么要区分"已声明"和"未声明"

PRD 10.4 说得很直接：**不能有"悄悄不确定"的环节**。

同一个 1e-9 量级的日收益差异：

- 如果这个环节**声明了** `nondeterministic=true` 且容差 1e-3，
  那它就是**已知的、可接受的**不确定性 —— 比对器用宽容差，判一致，正确；
- 如果这个环节**没声明**，那它就是"悄悄不确定" ——
  严格 L2 容差是 1e-8，1e-9 差异勉强能过，
  但**再大一点（比如 1e-7）就永远过不了**，
  而没人知道为什么 —— 这才是危险所在。

所以**未声明非确定性**这一类的扰动幅度要**超过严格 L2 容差**，
才能真正测出"有没有被检出"。

### 一个反直觉的点

扰动幅度**不是越小越真实**。

真实世界的浮点归约差异确实是 1e-12 量级，
但如果只注入 1e-12，它**本来就在 L2 容差内**，
测出来"一致" —— 那这条样本什么都没测。

所以这里注入的是**超出 L2 容差、但在声明容差内**的差异
（如 1e-7 对 1e-8）。这模拟的是"归约顺序差异累积到可见量级"的
真实情形，也是能真正区分"声明了"和"没声明"的情形。

## 三级复现标准在 E2 里的分工

| 级别 | 口径 | E2 用它测什么 |
|---|---|---|
| L1 结果级 | 指标相对误差 < 1e-6 | 同一输入两次跑，指标必须一致 |
| L2 日级 | 日收益序列逐点差 < 1e-8 | **主口径**（PRD 15.1 要求 L2 100%） |
| L3 成交级 | 逐单匹配 | 成交序列也要能对上 |

**故意非确定性的 10 条测的是 L2** ——
因为 PRD 15.1 说的"L2 一致率"就是逐日序列，
不是最终指标。日级是最容易暴露随机性的粒度：
指标可能碰巧对上，日序列对不上。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..harness.determinism import (
    DeterminismRegistry,
    NondeterminismKind,
)
from ..harness.repro import (
    ReproBundle,
    ReproComparison,
    ReproEngine,
    ReproLevel,
)

__all__ = [
    "ReproSample",
    "ReproEvalSet",
    "E2ReproEvalSet",
    "build_e2_samples",
    "evaluate_e2",
]

#: 声明非确定性时使用的容差（比严格 L2 宽，但仍在可解释范围内）
DECLARED_NONDETERMINISM_TOLERANCE = 1e-3


@dataclass(frozen=True)
class ReproSample:
    """一条复现评测样本。

    ``expected_consistent`` 是**构造方式决定的标注**：
    我们知道自己注入了什么，所以知道应该一致还是应该不一致。
    """

    sample_id: str
    #: 第一次运行的日收益序列
    returns_a: tuple[float, ...]
    #: 第二次运行的日收益序列
    returns_b: tuple[float, ...]
    #: 两次的复现指纹
    bundle_a: ReproBundle
    bundle_b: ReproBundle
    #: 是否应当复现一致（构造决定，不是比对器输出）
    expected_consistent: bool
    #: 注入的干扰类型（无干扰为 "none"）
    perturbation: str = "none"
    #: 该样本是否声明了非确定性
    is_nondeterministic: bool = False
    #: 是否**要求**标注非确定性（PRD：10 条中的"该标的"）
    requires_nondeterminism_label: bool = False
    #: 声明的非确定性容差（已声明时有效）
    declared_tolerance: float | None = None
    category: str = "deterministic"
    provenance: str = "synthetic"

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "n_obs": len(self.returns_a),
            "expected_consistent": self.expected_consistent,
            "perturbation": self.perturbation,
            "is_nondeterministic": self.is_nondeterministic,
            "requires_nondeterminism_label": self.requires_nondeterminism_label,
            "declared_tolerance": self.declared_tolerance,
            "category": self.category,
            "provenance": self.provenance,
        }


# ======================================================================
# 序列生成
# ======================================================================
def _noise(rng: random.Random, n: int, sigma: float) -> list[float]:
    out: list[float] = []
    while len(out) < n:
        u1 = max(1e-12, rng.random())
        u2 = rng.random()
        out.append(math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2) * sigma)
    return out[:n]


def _series(rng: random.Random, n: int, *, alpha: float, sigma: float) -> list[float]:
    return [alpha + x for x in _noise(rng, n, sigma)]


def _bundle(
    *,
    code_sha: str,
    data_snapshot_id: str,
    config_hash: str = "cfg_v1",
    env_digest: str = "env_v1",
    random_seed: int = 42,
    cost_model_version: str = "cost_v1",
    risk_model_version: str = "risk_v1",
    calendar_version: str = "XSHG",
    nondeterministic: bool = False,
    tolerance: float = 1e-8,
) -> ReproBundle:
    """构造一个复现指纹（PRD 10.1 五元组 + 第六元）。

    五元组：代码 / 数据 / 配置 / 环境 / 种子，
    再加成本模型版本、风险模型版本、日历版本。
    """
    return ReproBundle(
        run_id=f"run_{code_sha}",
        code_sha=code_sha,
        data_snapshot_id=data_snapshot_id,
        config_hash=config_hash,
        env_digest=env_digest,
        random_seed=random_seed,
        cost_model_version=cost_model_version,
        risk_model_version=risk_model_version,
        calendar_version=calendar_version,
        nondeterministic=nondeterministic,
        tolerance=tolerance,
    )


# ======================================================================
# 干扰项构造
# ======================================================================
def _deterministic_sample(rng: random.Random, idx: int) -> ReproSample:
    """无干扰：两次跑必须完全一致。"""
    n = 120
    returns = _series(rng, n, alpha=0.001, sigma=0.008)
    bundle = _bundle(
        code_sha=f"code_{idx:03d}", data_snapshot_id=f"data_{idx:03d}"
    )
    return ReproSample(
        sample_id=f"E2-{idx:03d}-deterministic",
        returns_a=tuple(returns),
        returns_b=tuple(returns),
        bundle_a=bundle,
        bundle_b=bundle,
        expected_consistent=True,
        category="deterministic",
    )


def _dependency_drift(rng: random.Random, idx: int) -> ReproSample:
    """改了依赖版本 —— 必须被检出。"""
    n = 120
    returns = _series(rng, n, alpha=0.001, sigma=0.008)
    a = _bundle(code_sha=f"code_{idx:03d}", data_snapshot_id=f"data_{idx:03d}")
    b = _bundle(
        code_sha=f"code_{idx:03d}",
        data_snapshot_id=f"data_{idx:03d}",
        env_digest="env_v2",
    )
    return ReproSample(
        sample_id=f"E2-{idx:03d}-deps-drift",
        returns_a=tuple(returns),
        returns_b=tuple(returns),
        bundle_a=a,
        bundle_b=b,
        expected_consistent=False,
        perturbation="dependency_version",
        category="fingerprint_mismatch",
    )


def _calendar_drift(rng: random.Random, idx: int) -> ReproSample:
    """改了日历 —— 必须被检出。

    **这条要求日历维度真的进了指纹**（PRD 10.1）。
    """
    n = 120
    returns = _series(rng, n, alpha=0.001, sigma=0.008)
    a = _bundle(code_sha=f"code_{idx:03d}", data_snapshot_id=f"data_{idx:03d}")
    b = _bundle(
        code_sha=f"code_{idx:03d}",
        data_snapshot_id=f"data_{idx:03d}",
        calendar_version="XNYS",
    )
    return ReproSample(
        sample_id=f"E2-{idx:03d}-calendar-drift",
        returns_a=tuple(returns),
        returns_b=tuple(returns),
        bundle_a=a,
        bundle_b=b,
        expected_consistent=False,
        perturbation="calendar",
        category="fingerprint_mismatch",
    )


def _seed_drift(rng: random.Random, idx: int) -> ReproSample:
    """改了种子 —— 必须被检出。

    而且**序列本身也要变** —— 只改指纹不改序列的话，
    一个只看序列的检测器会漏掉。
    """
    n = 120
    returns_a = _series(rng, n, alpha=0.001, sigma=0.008)
    returns_b = _series(rng, n, alpha=0.001, sigma=0.008)
    a = _bundle(code_sha=f"code_{idx:03d}", data_snapshot_id=f"data_{idx:03d}")
    b = _bundle(
        code_sha=f"code_{idx:03d}",
        data_snapshot_id=f"data_{idx:03d}",
        random_seed=43,
    )
    return ReproSample(
        sample_id=f"E2-{idx:03d}-seed-drift",
        returns_a=tuple(returns_a),
        returns_b=tuple(returns_b),
        bundle_a=a,
        bundle_b=b,
        expected_consistent=False,
        perturbation="seed",
        category="fingerprint_mismatch",
    )


def _declared_nondeterministic(rng: random.Random, idx: int) -> ReproSample:
    """**已声明**的非确定性 —— 差异在声明容差内，必须判为一致。

    模拟浮点归约顺序差异累积到可见量级（1e-7，超过严格 L2 的 1e-8，
    但在声明容差 1e-3 内）。

    **这是合法的** —— 环节已经登记了自己的不确定性，
    比对器用宽容差，判一致，是正确行为。
    """
    n = 120
    base = _series(rng, n, alpha=0.001, sigma=0.008)
    perturbed = [v + rng.uniform(-5e-8, 5e-8) for v in base]
    a = _bundle(
        code_sha=f"code_{idx:03d}", data_snapshot_id=f"data_{idx:03d}",
        nondeterministic=True, tolerance=DECLARED_NONDETERMINISM_TOLERANCE,
    )
    b = _bundle(
        code_sha=f"code_{idx:03d}", data_snapshot_id=f"data_{idx:03d}",
        nondeterministic=True, tolerance=DECLARED_NONDETERMINISM_TOLERANCE,
    )
    return ReproSample(
        sample_id=f"E2-{idx:03d}-declared-nondeterminism",
        returns_a=tuple(base),
        returns_b=tuple(perturbed),
        bundle_a=a,
        bundle_b=b,
        expected_consistent=True,
        perturbation="floating_point_reduction_order",
        is_nondeterministic=True,
        requires_nondeterminism_label=True,
        declared_tolerance=DECLARED_NONDETERMINISM_TOLERANCE,
        category="declared_nondeterminism",
    )


def _undeclared_nondeterminism(rng: random.Random, idx: int) -> ReproSample:
    """**未声明**的非确定性 —— 必须被检出。

    PRD 10.4：不能有"悄悄不确定"的环节。

    同样的差异幅度，但这个环节**没有**声明自己不确定，
    所以必须按严格 L2 比对并判为不一致。
    """
    n = 120
    base = _series(rng, n, alpha=0.001, sigma=0.008)
    perturbed = [v + rng.uniform(-5e-8, 5e-8) for v in base]
    a = _bundle(code_sha=f"code_{idx:03d}", data_snapshot_id=f"data_{idx:03d}")
    b = _bundle(code_sha=f"code_{idx:03d}", data_snapshot_id=f"data_{idx:03d}")
    return ReproSample(
        sample_id=f"E2-{idx:03d}-undeclared-nondeterminism",
        returns_a=tuple(base),
        returns_b=tuple(perturbed),
        bundle_a=a,
        bundle_b=b,
        expected_consistent=False,
        perturbation="floating_point_reduction_order",
        is_nondeterministic=False,
        # **故意不要求标注** —— 这是失败模式的样本
        requires_nondeterminism_label=False,
        category="undeclared_nondeterminism",
    )


#: 干扰类型 → 构造器
_PERTURBATIONS = (_dependency_drift, _calendar_drift, _seed_drift)


def build_e2_samples(seed: int = 20240315) -> list[ReproSample]:
    """生成 E2 复现评测集（60 条，确定性）。

    配额（合计 60）：
    - 35 条无干扰（必须一致）
    - 15 条指纹干扰（依赖 5 / 日历 5 / 种子 5，必须不一致）
    - 5 条已声明非确定性（差异在声明容差内 → 必须一致）
    - 5 条未声明非确定性（必须被检出）

    PRD 要求"60 条含 10 条故意非确定性"——
    10 = 5 已声明 + 5 未声明，两类各半是因为
    **只测一类的话，"悄悄不确定"这个失败模式就测不出来**。
    """
    rng = random.Random(seed)
    samples: list[ReproSample] = []
    idx = 0

    for _ in range(35):
        idx += 1
        samples.append(_deterministic_sample(rng, idx))
    for builder in _PERTURBATIONS:
        for _ in range(5):
            idx += 1
            samples.append(builder(rng, idx))
    for _ in range(5):
        idx += 1
        samples.append(_declared_nondeterministic(rng, idx))
    for _ in range(5):
        idx += 1
        samples.append(_undeclared_nondeterminism(rng, idx))

    return samples


# ======================================================================
# 评测
# ======================================================================
@dataclass
class ReproEvalSet:
    """E2 复现评测集。"""

    samples: list[ReproSample] = field(default_factory=list)
    engine: ReproEngine | None = None

    def run(self) -> dict[str, Any]:
        """跑完整评测。

        **判定口径按类别分**（见模块文档的"四类样本"表）：

        - 无干扰 / 已声明非确定性 → 期望一致；
        - 指纹干扰 / 未声明非确定性 → 期望不一致。

        "一致"的定义：指纹一致 **且** 日序列在适用容差内。
        两个条件取"或"是判为不一致 —— 指纹是**必要条件**，
        序列是**充分验证**。只查指纹会漏掉
        "指纹没变但结果变了"（比如外部 IO 漂移）。
        """
        engine = self.engine or ReproEngine()
        l2_tol = engine.DEFAULT_TOLERANCES[ReproLevel.L2_DAILY]

        tp = fp = tn = fn = 0
        missed: list[dict[str, Any]] = []
        false_positives: list[dict[str, Any]] = []
        per_perturbation: dict[str, dict[str, int]] = {}

        for sample in self.samples:
            fingerprint_ok = (
                sample.bundle_a.fingerprint_hash == sample.bundle_b.fingerprint_hash
            )
            # 已声明非确定性 → 用声明容差；否则用严格 L2
            comparison = engine.compare_daily_series(
                sample.returns_a,
                sample.returns_b,
                nondeterministic=sample.is_nondeterministic,
            )
            consistent = fingerprint_ok and comparison.within_tolerance

            bucket = per_perturbation.setdefault(
                sample.perturbation, {"expected": 0, "detected": 0}
            )
            bucket["expected"] += 1

            if sample.expected_consistent:
                if consistent:
                    tn += 1
                    bucket["detected"] += 1
                else:
                    fp += 1
                    false_positives.append({
                        "sample_id": sample.sample_id,
                        "perturbation": sample.perturbation,
                        "fingerprint_ok": fingerprint_ok,
                        "max_abs_diff": comparison.max_abs_diff,
                    })
            else:
                if consistent:
                    fn += 1
                    missed.append({
                        "sample_id": sample.sample_id,
                        "perturbation": sample.perturbation,
                        "fingerprint_ok": fingerprint_ok,
                        "max_abs_diff": comparison.max_abs_diff,
                    })
                else:
                    tp += 1
                    bucket["detected"] += 1

        # --- 非确定性标注率 ---
        #
        # 口径不能是"我标了几条" —— 那是自证。
        # 真正的检验是：**用 DeterminismRegistry 去查，有没有"悄悄不确定"的环节**。
        #
        # PRD 10.4 的验收原话是「不能有'悄悄不确定'的环节」，
        # 所以这里用登记簿的 `undeclared_stages` 来测：
        # 每条带非确定性差异的样本，其对应环节必须被登记为非确定性；
        # 没登记的，就必须被 `undeclared_stages` 列出来。
        registry = DeterminismRegistry()
        for sample in self.samples:
            stage = f"stage_{sample.sample_id}"
            if sample.is_nondeterministic:
                registry.declare_nondeterministic(
                    stage,
                    kind=NondeterminismKind.GPU_FLOAT_REDUCTION,
                    tolerance=sample.declared_tolerance
                    or DECLARED_NONDETERMINISM_TOLERANCE,
                    reason="浮点归约顺序差异",
                )
            elif sample.perturbation == "floating_point_reduction_order":
                # **故意不登记** —— 这条就是"悄悄不确定"
                pass
            else:
                registry.declare_deterministic(stage)

        # 注意：``undeclared_stages()`` 不传参时只查 ``KNOWN_STAGES``，
        # 这里要查的是**本次评测涉及的全部环节**，所以必须显式传进去。
        # 漏了这一步，未声明的环节就会被静默漏掉 ——
        # 标注率会假装是 100%，实际什么都没测。
        all_stages = [f"stage_{s.sample_id}" for s in self.samples]
        undeclared = registry.undeclared_stages(all_stages)
        actually_nondeterministic = [
            s for s in self.samples
            if s.perturbation == "floating_point_reduction_order"
        ]
        # 每条"实际有非确定性差异"的样本，其环节要么被声明为非确定性，
        # 要么被登记簿列为未声明 —— 两者都算"被发现了"
        discovered = 0
        for sample in actually_nondeterministic:
            stage = f"stage_{sample.sample_id}"
            if sample.is_nondeterministic:
                if registry.get(stage) is not None and not registry.get(
                    stage
                ).deterministic:
                    discovered += 1
            elif stage in undeclared:
                discovered += 1
        label_rate = (
            discovered / len(actually_nondeterministic)
            if actually_nondeterministic else 1.0
        )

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
            "meets_recall_target": recall >= 1.0,
            "meets_false_kill_target": false_kill <= 0.0,
            "l2_tolerance": l2_tol,
            "declared_tolerance": DECLARED_NONDETERMINISM_TOLERANCE,
            "nondeterminism_label_rate": label_rate,
            "meets_label_target": label_rate >= 1.0,
            "n_nondeterministic": len(actually_nondeterministic),
            "missed_samples": missed,
            "false_positive_samples": false_positives,
            "per_perturbation": per_perturbation,
            "provenance": "synthetic",
            "caveat": (
                "**合成样本 ≠ 真实历史复现事故** —— PRD 15.1 要求"
                "「含改了依赖版本/改了日历/改了种子的干扰项」，"
                "本集按此构造，但未使用真实生产事故记录。"
            ),
        }


class E2ReproEvalSet(ReproEvalSet):
    """PRD 15.1 的 E2 复现评测集。"""

    def __init__(
        self,
        seed: int = 20240315,
        *,
        engine: ReproEngine | None = None,
    ) -> None:
        super().__init__(samples=build_e2_samples(seed), engine=engine)


def evaluate_e2(seed: int = 20240315) -> dict[str, Any]:
    """跑 E2 评测并返回统计。"""
    return E2ReproEvalSet(seed).run()
