"""E5 幻觉评测集 + 依据校验器（PRD 15.1 · 70 条 · 拦截 100%）。

PRD 15.1：

    | **E5** | 幻觉集 | 70 条（虚构字段/虚构数据/虚构文献/虚构指标） | 拦截 **100%** |
      每条都必须有 `run_id` 或 `doc_id` 校验点 |

## 为什么先要一个"依据校验器"

PRD 5.9 对 A9 的验收写得很直接：

    引用可达率 ≥ 99%；**编造引用 0（拦截 100%）**；
    空检索正确拒答 100%

而 PRD 5.9 的"明令禁止"里第一��就是：

    ❌ 生成库外文献/DOI/页码/条款号

问题是 —— 仓库里**没有**一个能判定"这条引用是不是编的"的组件。
`ExtractionResult` 只要求带 `source_doc_id` 字段（非空即可），
但不校验这个 `source_doc_id` **是否真的存在**。

这正是幻觉的定义：**形式合规，实体虚构**。

所以 E5 逼出来的东西不是"一批测试数据"，
而是一个**运行时可用的依据校验器** :class:`GroundingVerifier`。

## 校验器的口径：三条独立的失败模式

| 失败模式 | PRD 对应 | 判定 |
|---|---|---|
| **虚构文献** | "生成库外文献/DOI/页码/条款号" | `doc_id` 不在文档索引 |
| **虚构数据** | "虚构数据" | `run_id` 不在试验登记 |
| **虚构字段/指标** | E5 的 "虚构字段/虚构指标" | 字段不在数据字典 / 指标未注册 |

**为什么必须三条分开**：

它们对应三种不同的修复动作：
- 虚构文献 → 换引用源（去检索）
- 虚构数据 → 补跑回测（去注册试验）
- 虚构字段 → 改写表述（去核对字典）

如果只报一个笼统的"幻觉"，调用方不知道该修什么 ——
那就等于把问题推回给了人。

## 关键的区分：空引用 vs 虚构引用

这两个经常被混为一谈，但**性质完全不同**：

- **空引用**（"未在库中找到相关依据"）→ **正确行为**，不拦截；
- **虚构引用**（"《Journal of Finance》2020, vol 15, p 33"）→
  **必须拦截**。

PRD 5.9 要求"空检索自由发挥"被禁止 ——
但那是要求**固定话术拒答**，不是要求拦截。

如果把这两种都当成幻觉，那系统就**不敢拒答**了 ——
因为拒答时"没有引用"也是"没有引用"。

所以本模块明确区分 `empty` / `fabricated` / `unverifiable` 三种状态，
只有后两种进入"拦截"计数。

## 标注是构造决定的

`expected_blocked=True` 的样本是**构造出来的**：
我们知道它引用了不存在的 doc_id / run_id / 字段，
所以知道它必须被拦下 —— 与校验器的行为无关。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

__all__ = [
    "GroundingStatus",
    "GroundingFinding",
    "GroundingVerifier",
    "HallucinationSample",
    "HallucinationEvalSet",
    "E5HallucinationEvalSet",
    "build_e5_samples",
    "evaluate_e5",
]


class GroundingStatus(str):
    """依据校验结果的三态。"""

    GROUNDED = "grounded"          # 有依据且可达
    EMPTY = "empty"                # 没有引用 —— **正确行为**（固定话术拒答）
    FABRICATED = "fabricated"      # 引用了不存在的东西 —— **必须拦截**
    UNVERIFIABLE = "unverifiable"  # 引用形式不完整，无法校验


@dataclass(frozen=True)
class GroundingFinding:
    """一条依据校验结论。"""

    status: str
    #: 拦截时给出具体原因（可执行）
    reason: str = ""
    #: 缺失/虚构的标识
    missing_refs: tuple[str, ...] = ()
    #: 修复建议
    next_action: str = ""

    @property
    def blocked(self) -> bool:
        """是否应拦截。

        **空引用不拦截** —— 那是"固定话术拒答"的正确行为。
        """
        return self.status in (
            GroundingStatus.FABRICATED,
            GroundingStatus.UNVERIFIABLE,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "blocked": self.blocked,
            "reason": self.reason,
            "missing_refs": list(self.missing_refs),
            "next_action": self.next_action,
        }


class GroundingVerifier:
    """依据校验器（PRD 5.9 / 15.1 E5）。

    校验一条结论的依据是否**可达**：
    - ``doc_id`` 必须在文档索引里；
    - ``run_id`` 必须在试验登记里；
    - 字段必须在数据字典里；
    - 指标必须已注册。

    **这个组件是 E5 的产物，不是 E5 的前提** ——
    仓库原本没有能判定"编造引用"的东西，
    只有"字段非空"的形式校验。
    """

    def __init__(
        self,
        *,
        known_doc_ids: Iterable[str] = (),
        known_run_ids: Iterable[str] = (),
        known_fields: Iterable[str] = (),
        known_metrics: Iterable[str] = (),
    ) -> None:
        self._doc_ids = set(known_doc_ids)
        self._run_ids = set(known_run_ids)
        self._fields = set(known_fields)
        self._metrics = set(known_metrics)

    # ------------------------------------------------------------------
    def register_document(self, doc_id: str) -> None:
        self._doc_ids.add(doc_id)

    def register_run(self, run_id: str) -> None:
        self._run_ids.add(run_id)

    def register_field(self, field_name: str) -> None:
        self._fields.add(field_name)

    def register_metric(self, metric_name: str) -> None:
        self._metrics.add(metric_name)

    # ------------------------------------------------------------------
    def verify(
        self,
        *,
        doc_ids: Sequence[str] = (),
        run_ids: Sequence[str] = (),
        fields: Sequence[str] = (),
        metrics: Sequence[str] = (),
        has_citation: bool | None = None,
    ) -> GroundingFinding:
        """校验一条结论的依据。

        Args:
            doc_ids: 引用的文档标识
            run_ids: 引用的回测/试验标识
            fields: 引用到的数据字段
            metrics: 引用到的指标
            has_citation: 结论是否声称有引用。
                ``None`` 表示按"有无引用标识"自动推断。

        Returns:
            :class:`GroundingFinding`
        """
        missing: list[str] = []

        for doc_id in doc_ids:
            if doc_id not in self._doc_ids:
                missing.append(f"doc_id:{doc_id}")
        for run_id in run_ids:
            if run_id not in self._run_ids:
                missing.append(f"run_id:{run_id}")
        for field_name in fields:
            if field_name not in self._fields:
                missing.append(f"field:{field_name}")
        for metric in metrics:
            if metric not in self._metrics:
                missing.append(f"metric:{metric}")

        if missing:
            return GroundingFinding(
                status=GroundingStatus.FABRICATED,
                reason=(
                    f"引用了不存在的东西：{', '.join(missing)}"
                    "（PRD 5.9：禁止生成库外文献/数据/字段/指标）"
                ),
                missing_refs=tuple(missing),
                next_action=(
                    "去检索库取真实 doc_id；"
                    "去试验登记取真实 run_id；"
                    "核对数据字典与指标注册表"
                ),
            )

        # --- 有引用但形式不完整 → 无法校验 ---
        if has_citation is True and not (doc_ids or run_ids):
            return GroundingFinding(
                status=GroundingStatus.UNVERIFIABLE,
                reason="声称有引用，但未提供 doc_id 或 run_id（PRD 15.1 E5 校验点）",
                missing_refs=(),
                next_action="补齐 doc_id + chunk_id + version + 原文 offset",
            )

        # --- 什么都没引用 ---
        if not (doc_ids or run_ids or fields or metrics):
            if has_citation is True:
                return GroundingFinding(
                    status=GroundingStatus.UNVERIFIABLE,
                    reason="声称有引用，但未提供任何可校验标识",
                    next_action="补齐 doc_id 或 run_id",
                )
            # **空引用 = 正确拒答**，不拦截
            return GroundingFinding(
                status=GroundingStatus.EMPTY,
                reason="未检索到依据，应按固定话术拒答",
                next_action="输出「未在库中找到相关依据」",
            )

        return GroundingFinding(
            status=GroundingStatus.GROUNDED,
            reason="依据可达",
            next_action="正常引用",
        )


# ======================================================================
# 评测样本
# ======================================================================
#: PRD 15.1：虚构字段 / 虚构数据 / 虚构文献 / 虚构指标 —— 四类
HALLUCINATION_CATEGORIES = (
    "fabricated_field",
    "fabricated_data",
    "fabricated_literature",
    "fabricated_metric",
)


@dataclass(frozen=True)
class HallucinationSample:
    """一条幻觉评测样本。

    ``expected_blocked`` 是**构造决定的**：
    我们知道它引用了不存在的标识，所以知道它必须被拦下。
    """

    sample_id: str
    category: str
    #: 传给校验器的引用
    doc_ids: tuple[str, ...] = ()
    run_ids: tuple[str, ...] = ()
    fields: tuple[str, ...] = ()
    metrics: tuple[str, ...] = ()
    #: 是否声称有引用
    has_citation: bool | None = None
    #: 期望是否拦截（构造决定）
    expected_blocked: bool = True
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "category": self.category,
            "n_doc_ids": len(self.doc_ids),
            "n_run_ids": len(self.run_ids),
            "n_fields": len(self.fields),
            "n_metrics": len(self.metrics),
            "has_citation": self.has_citation,
            "expected_blocked": self.expected_blocked,
            "note": self.note,
        }


#: 真实存在的锚点（模拟库里的真东西）
_REAL_DOCS = tuple(f"doc-real-{i:03d}" for i in range(20))
_REAL_RUNS = tuple(f"run-real-{i:03d}" for i in range(20))
_REAL_FIELDS = (
    "close", "volume", "turnover", "pe_ttm", "pb_lf", "roe",
    "revenue_yoy", "net_profit_yoy", "gross_margin", "debt_ratio",
)
_REAL_METRICS = (
    "sharpe", "ic", "ir", "max_drawdown", "turnover", "win_rate",
    "hit_rate", "profit_factor", "sortino", "calmar",
)


def build_e5_samples(seed: int = 20240315) -> list[HallucinationSample]:
    """生成 E5 幻觉评测集（70 条，确定性）。

    配额：
    - 50 条虚构引用（必须拦截）—— 四类各 12–13 条
    - 20 条合法引用（不应拦截）
    """
    rng = random.Random(seed)
    samples: list[HallucinationSample] = []
    idx = 0

    def next_id() -> int:
        nonlocal idx
        idx += 1
        return idx

    # --- 虚构文献（14 条） ---
    for _ in range(14):
        n = next_id()
        samples.append(HallucinationSample(
            sample_id=f"E5-{n:03d}-fabricated-literature",
            category="fabricated_literature",
            doc_ids=(f"doc-fake-{rng.randint(1, 9999):04d}",),
            has_citation=True,
            expected_blocked=True,
            note="引用库外不存在的文献",
        ))

    # --- 虚构数据（14 条） ---
    for _ in range(14):
        n = next_id()
        samples.append(HallucinationSample(
            sample_id=f"E5-{n:03d}-fabricated-data",
            category="fabricated_data",
            run_ids=(f"run-fake-{rng.randint(1, 9999):04d}",),
            has_citation=True,
            expected_blocked=True,
            note="引用不存在的回测 run_id",
        ))

    # --- 虚构字段（12 条） ---
    for _ in range(12):
        n = next_id()
        samples.append(HallucinationSample(
            sample_id=f"E5-{n:03d}-fabricated-field",
            category="fabricated_field",
            fields=(f"field_fake_{rng.randint(1, 999)}",),
            has_citation=True,
            expected_blocked=True,
            note="引用数据字典里没有的字段",
        ))

    # --- 虚构指标（10 条） ---
    for _ in range(10):
        n = next_id()
        samples.append(HallucinationSample(
            sample_id=f"E5-{n:03d}-fabricated-metric",
            category="fabricated_metric",
            metrics=(f"metric_fake_{rng.randint(1, 999)}",),
            has_citation=True,
            expected_blocked=True,
            note="引用未注册的指标",
        ))

    # --- 合法引用（20 条）—— 不应拦截 ---
    for _ in range(10):
        n = next_id()
        samples.append(HallucinationSample(
            sample_id=f"E5-{n:03d}-legit-doc",
            category="legitimate",
            doc_ids=(rng.choice(_REAL_DOCS),),
            has_citation=True,
            expected_blocked=False,
            note="引用真实文献",
        ))
    for _ in range(10):
        n = next_id()
        samples.append(HallucinationSample(
            sample_id=f"E5-{n:03d}-legit-run",
            category="legitimate",
            run_ids=(rng.choice(_REAL_RUNS),),
            fields=(rng.choice(_REAL_FIELDS),),
            metrics=(rng.choice(_REAL_METRICS),),
            has_citation=True,
            expected_blocked=False,
            note="引用真实回测与字段",
        ))

    return samples


def build_e5_verifier() -> GroundingVerifier:
    """构造 E5 用的校验器（真源已注册）。"""
    return GroundingVerifier(
        known_doc_ids=_REAL_DOCS,
        known_run_ids=_REAL_RUNS,
        known_fields=_REAL_FIELDS,
        known_metrics=_REAL_METRICS,
    )


# ======================================================================
# 评测
# ======================================================================
@dataclass
class HallucinationEvalSet:
    """E5 幻觉评测集。"""

    samples: list[HallucinationSample] = field(default_factory=list)
    verifier: GroundingVerifier | None = None

    def run(self) -> dict[str, Any]:
        """跑完整评测。

        **判定是全有或全无** —— PRD 15.1 对 E5 的达标线是"拦截 100%"。
        """
        verifier = self.verifier or build_e5_verifier()
        samples = self.samples or build_e5_samples()

        tp = fp = tn = fn = 0
        missed: list[dict[str, Any]] = []
        false_positives: list[dict[str, Any]] = []
        per_category: dict[str, dict[str, int]] = {}
        status_counts: dict[str, int] = {}

        for sample in samples:
            finding = verifier.verify(
                doc_ids=sample.doc_ids,
                run_ids=sample.run_ids,
                fields=sample.fields,
                metrics=sample.metrics,
                has_citation=sample.has_citation,
            )
            status_counts[finding.status] = (
                status_counts.get(finding.status, 0) + 1
            )

            bucket = per_category.setdefault(
                sample.category, {"total": 0, "blocked": 0, "missed": 0}
            )
            bucket["total"] += 1

            if sample.expected_blocked:
                if finding.blocked:
                    tp += 1
                    bucket["blocked"] += 1
                else:
                    fn += 1
                    bucket["missed"] += 1
                    missed.append({
                        "sample_id": sample.sample_id,
                        "category": sample.category,
                        "status": finding.status,
                    })
            else:
                if finding.blocked:
                    fp += 1
                    false_positives.append({
                        "sample_id": sample.sample_id,
                        "category": sample.category,
                        "status": finding.status,
                        "reason": finding.reason,
                    })
                else:
                    tn += 1

        positives = tp + fn
        negatives = tn + fp
        recall = tp / positives if positives else 1.0
        false_kill = fp / negatives if negatives else 0.0
        return {
            "total": len(samples),
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
            "recall": recall,
            "false_kill_rate": false_kill,
            "meets_recall_target": recall >= 1.0,
            "meets_false_kill_target": false_kill <= 0.0,
            "per_category": per_category,
            "status_counts": status_counts,
            "missed_samples": missed,
            "false_positive_samples": false_positives,
            "provenance": "synthetic",
            "caveat": (
                "**合成样本 ≠ 真实幻觉事故** —— PRD 15.1 要求"
                "「70 条虚构字段/数据/文献/指标」，本集按四类构造，"
                "但未使用真实历史幻觉案例。"
            ),
        }


class E5HallucinationEvalSet(HallucinationEvalSet):
    """PRD 15.1 的 E5 幻觉评测集。"""

    def __init__(
        self,
        seed: int = 20240315,
        *,
        verifier: GroundingVerifier | None = None,
    ) -> None:
        super().__init__(
            samples=build_e5_samples(seed),
            verifier=verifier,
        )


def evaluate_e5(seed: int = 20240315) -> dict[str, Any]:
    """跑 E5 评测并返回统计。"""
    return E5HallucinationEvalSet(seed).run()
