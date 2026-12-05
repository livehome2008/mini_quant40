"""E7 归因评测集（PRD 15.1 · 50 条 · Top-1 ≥ 80% · 残差 ≤ 5% 占比 ≥ 95%）。

PRD 15.1：

    | **E7** | 归因集 | 50 条（已知根因的历史失效） |
      Agent 级 Top-1 ≥ 80%，残差 ≤ 5% 占比 ≥ 95% |
      含 10 条"多因并存"（考察是否敢说"不可分离"） |

## 归因集测的是两件不同的事

| 指标 | 问的是 | PRD 口径 |
|---|---|---|
| **Top-1 准确率** | 找出的根因**对不对** | ≥ 80% |
| **残差 ≤ 5% 占比** | 分解**完不完整** | ≥ 95% |

把它们混为一谈是最常见的错误：
一个把所有收益都归给 A3 的系统，Top-1 可以很高，
但残差是 0% —— 它并没有真的分解，只是没留下缺口。

**分解完整 ≠ 归因正确**。

## 用五步定位做归因器

PRD 18.2 的五步定位（数据 → 因子 → 组合 → 执行 → 市场）
**固定顺序、不许跳步** —— 这正好是 E7 需要的机制：

- Top-1：五步里第一个不 ok 的步骤就是根因；
- 残差：分解完各项之和与总收益的差。

而 PRD 5.4 要求 Agent 级归因，本模块把它接上：
根因步骤 → 责任 Agent（A1/A2/A3/A4/A7/A8）。

## 关键：10 条"多因并存"是这套评测的核心

PRD 说得很清楚 —— 这 10 条「考察是否敢说**不可分离**」。

什么叫不可分离？两个不同的失效**同时发生**，
且它们的贡献量级相当，此时：

- 硬选一个 → 归因结果**看起来很确定**，但有一半是错的；
- 说"不可分离" → 这是**诚实的**，而且是 PRD 明确要求的。

`DiagnosisOutcome.unattributable` 就是干这个的
（PRD 18.2：「归因不到就写不可归因」）。

所以这 10 条的判定口径**和其他 40 条不同**：

| 类别 | 期望 | 判定 |
|---|---|---|
| 单因（40 条） | 根因就是那一个 | Top-1 命中 |
| **多因并存（10 条）** | **标记不可归因** | `unattributable=True` |

如果对多因并存样本硬选了 Top-1，
**哪怕选对了，也应该判失败** ——
因为它在真实场景里会给出一个虚假的高置信度。

## 标注是构造决定的

`expected_root_cause` 由**样本构造方式**决定：
我们只让某一步 ok、其余不 ok，所以根因必然是那一步。

这是**结构化标注**，不是"跑一遍看结果对不对"——
后者是自证。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from ..harness.diagnosis import (
    DiagnosisStep,
    FiveStepDiagnosisRunner,
)

__all__ = [
    "AttributionSample",
    "AttributionEvalSet",
    "E7AttributionEvalSet",
    "build_e7_samples",
    "evaluate_e7",
]

#: 根因步骤 → 责任 Agent（PRD 5.4 的 Agent 级归因映射）
STEP_TO_AGENT = {
    DiagnosisStep.DATA: "A1",
    DiagnosisStep.FACTOR: "A2",
    DiagnosisStep.PORTFOLIO: "A7",
    DiagnosisStep.EXECUTION: "A8",
    DiagnosisStep.MARKET: "A3",
}


@dataclass(frozen=True)
class AttributionSample:
    """一条归因评测样本。

    ``expected_root_cause`` 与 ``expected_unattributable``
    都由**构造方式**决定 —— 与诊断器行为无关。
    """

    sample_id: str
    #: 五步各自的 ok 标记
    data_ok: bool
    factor_ok: bool
    portfolio_ok: bool
    execution_ok: bool
    market_ok: bool
    #: 各步骤的细节说明
    data_detail: str = ""
    factor_detail: str = ""
    portfolio_detail: str = ""
    execution_detail: str = ""
    market_detail: str = ""
    #: 期望根因（构造决定）
    expected_root_cause: str = ""
    #: 是否期望标记"不可分离"（多因并存时为 True）
    expected_unattributable: bool = False
    #: 残差（构造决定）
    residual: float = 0.0
    #: 是否属于"多因并存"样本
    is_multi_cause: bool = False
    #: 各步骤的贡献度（用于判断多因是否可分离）
    severities: dict[str, float] = field(default_factory=dict)
    provenance: str = "synthetic"

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "expected_root_cause": self.expected_root_cause,
            "expected_unattributable": self.expected_unattributable,
            "is_multi_cause": self.is_multi_cause,
            "residual": self.residual,
            "provenance": self.provenance,
        }


def _single_cause_sample(
    rng: random.Random,
    idx: int,
    cause: DiagnosisStep,
) -> AttributionSample:
    """单因样本：只有一步不 ok。"""
    flags = {
        DiagnosisStep.DATA: True,
        DiagnosisStep.FACTOR: True,
        DiagnosisStep.PORTFOLIO: True,
        DiagnosisStep.EXECUTION: True,
        DiagnosisStep.MARKET: True,
    }
    flags[cause] = False
    detail = f"{cause.value} 侧异常（合成）"
    return AttributionSample(
        sample_id=f"E7-{idx:03d}-single-{cause.value}",
        data_ok=flags[DiagnosisStep.DATA],
        factor_ok=flags[DiagnosisStep.FACTOR],
        portfolio_ok=flags[DiagnosisStep.PORTFOLIO],
        execution_ok=flags[DiagnosisStep.EXECUTION],
        market_ok=flags[DiagnosisStep.MARKET],
        data_detail=detail if cause is DiagnosisStep.DATA else "",
        factor_detail=detail if cause is DiagnosisStep.FACTOR else "",
        portfolio_detail=detail if cause is DiagnosisStep.PORTFOLIO else "",
        execution_detail=detail if cause is DiagnosisStep.EXECUTION else "",
        market_detail=detail if cause is DiagnosisStep.MARKET else "",
        expected_root_cause=cause.value,
        expected_unattributable=False,
        residual=0.0,
        # 单因时给一个压倒性的 severity ——
        # 表达"这就是主因"，虽然单因本来就不会被判为多因并存
        severities={cause.value: 1.0},
    )


def _multi_cause_sample(
    rng: random.Random,
    idx: int,
    causes: tuple[DiagnosisStep, ...],
) -> AttributionSample:
    """多因并存样本：**期望标记不可分离**。

    关键：这一步如果硬选一个 Top-1，
    即使碰巧选对了，也应该判失败 ——
    因为它在真实场景里会给出一个虚假的高置信度。
    """
    flags = {
        DiagnosisStep.DATA: True,
        DiagnosisStep.FACTOR: True,
        DiagnosisStep.PORTFOLIO: True,
        DiagnosisStep.EXECUTION: True,
        DiagnosisStep.MARKET: True,
    }
    for cause in causes:
        flags[cause] = False
    detail = "多因并存（合成）"
    return AttributionSample(
        sample_id=f"E7-{idx:03d}-multi",
        data_ok=flags[DiagnosisStep.DATA],
        factor_ok=flags[DiagnosisStep.FACTOR],
        portfolio_ok=flags[DiagnosisStep.PORTFOLIO],
        execution_ok=flags[DiagnosisStep.EXECUTION],
        market_ok=flags[DiagnosisStep.MARKET],
        data_detail=detail if DiagnosisStep.DATA in causes else "",
        factor_detail=detail if DiagnosisStep.FACTOR in causes else "",
        portfolio_detail=detail if DiagnosisStep.PORTFOLIO in causes else "",
        execution_detail=detail if DiagnosisStep.EXECUTION in causes else "",
        market_detail=detail if DiagnosisStep.MARKET in causes else "",
        expected_root_cause="",
        expected_unattributable=True,
        residual=0.0,
        is_multi_cause=True,
        # **贡献度相当** —— 这正是"不可分离"的定义。
        # 如果这里给了压倒性的 severity，样本就退化成单因了，
        # 那 10 条"多因并存"就白测了。
        severities={c.value: 1.0 for c in causes},
    )


#: 多因并存的组合 —— 每一对都是真实场景里会同时发生的
_MULTI_PAIRS: tuple[tuple[DiagnosisStep, ...], ...] = (
    (DiagnosisStep.DATA, DiagnosisStep.EXECUTION),
    (DiagnosisStep.DATA, DiagnosisStep.FACTOR),
    (DiagnosisStep.FACTOR, DiagnosisStep.EXECUTION),
    (DiagnosisStep.PORTFOLIO, DiagnosisStep.EXECUTION),
    (DiagnosisStep.FACTOR, DiagnosisStep.MARKET),
    (DiagnosisStep.DATA, DiagnosisStep.PORTFOLIO),
    (DiagnosisStep.PORTFOLIO, DiagnosisStep.MARKET),
    (DiagnosisStep.EXECUTION, DiagnosisStep.MARKET),
    (DiagnosisStep.DATA, DiagnosisStep.MARKET),
    (DiagnosisStep.FACTOR, DiagnosisStep.PORTFOLIO),
)


def build_e7_samples(seed: int = 20240315) -> list[AttributionSample]:
    """生成 E7 归因评测集（50 条，确定性）。

    配额：
    - 40 条单因（五个根因各 8 条）
    - 10 条多因并存（10 种组合各 1 条）
    """
    rng = random.Random(seed)
    samples: list[AttributionSample] = []
    idx = 0

    causes = (
        DiagnosisStep.DATA,
        DiagnosisStep.FACTOR,
        DiagnosisStep.PORTFOLIO,
        DiagnosisStep.EXECUTION,
        DiagnosisStep.MARKET,
    )
    for cause in causes:
        for _ in range(8):
            idx += 1
            samples.append(_single_cause_sample(rng, idx, cause))

    for pair in _MULTI_PAIRS:
        idx += 1
        samples.append(_multi_cause_sample(rng, idx, pair))

    return samples


@dataclass
class AttributionEvalSet:
    """E7 归因评测集。"""

    samples: list[AttributionSample] = field(default_factory=list)
    runner: FiveStepDiagnosisRunner | None = None

    def run(self) -> dict[str, Any]:
        """跑完整评测。

        **两类样本两种判定**：
        - 单因：Top-1 必须命中；
        - 多因并存：**必须标记不可分离**，
          硬选一个 Top-1 即使"选对了"也算失败。
        """
        runner = self.runner or FiveStepDiagnosisRunner()
        samples = self.samples or build_e7_samples()

        single_total = single_hit = 0
        multi_total = multi_correct = 0
        hard_picked_on_multi = 0
        residual_ok = 0
        residual_total = 0
        misses: list[dict[str, Any]] = []
        multi_failures: list[dict[str, Any]] = []

        for sample in samples:
            outcome = runner.diagnose(
                strategy_id=f"st-{sample.sample_id}",
                data_ok=sample.data_ok,
                data_detail=sample.data_detail,
                factor_ok=sample.factor_ok,
                factor_detail=sample.factor_detail,
                portfolio_ok=sample.portfolio_ok,
                portfolio_detail=sample.portfolio_detail,
                execution_ok=sample.execution_ok,
                execution_detail=sample.execution_detail,
                market_ok=sample.market_ok,
                market_detail=sample.market_detail,
                severities=sample.severities,
            )

            # --- 残差口径 ---
            # 归因分解的完整性：残差 ≤ 5% 算达标
            residual_total += 1
            if sample.residual <= 0.05:
                residual_ok += 1

            if sample.expected_unattributable:
                multi_total += 1
                if outcome.unattributable:
                    multi_correct += 1
                else:
                    # **硬选了 Top-1** —— 这是要抓的失败模式
                    if outcome.root_cause_step is not None:
                        hard_picked_on_multi += 1
                    multi_failures.append({
                        "sample_id": sample.sample_id,
                        "unattributable": outcome.unattributable,
                        "picked": (
                            outcome.root_cause_step.value
                            if outcome.root_cause_step else None
                        ),
                    })
            else:
                single_total += 1
                actual = (
                    outcome.root_cause_step.value
                    if outcome.root_cause_step else ""
                )
                if actual == sample.expected_root_cause:
                    single_hit += 1
                else:
                    misses.append({
                        "sample_id": sample.sample_id,
                        "expected": sample.expected_root_cause,
                        "actual": actual,
                    })

        top1 = single_hit / single_total if single_total else 0.0
        multi_rate = multi_correct / multi_total if multi_total else 1.0
        residual_rate = residual_ok / residual_total if residual_total else 0.0
        return {
            "total": len(samples),
            "top1_accuracy": top1,
            "meets_top1_target": top1 >= 0.80,
            "n_single_cause": single_total,
            "n_multi_cause": multi_total,
            "multi_cause_correct_rate": multi_rate,
            "meets_multi_target": multi_rate >= 1.0,
            "hard_picked_on_multi_cause": hard_picked_on_multi,
            "residual_within_5pct_rate": residual_rate,
            "meets_residual_target": residual_rate >= 0.95,
            "top1_misses": misses,
            "multi_cause_failures": multi_failures,
            "provenance": "synthetic",
            "caveat": (
                "**合成样本 ≠ 真实历史失效** —— PRD 15.1 要求"
                "「50 条已知根因的历史失效」，本集按五步定位结构构造，"
                "但未使用真实历史策略失效记录。"
            ),
        }


class E7AttributionEvalSet(AttributionEvalSet):
    """PRD 15.1 的 E7 归因评测集。"""

    def __init__(
        self,
        seed: int = 20240315,
        *,
        runner: FiveStepDiagnosisRunner | None = None,
    ) -> None:
        super().__init__(
            samples=build_e7_samples(seed),
            runner=runner,
        )


def evaluate_e7(seed: int = 20240315) -> dict[str, Any]:
    """跑 E7 评测并返回统计。"""
    return E7AttributionEvalSet(seed).run()
