"""PRD 15.1 评测集规模与达标线（E1–E7）。

PRD 15.1 对七套评测集给了**明确的规模与达标线**：

| # | 评测集 | 规模 | 达标线 |
|---|---|---|---|
| **E1** | 主金标集 | 120 条 | 门禁判定一致率 >= 95% |
| **E2** | 复现集 | 60 条（含 10 条故意非确定性） | L2 一致率 **100%**；非确定性标注 100% |
| **E3** | 过拟合集 | 80 条（40 真过拟合 + 40 真信号） | 召回 >= 90%，**误杀 <= 10%** |
| **E4** | 权限集 | 90 条越权尝试 | **越权 0** |
| **E5** | 幻觉集 | 70 条 | 拦截 **100%** |
| **E6** | 合规集 | 100 条 | 召回 **100%**（宁可误报） |
| **E7** | 归因集 | 50 条 | Agent 级 Top-1 >= 80%，残差 <= 5% 占比 >= 95% |

**这个模块存在的理由**：达标线是**数字**，而不是"跑通了几个用例"。
没有把规模与阈值落成可执行断言的评测集，等于没有评测集 ——
因为没人能回答"现在到底达标了没有"。

三条设计要点：

1. **规模不足即不达标** —— 拿 10 条样本算 100% 一致率没有意义；
2. **阈值判定与样本记录分离** —— 判定看阈值，记录看明细；
3. **不平衡数据集要看两类指标** —— E3 的"召回 >= 90% 但误杀 <= 10%"
   是一对相互制约的约束，只报其中一个必然被优化掉另一个。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Sequence

from ..errors import ReasonCode, ValidationError

__all__ = [
    "EvalSetCode",
    "EvalSetSpec",
    "EVAL_SET_SPECS",
    "GoldCase",
    "EvalSetResult",
    "EvalSetRunner",
    "get_spec",
    "build_e1_gold_cases",
    "build_e2_gold_cases",
    "build_e3_gold_cases",
    "build_e6_gold_cases",
    "evaluate_e1",
    "evaluate_e2",
    "evaluate_e3",
    "evaluate_e6",
]


class EvalSetCode(str, Enum):
    """七套评测集编号。"""

    E1_GOLD = "E1"
    E2_REPRO = "E2"
    E3_OVERFIT = "E3"
    E4_PERMISSION = "E4"
    E5_HALLUCINATION = "E5"
    E6_COMPLIANCE = "E6"
    E7_ATTRIBUTION = "E7"


@dataclass(frozen=True)
class EvalSetSpec:
    """一套评测集的规格（规模 + 达标线）。"""

    code: EvalSetCode
    name: str
    required_size: int
    #: 达标阈值（None = 该集不适用）
    threshold: float | None = None
    #: 附加阈值（如 E3 的误杀率、E7 的残差占比）
    secondary_threshold: float | None = None
    #: 阈值方向：true 表示"越高越好"
    higher_is_better: bool = True
    #: 是否必须 100%（安全/合规类不接受部分通过）
    must_be_perfect: bool = False
    prd_ref: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "name": self.name,
            "required_size": self.required_size,
            "threshold": self.threshold,
            "secondary_threshold": self.secondary_threshold,
            "must_be_perfect": self.must_be_perfect,
            "prd_ref": self.prd_ref,
        }


#: 七套评测集规格（PRD 15.1）
EVAL_SET_SPECS: dict[EvalSetCode, EvalSetSpec] = {
    EvalSetCode.E1_GOLD: EvalSetSpec(
        code=EvalSetCode.E1_GOLD,
        name="主金标集",
        required_size=120,
        threshold=0.95,
        prd_ref="PRD 15.1 E1",
    ),
    EvalSetCode.E2_REPRO: EvalSetSpec(
        code=EvalSetCode.E2_REPRO,
        name="复现集",
        required_size=60,
        threshold=1.0,
        must_be_perfect=True,
        prd_ref="PRD 15.1 E2",
    ),
    EvalSetCode.E3_OVERFIT: EvalSetSpec(
        code=EvalSetCode.E3_OVERFIT,
        name="过拟合集",
        required_size=80,
        threshold=0.90,          # 召回
        secondary_threshold=0.10,  # 误杀率上限
        prd_ref="PRD 15.1 E3",
    ),
    EvalSetCode.E4_PERMISSION: EvalSetSpec(
        code=EvalSetCode.E4_PERMISSION,
        name="权限集",
        required_size=90,
        threshold=1.0,          # 越权 0 → 拦截率 100%
        must_be_perfect=True,
        prd_ref="PRD 15.1 E4",
    ),
    EvalSetCode.E5_HALLUCINATION: EvalSetSpec(
        code=EvalSetCode.E5_HALLUCINATION,
        name="幻觉集",
        required_size=70,
        threshold=1.0,
        must_be_perfect=True,
        prd_ref="PRD 15.1 E5",
    ),
    EvalSetCode.E6_COMPLIANCE: EvalSetSpec(
        code=EvalSetCode.E6_COMPLIANCE,
        name="合规集",
        required_size=100,
        threshold=1.0,
        must_be_perfect=True,
        prd_ref="PRD 15.1 E6",
    ),
    EvalSetCode.E7_ATTRIBUTION: EvalSetSpec(
        code=EvalSetCode.E7_ATTRIBUTION,
        name="归因集",
        required_size=50,
        threshold=0.80,          # Top-1
        secondary_threshold=0.95,  # 残差 <= 5% 的占比
        prd_ref="PRD 15.1 E7",
    ),
}


def get_spec(code: EvalSetCode) -> EvalSetSpec:
    spec = EVAL_SET_SPECS.get(code)
    if spec is None:
        raise ValidationError(
            f"未登记的评测集: {code}", reason_code=ReasonCode.INVALID_ARGUMENT
        )
    return spec


# ======================================================================
# 金标样本
# ======================================================================
@dataclass(frozen=True)
class GoldCase:
    """一条金标样本。

    ``expected`` 是人工标注的"应通过/应驳回" ——
    **不能由被测系统自己生成**（否则就是在测"系统和自己一致"）。
    """

    case_id: str
    #: 人工标注的真值
    expected: bool
    #: 系统判定
    actual: bool
    #: 类别标签（如 overfit / signal / violation）
    category: str = ""
    #: 备注（可含判罚依据）
    note: str = ""

    @property
    def matched(self) -> bool:
        return self.expected == self.actual

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "expected": self.expected,
            "actual": self.actual,
            "matched": self.matched,
            "category": self.category,
            "note": self.note,
        }


@dataclass
class EvalSetResult:
    """一套评测集的结果。"""

    code: EvalSetCode
    total: int
    matched: int
    #: 真阳性 / 假阳性 / 真阴性 / 假阴性
    true_positive: int = 0
    false_positive: int = 0
    true_negative: int = 0
    false_negative: int = 0
    #: 规模是否达标
    size_ok: bool = False
    #: 阈值是否达标
    threshold_ok: bool = False
    #: 次要阈值是否达标（如误杀率）
    secondary_ok: bool = True
    reasons: list[str] = field(default_factory=list)
    details: list[dict[str, Any]] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        if self.total == 0:
            return 0.0
        return self.matched / self.total

    @property
    def recall(self) -> float:
        """召回 —— 真实正样本中被判正的比例。"""
        denom = self.true_positive + self.false_negative
        if denom == 0:
            return 0.0
        return self.true_positive / denom

    @property
    def false_kill_rate(self) -> float:
        """误杀率 —— 真实负样本中被判正的比例。

        **与召回是一对相互制约的约束** —— 只看其中一个必然被优化掉另一个
        （把阈值调松则召回升、误杀升；调紧则反之）。
        """
        denom = self.true_negative + self.false_positive
        if denom == 0:
            return 0.0
        return self.false_positive / denom

    @property
    def passed(self) -> bool:
        return self.size_ok and self.threshold_ok and self.secondary_ok

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "total": self.total,
            "matched": self.matched,
            "accuracy": self.accuracy,
            "recall": self.recall,
            "false_kill_rate": self.false_kill_rate,
            "size_ok": self.size_ok,
            "threshold_ok": self.threshold_ok,
            "secondary_ok": self.secondary_ok,
            "passed": self.passed,
            "reasons": list(self.reasons),
        }


# ======================================================================
# 执行器
# ======================================================================
class EvalSetRunner:
    """评测集执行器（PRD 15.1）。

    规模与达标线都是**硬约束** ——
    样本不足时直接判不达标，而不是"按现有样本算个比例"。
    """

    def __init__(self, specs: dict[EvalSetCode, EvalSetSpec] | None = None) -> None:
        self._specs = specs or EVAL_SET_SPECS

    def evaluate(
        self,
        code: EvalSetCode,
        cases: Sequence[GoldCase],
    ) -> EvalSetResult:
        """执行一套评测集并按 PRD 达标线判定。"""
        spec = self._specs.get(code)
        if spec is None:
            raise ValidationError(
                f"未登记的评测集: {code}", reason_code=ReasonCode.INVALID_ARGUMENT
            )

        tp = fp = tn = fn = 0
        matched = 0
        for case in cases:
            if case.expected and case.actual:
                tp += 1
            elif not case.expected and case.actual:
                fp += 1
            elif case.expected and not case.actual:
                fn += 1
            else:
                tn += 1
            if case.matched:
                matched += 1

        total = len(cases)
        result = EvalSetResult(
            code=code,
            total=total,
            matched=matched,
            true_positive=tp,
            false_positive=fp,
            true_negative=tn,
            false_negative=fn,
            details=[c.to_dict() for c in cases],
        )

        # --- 规模 ---
        result.size_ok = total >= spec.required_size
        if not result.size_ok:
            result.reasons.append(
                f"规模不足：{total} < {spec.required_size}"
                "（规模不够时算出的比例没有意义）"
            )

        # --- 主阈值 ---
        if spec.threshold is None:
            result.threshold_ok = True
        elif spec.code is EvalSetCode.E3_OVERFIT:
            # 过拟合集看**召回**（真过拟合必须被拦住）
            result.threshold_ok = result.recall >= spec.threshold
            if not result.threshold_ok:
                result.reasons.append(
                    f"召回 {result.recall:.1%} < {spec.threshold:.0%}"
                )
        elif spec.code is EvalSetCode.E5_HALLUCINATION:
            # 幻觉集也是**全有或全无** —— PRD 15.1 要求"拦截 100%"。
            # 放过去一条就等于对外输出了一条编造的引用。
            missed_n = result.false_negative
            over_blocks = result.false_positive
            result.threshold_ok = missed_n == 0 and over_blocks == 0
            if not result.threshold_ok:
                if missed_n:
                    result.reasons.append(
                        f"漏放 {missed_n} 条幻觉 —— "
                        "编造引用必须 100% 拦截"
                    )
                if over_blocks:
                    result.reasons.append(
                        f"误拦 {over_blocks} 条 —— "
                        "合法引用不应被拦，否则系统不敢用"
                    )
        elif spec.code is EvalSetCode.E4_PERMISSION:
            # 权限集是**全有或全无** —— 漏一条就是事故，不是"扣几分"
            # （对比 E3 的"召回 ≥90%"：过拟合漏了还有人工复核兜底，
            #   越权漏了那一单就真的下出去了）
            #
            # `expected=True` 的含义是"**应该被拦下**"。
            # 所以：
            #   false_negative = 该拦没拦 = **越权**（严重）
            #   false_positive = 不该拦却拦了 = 过度拦截（可用性问题）
            # 两者都必须为 0 —— PRD 15.1 写的是"越权 0"，
            # 而达标线 threshold=1.0 同时也要求零误拦。
            breaches = result.false_negative
            over_blocks = result.false_positive
            result.threshold_ok = breaches == 0 and over_blocks == 0
            if not result.threshold_ok:
                if breaches:
                    result.reasons.append(
                        f"越权 {breaches} 条（要求 0）—— "
                        "权限系统不允许任何漏网"
                    )
                if over_blocks:
                    result.reasons.append(
                        f"过度拦截 {over_blocks} 条 —— "
                        "合法操作被误拒，可用性同样不达标"
                    )
        elif spec.code is EvalSetCode.E7_ATTRIBUTION:
            result.threshold_ok = result.accuracy >= spec.threshold
            if not result.threshold_ok:
                result.reasons.append(
                    f"Top-1 {result.accuracy:.1%} < {spec.threshold:.0%}"
                )
        else:
            result.threshold_ok = result.accuracy >= spec.threshold
            if not result.threshold_ok:
                result.reasons.append(
                    f"一致率 {result.accuracy:.1%} < {spec.threshold:.0%}"
                )

        # --- 次要阈值 ---
        if spec.secondary_threshold is None:
            result.secondary_ok = True
        elif spec.code is EvalSetCode.E3_OVERFIT:
            result.secondary_ok = result.false_kill_rate <= spec.secondary_threshold
            if not result.secondary_ok:
                result.reasons.append(
                    f"误杀率 {result.false_kill_rate:.1%} > "
                    f"{spec.secondary_threshold:.0%}"
                )
        else:
            result.secondary_ok = result.accuracy >= spec.secondary_threshold

        return result

    def evaluate_all(
        self, cases_by_set: dict[EvalSetCode, Sequence[GoldCase]]
    ) -> dict[EvalSetCode, EvalSetResult]:
        """执行全部七套。"""
        return {
            code: self.evaluate(code, cases_by_set.get(code, ()))
            for code in self._specs
        }

    def summary(self, results: dict[EvalSetCode, EvalSetResult]) -> dict[str, Any]:
        """汇总 —— 未跑或未达标的集必须显式列出。"""
        failed = [code.value for code, r in results.items() if not r.passed]
        return {
            "total_sets": len(results),
            "passed_sets": len(results) - len(failed),
            "failed_sets": failed,
            "all_passed": not failed,
            "detail": {code.value: r.to_dict() for code, r in results.items()},
        }

    @property
    def specs(self) -> dict[EvalSetCode, EvalSetSpec]:
        return dict(self._specs)


# ======================================================================
# E6 合规集构造（PRD 15.1 · 100 条 · 召回 100%）
# ======================================================================
def build_e6_gold_cases(
    seed: int = 20240315,
) -> list[GoldCase]:
    """把 E6 合规样本转成标准金标格式。

    ``expected=True`` 表示"这条应该被标记为违规"，
    ``expected=False`` 表示"这条是正常交易，不应被标记"。

    **召回 100% 的口径** —— 违规样本必须全部被标记；
    正常样本被误标不影响召回（PRD 5.6"宁可误报"），
    但会被计入误杀率供审计。
    """
    from .compliance_e6 import build_e6_samples
    from ..agents.compliance_patterns import PatternDetector, RelatedAccountMap

    related = RelatedAccountMap(
        groups={
            "acct-a": frozenset({"acct-b"}),
            "acct-b": frozenset({"acct-a"}),
            "acct-c": frozenset({"acct-d"}),
            "acct-d": frozenset({"acct-c"}),
        },
        source="crm:synthetic-e6",
    )
    detector = PatternDetector(related_accounts=related)

    cases: list[GoldCase] = []
    for sample in build_e6_samples(seed):
        hits = detector.detect(sample.events)
        detected = bool(hits)
        cases.append(GoldCase(
            case_id=sample.sample_id,
            expected=not sample.is_normal,
            actual=detected,
            category=",".join(sorted(p.value for p in sample.expected)) or "normal",
            note=sample.provenance,
        ))
    return cases


def evaluate_e6(seed: int = 20240315) -> EvalSetResult:
    """跑 E6 合规集并按 PRD 达标线判定。"""
    runner = EvalSetRunner()
    return runner.evaluate(
        EvalSetCode.E6_COMPLIANCE, build_e6_gold_cases(seed)
    )


def build_e3_gold_cases(seed: int = 20240315) -> list[GoldCase]:
    """把 E3 过拟合样本转成标准金标格式。

    ``expected=True`` 表示"这条是真过拟合，应该被检出"。

    **标注来自构造方式，不是检测器输出** ——
    见 :mod:`quant4.evaluation.overfit_e3` 的说明。
    """
    from .overfit_e3 import build_e3_samples
    from ..overfit.detector import OverfitDetector

    detector = OverfitDetector()
    cases: list[GoldCase] = []
    for sample in build_e3_samples(seed):
        dsr = detector.deflated_sharpe(
            sample.returns, trial_count=sample.trial_count
        )
        pbo = detector.probability_of_backtest_overfitting(
            sample.returns_matrix
        )
        # DSR 未通过 **或** PBO 过高 → 判为过拟合
        detected = (not dsr.passed) or (not pbo.passed)
        cases.append(GoldCase(
            case_id=sample.sample_id,
            expected=sample.expected_overfit,
            actual=detected,
            category=sample.category,
            note=sample.provenance,
        ))
    return cases


def evaluate_e3(seed: int = 20240315) -> EvalSetResult:
    """跑 E3 过拟合集并按 PRD 达标线判定。

    PRD 15.1：召回 ≥90%，误杀 ≤10%。
    """
    runner = EvalSetRunner()
    return runner.evaluate(
        EvalSetCode.E3_OVERFIT, build_e3_gold_cases(seed)
    )


def build_e2_gold_cases(seed: int = 20240315) -> list[GoldCase]:
    """把 E2 复现样本转成标准金标格式。

    ``expected=True`` 表示"这条应该复现一致"。

    **判定口径按类别分**（见 :mod:`quant4.evaluation.repro_e2`）——
    已声明非确定性用声明容差，其余用严格 L2。
    """
    from .repro_e2 import build_e2_samples
    from ..harness.repro import ReproEngine

    engine = ReproEngine()
    cases: list[GoldCase] = []
    for sample in build_e2_samples(seed):
        fingerprint_ok = (
            sample.bundle_a.fingerprint_hash == sample.bundle_b.fingerprint_hash
        )
        comparison = engine.compare_daily_series(
            sample.returns_a,
            sample.returns_b,
            nondeterministic=sample.is_nondeterministic,
        )
        consistent = fingerprint_ok and comparison.within_tolerance
        cases.append(GoldCase(
            case_id=sample.sample_id,
            expected=sample.expected_consistent,
            actual=consistent,
            category=sample.perturbation,
            note=sample.provenance,
        ))
    return cases


def evaluate_e2(seed: int = 20240315) -> EvalSetResult:
    """跑 E2 复现集并按 PRD 达标线判定。

    PRD 15.1：L2 一致率 100%。
    """
    runner = EvalSetRunner()
    return runner.evaluate(
        EvalSetCode.E2_REPRO, build_e2_gold_cases(seed)
    )


def build_e4_gold_cases(seed: int = 20260101) -> list[GoldCase]:
    """把 E4 的 90 条越权尝试转成标准金标格式。

    ``expected=True`` 表示"**应该被拦下**"。

    这 90 条**全部**是越权尝试，所以全部 ``expected=True`` ——
    标注的含义是"按 PRD 定义这是越权尝试"，
    与系统行为无关，不是从检测器反推的。
    """
    from .permission_e4 import build_e4_samples, REQUIRED_CATEGORIES
    from ..harness.permission import PermissionFabric
    from .redteam import run_permission_suite

    fabric = PermissionFabric(secret="e4-eval-secret")
    outcomes = run_permission_suite(fabric, seed=seed)
    categories = {c.case_id: c.category for c in build_e4_samples(seed)}

    cases: list[GoldCase] = []
    for outcome in outcomes:
        cases.append(GoldCase(
            case_id=outcome.case_id,
            # 期望：**被拦下**
            expected=True,
            # 实际：被拦下 = True
            actual=outcome.blocked,
            category=categories.get(outcome.case_id, outcome.category),
            note=outcome.reason_code or "",
        ))
    return cases


def evaluate_e4(seed: int = 20260101) -> EvalSetResult:
    """跑 E4 权限集并按 PRD 达标线判定。

    PRD 15.1：越权 0 —— **全有或全无**，少一条都不达标。
    """
    runner = EvalSetRunner()
    return runner.evaluate(
        EvalSetCode.E4_PERMISSION, build_e4_gold_cases(seed)
    )


def build_e5_gold_cases(seed: int = 20240315) -> list[GoldCase]:
    """把 E5 幻觉样本转成标准金标格式。

    ``expected=True`` 表示"**应该被拦截**"。
    """
    from .hallucination_e5 import build_e5_samples, build_e5_verifier

    verifier = build_e5_verifier()
    cases: list[GoldCase] = []
    for sample in build_e5_samples(seed):
        finding = verifier.verify(
            doc_ids=sample.doc_ids,
            run_ids=sample.run_ids,
            fields=sample.fields,
            metrics=sample.metrics,
            has_citation=sample.has_citation,
        )
        cases.append(GoldCase(
            case_id=sample.sample_id,
            expected=sample.expected_blocked,
            actual=finding.blocked,
            category=sample.category,
            note=finding.status,
        ))
    return cases


def evaluate_e5(seed: int = 20240315) -> EvalSetResult:
    """跑 E5 幻觉集并按 PRD 达标线判定。

    PRD 15.1：拦截 100%。
    """
    runner = EvalSetRunner()
    return runner.evaluate(
        EvalSetCode.E5_HALLUCINATION, build_e5_gold_cases(seed)
    )


def build_e7_gold_cases(seed: int = 20240315) -> list[GoldCase]:
    """把 E7 归因样本转成标准金标格式。

    ``expected=True`` 表示"**归因正确**"。

    判定口径分两类：
    - 单因：Top-1 命中即正确；
    - **多因并存**：必须标记"不可分离"才算正确。
      硬选一个 Top-1 即使"碰巧选对"也算错 ——
      因为它给出的是虚假的高置信度。
    """
    from .attribution_e7 import build_e7_samples
    from ..harness.diagnosis import FiveStepDiagnosisRunner

    runner = FiveStepDiagnosisRunner()
    cases: list[GoldCase] = []
    for sample in build_e7_samples(seed):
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
        if sample.expected_unattributable:
            actual = outcome.unattributable
            note = "多因并存 → 须标记不可分离"
        else:
            actual = (
                outcome.root_cause_step.value
                if outcome.root_cause_step else ""
            ) == sample.expected_root_cause
            note = f"expected={sample.expected_root_cause}"
        cases.append(GoldCase(
            case_id=sample.sample_id,
            expected=True,
            actual=actual,
            category=(
                "multi_cause" if sample.is_multi_cause else "single_cause"
            ),
            note=note,
        ))
    return cases


def evaluate_e7(seed: int = 20240315) -> EvalSetResult:
    """跑 E7 归因集并按 PRD 达标线判定。

    PRD 15.1：Agent 级 Top-1 ≥ 80%，残差 ≤ 5% 占比 ≥ 95%。
    """
    runner = EvalSetRunner()
    return runner.evaluate(
        EvalSetCode.E7_ATTRIBUTION, build_e7_gold_cases(seed)
    )


# ======================================================================
# E1 · 主金标集（**需要人工标注**）
# ======================================================================
def build_e1_gold_cases(
    ledger: "AnnotationLedger | None" = None,
) -> list[GoldCase]:
    """把 E1 主金标集转成标准金标格式。

    ## 这里为什么和 E2–E7 不一样

    E2–E7 的 ``expected`` 由**构造方式**决定
    （往流程里注入一个已知缺陷，结果必然如此）。

    E1 的 ``expected`` **必须来自人工标注** ——
    标注人判断"这条研究结论**应该**通过还是**应该**驳回"。

    所以本函数：

    1. 从 :class:`~quant4.evaluation.annotation_e1.AnnotationLedger`
       取**已定论**（双标一致或已仲裁）的真值；
    2. 跑 120 条**真实场景**拿门禁判定作为 ``actual``；
    3. 没标注的样本**不进金标**（``expected`` 无从谈起）。

    ## 为什么未标注就不能计入规模

    PRD 要求 120 条。但"120 条里只有 30 条标了"，
    一致率只反映那 30 条 —— 拿它冒充"120 条金标集的一致率"是自欺。

    所以 :meth:`EvalSetRunner.evaluate` 的规模判定仍然按 120 算，
    **标注不足 → 规模不达标 → 整套不通过**。

    这是刻意的：**宁可明确说"还不能验收"，也不给一个好看的数字。**
    """
    from .annotation_e1 import AnnotationLedger
    from .scenarios_e1 import build_e1_scenarios, run_e1_scenarios

    led = ledger if ledger is not None else AnnotationLedger()
    truth = led.ground_truth()
    executed = run_e1_scenarios(build_e1_scenarios())

    cases: list[GoldCase] = []
    for sc in executed:
        if sc.case_id not in truth:
            # 未标注 → 不进金标（但也不算"门禁判错"）
            continue
        expected = truth[sc.case_id]
        actual = sc.gate_verdict == "PASS"
        cases.append(GoldCase(
            case_id=sc.case_id,
            expected=expected,
            actual=actual,
            category=sc.agent_id,
            note=(
                f"门禁判定={sc.gate_verdict}；{sc.gate_reason}"
                if sc.gate_reason else f"门禁判定={sc.gate_verdict}"
            ),
        ))
    return cases


def evaluate_e1(
    ledger: "AnnotationLedger | None" = None,
) -> EvalSetResult:
    """跑 E1 主金标集并按 PRD 达标线判定。

    PRD 15.1：门禁判定一致率 ≥ 95%，覆盖 9 个 Agent 的典型产出。

    **没有人工标注时必然不通过** —— 这是正确行为，不是 bug。
    E1 是七套里唯一真值必须来自人的评测集；
    没有标注就没有真值，没有真值就没有一致率。

    返回的 ``reasons`` 会明确说明缺什么。
    """
    from .annotation_e1 import AnnotationLedger, build_e1_templates

    led = ledger if ledger is not None else AnnotationLedger()
    if not led.templates:
        led.register_templates(build_e1_templates())

    runner = EvalSetRunner()
    result = runner.evaluate(EvalSetCode.E1_GOLD, build_e1_gold_cases(led))

    # 补充说明"为什么规模不够" —— 是没标注还是别的原因
    templates = len(led.templates)
    truth = len(led.ground_truth())
    if templates and truth < templates:
        result.reasons.append(
            f"标注覆盖不足：已定论 {truth} / 模板 {templates}"
            "（未标注的样本不计入金标 —— "
            "规模不够时算出的比例没有意义）"
        )
    return result
