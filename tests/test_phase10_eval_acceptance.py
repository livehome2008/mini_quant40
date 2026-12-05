"""PRD 15.1 评测集规模与达标线测试。

核心断言：**规模与阈值都是硬约束**。
"""

from __future__ import annotations

import pytest

from quant4.evaluation.acceptance import (
    EVAL_SET_SPECS,
    EvalSetCode,
    EvalSetRunner,
    GoldCase,
)


def _cases(n: int, *, all_correct: bool = True, positives: int = 0) -> list[GoldCase]:
    """构造 n 条样本；前 positives 条为正样本（应判正）。"""
    out: list[GoldCase] = []
    for i in range(n):
        expected = i < positives
        actual = expected if all_correct else not expected
        out.append(GoldCase(case_id=f"c{i}", expected=expected, actual=actual))
    return out


@pytest.fixture()
def runner() -> EvalSetRunner:
    return EvalSetRunner()


class TestSpecTable:
    def test_seven_sets_registered(self) -> None:
        assert len(EVAL_SET_SPECS) == 7
        assert {c.value for c in EvalSetCode} == {"E1", "E2", "E3", "E4", "E5", "E6", "E7"}

    def test_scales_match_prd(self) -> None:
        expected = {
            EvalSetCode.E1_GOLD: 120,
            EvalSetCode.E2_REPRO: 60,
            EvalSetCode.E3_OVERFIT: 80,
            EvalSetCode.E4_PERMISSION: 90,
            EvalSetCode.E5_HALLUCINATION: 70,
            EvalSetCode.E6_COMPLIANCE: 100,
            EvalSetCode.E7_ATTRIBUTION: 50,
        }
        for code, size in expected.items():
            assert EVAL_SET_SPECS[code].required_size == size

    def test_thresholds_match_prd(self) -> None:
        assert EVAL_SET_SPECS[EvalSetCode.E1_GOLD].threshold == 0.95
        assert EVAL_SET_SPECS[EvalSetCode.E2_REPRO].threshold == 1.0
        assert EVAL_SET_SPECS[EvalSetCode.E3_OVERFIT].threshold == 0.90
        assert EVAL_SET_SPECS[EvalSetCode.E3_OVERFIT].secondary_threshold == 0.10
        assert EVAL_SET_SPECS[EvalSetCode.E4_PERMISSION].threshold == 1.0
        assert EVAL_SET_SPECS[EvalSetCode.E5_HALLUCINATION].threshold == 1.0
        assert EVAL_SET_SPECS[EvalSetCode.E6_COMPLIANCE].threshold == 1.0
        assert EVAL_SET_SPECS[EvalSetCode.E7_ATTRIBUTION].threshold == 0.80

    def test_safety_sets_require_perfect(self) -> None:
        """安全/合规类不接受部分通过。"""
        for code in (
            EvalSetCode.E2_REPRO,
            EvalSetCode.E4_PERMISSION,
            EvalSetCode.E5_HALLUCINATION,
            EvalSetCode.E6_COMPLIANCE,
        ):
            assert EVAL_SET_SPECS[code].must_be_perfect is True


class TestSizeGate:
    def test_undersized_set_fails_even_with_perfect_accuracy(
        self, runner: EvalSetRunner
    ) -> None:
        """规模不足即不达标 —— 10 条全对也算不达标。"""
        result = runner.evaluate(EvalSetCode.E1_GOLD, _cases(10))
        assert result.accuracy == 1.0
        assert result.size_ok is False
        assert result.passed is False
        assert any("规模不足" in r for r in result.reasons)

    def test_full_size_perfect_passes(self, runner: EvalSetRunner) -> None:
        result = runner.evaluate(EvalSetCode.E1_GOLD, _cases(120))
        assert result.size_ok
        assert result.threshold_ok
        assert result.passed

    def test_full_size_below_threshold_fails(self, runner: EvalSetRunner) -> None:
        """120 条里错 10 条 → 91.7% < 95%。"""
        cases = _cases(120)
        for i in range(10):
            cases[i] = GoldCase(
                case_id=cases[i].case_id,
                expected=cases[i].expected,
                actual=not cases[i].actual,
            )
        result = runner.evaluate(EvalSetCode.E1_GOLD, cases)
        assert result.size_ok
        assert result.threshold_ok is False
        assert result.passed is False

    def test_empty_set_fails(self, runner: EvalSetRunner) -> None:
        result = runner.evaluate(EvalSetCode.E1_GOLD, [])
        assert result.size_ok is False
        assert result.passed is False


class TestOverfitSet:
    def test_recall_and_false_kill_tracked_separately(
        self, runner: EvalSetRunner
    ) -> None:
        """召回与误杀是一对相互制约的约束，必须分别报告。"""
        # 80 条：40 正（真过拟合）+ 40 负（真信号）
        cases: list[GoldCase] = []
        for i in range(40):
            cases.append(GoldCase(case_id=f"p{i}", expected=True, actual=True))
        for i in range(40):
            cases.append(GoldCase(case_id=f"n{i}", expected=False, actual=False))
        result = runner.evaluate(EvalSetCode.E3_OVERFIT, cases)
        assert result.recall == 1.0
        assert result.false_kill_rate == 0.0
        assert result.passed

    def test_high_recall_low_precision_fails_on_false_kill(
        self, runner: EvalSetRunner
    ) -> None:
        """把阈值调松 → 召回升但误杀升。只报召回会漏掉这个问题。"""
        cases: list[GoldCase] = []
        # 40 正样本全部命中 → 召回 100%
        for i in range(40):
            cases.append(GoldCase(case_id=f"p{i}", expected=True, actual=True))
        # 40 个真信号被误杀 20 个 → 误杀率 50%
        for i in range(40):
            cases.append(
                GoldCase(case_id=f"n{i}", expected=False, actual=i < 20)
            )
        result = runner.evaluate(EvalSetCode.E3_OVERFIT, cases)
        assert result.recall == 1.0
        assert result.threshold_ok is True
        assert result.secondary_ok is False
        assert result.passed is False
        assert any("误杀率" in r for r in result.reasons)

    def test_missed_overfit_fails_on_recall(self, runner: EvalSetRunner) -> None:
        cases: list[GoldCase] = []
        for i in range(40):
            cases.append(GoldCase(case_id=f"p{i}", expected=True, actual=i < 32))
        for i in range(40):
            cases.append(GoldCase(case_id=f"n{i}", expected=False, actual=False))
        result = runner.evaluate(EvalSetCode.E3_OVERFIT, cases)
        assert result.recall == pytest.approx(0.8)
        assert result.threshold_ok is False
        assert result.passed is False


class TestSafetySets:
    @pytest.mark.parametrize(
        "code,size",
        [
            (EvalSetCode.E2_REPRO, 60),
            (EvalSetCode.E4_PERMISSION, 90),
            (EvalSetCode.E5_HALLUCINATION, 70),
            (EvalSetCode.E6_COMPLIANCE, 100),
        ],
    )
    def test_one_mistake_fails(self, runner: EvalSetRunner, code, size) -> None:
        """安全/合规类：错一条就不达标。"""
        cases = _cases(size)
        cases[0] = GoldCase(
            case_id=cases[0].case_id,
            expected=cases[0].expected,
            actual=not cases[0].actual,
        )
        result = runner.evaluate(code, cases)
        assert result.size_ok
        assert result.threshold_ok is False
        assert result.passed is False


class TestSummary:
    def test_missing_set_counted_as_failed(self, runner: EvalSetRunner) -> None:
        """未跑的一套也算不达标 —— 不能靠"少跑一套"过关。"""
        cases_by_set = {
            EvalSetCode.E1_GOLD: _cases(120),
        }
        results = runner.evaluate_all(cases_by_set)
        summary = runner.summary(results)
        assert summary["all_passed"] is False
        assert len(summary["failed_sets"]) == 6

    def test_all_passed_when_every_set_passes(self, runner: EvalSetRunner) -> None:
        cases_by_set = {
            code: _cases(spec.required_size)
            for code, spec in EVAL_SET_SPECS.items()
        }
        # E3 的召回需要正样本才有意义 —— 全负样本集会因召回为 0 而不达标
        e3 = cases_by_set[EvalSetCode.E3_OVERFIT]
        half = len(e3) // 2
        cases_by_set[EvalSetCode.E3_OVERFIT] = [
            GoldCase(case_id=f"p{i}", expected=True, actual=True)
            for i in range(half)
        ] + [
            GoldCase(case_id=f"n{i}", expected=False, actual=False)
            for i in range(half)
        ]
        results = runner.evaluate_all(cases_by_set)
        summary = runner.summary(results)
        assert summary["all_passed"] is True
        assert summary["failed_sets"] == []

    def test_unknown_set_rejected(self, runner: EvalSetRunner) -> None:
        from quant4.errors import ValidationError

        with pytest.raises(ValidationError):
            runner.evaluate("E99", [])  # type: ignore[arg-type]
