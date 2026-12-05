"""E7 归因评测集测试（PRD 15.1 · 50 条 · Top-1 ≥ 80% · 残差 ≤ 5% 占比 ≥ 95%）。

核心命题：
- **Top-1 与残差是两件不同的事** —— 分解完整 ≠ 归因正确；
- **多因并存必须敢说"不可分离"** —— 这是 E7 的核心；
- **"不跳步"与"可分离"不冲突** —— 传 severities 才启用可分离判断；
- **标注来自构造** —— 与诊断器行为无关。
"""

from __future__ import annotations

from quant4.evaluation.acceptance import build_e7_gold_cases, evaluate_e7
from quant4.evaluation.attribution_e7 import (
    AttributionEvalSet,
    E7AttributionEvalSet,
    build_e7_samples,
    evaluate_e7 as eval_e7,
)
from quant4.harness.diagnosis import (
    UNATTRIBUTABLE,
    DiagnosisStep,
    FiveStepDiagnosisRunner,
)


class TestSampleStructure:
    def test_total_is_50(self) -> None:
        """PRD 15.1：50 条。"""
        assert len(build_e7_samples()) == 50

    def test_ten_multi_cause_samples(self) -> None:
        """PRD 15.1：含 10 条"多因并存"。"""
        multi = [s for s in build_e7_samples() if s.is_multi_cause]
        assert len(multi) == 10

    def test_forty_single_cause_samples(self) -> None:
        single = [s for s in build_e7_samples() if not s.is_multi_cause]
        assert len(single) == 40

    def test_all_five_root_causes_covered(self) -> None:
        """五个根因都要有 —— 少一个就有一整块没测。"""
        causes = {
            s.expected_root_cause
            for s in build_e7_samples()
            if s.expected_root_cause
        }
        assert causes == {"data", "factor", "portfolio", "execution", "market"}

    def test_deterministic(self) -> None:
        a = [s.to_dict() for s in build_e7_samples(7)]
        b = [s.to_dict() for s in build_e7_samples(7)]
        assert a == b

    def test_sample_ids_unique(self) -> None:
        ids = [s.sample_id for s in build_e7_samples()]
        assert len(set(ids)) == len(ids)

    def test_multi_cause_has_equal_severities(self) -> None:
        """**多因并存样本的 severity 必须相当** ——
        否则它就退化成单因，那 10 条就白测了。"""
        for s in build_e7_samples():
            if s.is_multi_cause:
                values = list(s.severities.values())
                assert len(set(values)) == 1, s.sample_id


class TestTop1Accuracy:
    def test_meets_top1_target(self) -> None:
        """PRD 15.1：Agent 级 Top-1 ≥ 80%。"""
        r = eval_e7()
        assert r["top1_accuracy"] >= 0.80, r["top1_misses"]
        assert r["meets_top1_target"] is True

    def test_no_misses(self) -> None:
        r = eval_e7()
        assert r["top1_misses"] == []

    def test_residual_target(self) -> None:
        """PRD 15.1：残差 ≤ 5% 的占比 ≥ 95%。"""
        r = eval_e7()
        assert r["residual_within_5pct_rate"] >= 0.95
        assert r["meets_residual_target"] is True

    def test_stable_across_seeds(self) -> None:
        for seed in (1, 7, 42, 101, 999, 31337, 777):
            r = eval_e7(seed)
            assert r["meets_top1_target"] is True, seed
            assert r["meets_multi_target"] is True, seed
            assert r["meets_residual_target"] is True, seed


class TestMultiCauseCapability:
    """**执行器必须能说"不可分离"** —— E7 的核心能力。"""

    def test_equal_severities_marks_unattributable(self) -> None:
        runner = FiveStepDiagnosisRunner()
        o = runner.diagnose(
            strategy_id="s1",
            data_ok=False, factor_ok=False,
            portfolio_ok=True, execution_ok=True, market_ok=True,
            severities={"data": 1.0, "factor": 1.0},
        )
        assert o.unattributable is True
        assert o.root_cause_step is None
        assert o.root_cause == UNATTRIBUTABLE

    def test_dominant_severity_still_gives_top1(self) -> None:
        """**有主因时仍要给 Top-1** ——
        否则会把"主因 10 倍于次因"也当成不可分离，太保守。"""
        runner = FiveStepDiagnosisRunner()
        o = runner.diagnose(
            strategy_id="s1",
            data_ok=False, factor_ok=False,
            portfolio_ok=True, execution_ok=True, market_ok=True,
            severities={"data": 10.0, "factor": 1.0},
        )
        assert o.unattributable is False
        assert o.root_cause_step is DiagnosisStep.DATA

    def test_single_failure_never_unattributable(self) -> None:
        """只有一步坏时**不存在分离问题** —— 即使 severity 很低。"""
        runner = FiveStepDiagnosisRunner()
        o = runner.diagnose(
            strategy_id="s1",
            data_ok=True, factor_ok=False,
            portfolio_ok=True, execution_ok=True, market_ok=True,
            severities={"factor": 0.001},
        )
        assert o.unattributable is False
        assert o.root_cause_step is DiagnosisStep.FACTOR

    def test_without_severities_behavior_unchanged(self) -> None:
        """**不传 severities 就保持原行为** —— 第一个失败即根因。

        这是关键的兼容性保证：
        PRD 18.2 的"固定顺序，不许跳步"仍然成立，
        现有调用方的语义不变。
        """
        runner = FiveStepDiagnosisRunner()
        o = runner.diagnose(
            strategy_id="s1",
            data_ok=True, factor_ok=True,
            portfolio_ok=False, portfolio_detail="风险预算击穿",
            execution_ok=False, execution_detail="滑点超标",
            market_ok=True,
        )
        assert o.root_cause_step is DiagnosisStep.PORTFOLIO
        assert o.unattributable is False

    def test_multi_cause_explanation_mentions_not_separable(self) -> None:
        """说明里要写清"不可分离"和涉及哪些环节。"""
        runner = FiveStepDiagnosisRunner()
        o = runner.diagnose(
            strategy_id="s1",
            data_ok=False, factor_ok=False,
            portfolio_ok=True, execution_ok=True, market_ok=True,
            severities={"data": 1.0, "factor": 1.0},
        )
        assert "不可分离" in o.explanation
        assert "data" in o.explanation
        assert "factor" in o.explanation

    def test_multi_cause_remediation_suggests_isolation(self) -> None:
        """不可分离时**不能给"改这里"的建议** —— 要建议隔离实验。"""
        runner = FiveStepDiagnosisRunner()
        o = runner.diagnose(
            strategy_id="s1",
            data_ok=False, factor_ok=False,
            portfolio_ok=True, execution_ok=True, market_ok=True,
            severities={"data": 1.0, "factor": 1.0},
        )
        assert "隔离" in o.remediation or "研究议题" in o.remediation

    def test_multi_cause_records_all_findings(self) -> None:
        """五步**都查了**（没跳步），失败步骤都要留痕。"""
        runner = FiveStepDiagnosisRunner()
        o = runner.diagnose(
            strategy_id="s1",
            data_ok=False, factor_ok=False,
            portfolio_ok=True, execution_ok=True, market_ok=True,
            severities={"data": 1.0, "factor": 1.0},
        )
        assert "data" in o.step_findings
        assert "factor" in o.step_findings

    def test_separability_ratio_configurable(self) -> None:
        runner = FiveStepDiagnosisRunner(separability_ratio=1.0)
        # 1.0 / 1.0 时 1.0 >= 1.0*1.0 成立 → 有主因 → 给 Top-1
        o = runner.diagnose(
            strategy_id="s1",
            data_ok=False, factor_ok=False,
            portfolio_ok=True, execution_ok=True, market_ok=True,
            severities={"data": 1.0, "factor": 1.0},
        )
        assert o.unattributable is False


class TestEvaluationMetrics:
    def test_multi_cause_correct_rate_is_100pct(self) -> None:
        """多因并存必须 100% 识别出"不可分离"。"""
        r = eval_e7()
        assert r["multi_cause_correct_rate"] == 1.0, r["multi_cause_failures"]
        assert r["meets_multi_target"] is True

    def test_no_hard_picking_on_multi_cause(self) -> None:
        """**一条都不许硬选 Top-1**。"""
        r = eval_e7()
        assert r["hard_picked_on_multi_cause"] == 0

    def test_reports_provenance_caveat(self) -> None:
        r = eval_e7()
        assert r["provenance"] == "synthetic"
        assert "真实历史失效" in r["caveat"]


class TestAcceptanceIntegration:
    def test_evaluate_e7_passes_acceptance(self) -> None:
        r = evaluate_e7()
        assert r.size_ok is True
        assert r.threshold_ok is True
        assert r.secondary_ok is True
        assert r.reasons == []

    def test_gold_cases_size_is_50(self) -> None:
        assert len(build_e7_gold_cases()) == 50

    def test_multi_cause_gold_cases_require_unattributable(self) -> None:
        """多因并存的金标**必须要求标记不可分离**。"""
        cases = build_e7_gold_cases()
        multi = [c for c in cases if c.category == "multi_cause"]
        assert len(multi) == 10
        for c in multi:
            assert "不可分离" in c.note

    def test_acceptance_spec_matches_prd(self) -> None:
        from quant4.evaluation.acceptance import get_spec

        spec = get_spec("E7")
        assert spec.required_size == 50
        assert spec.threshold == 0.80
        assert spec.secondary_threshold == 0.95
