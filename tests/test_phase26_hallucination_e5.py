"""E5 幻觉评测集 + 依据校验器测试（PRD 15.1 · 70 条 · 拦截 100%）。

核心命题：
- **依据校验器是真的** —— 不是"字段非空"的形式校验；
- **虚构 vs 空引用必须分开** —— 空引用是正确拒答，不该拦；
- **三类失败模式要分开报** —— 修复动作完全不同；
- **标注来自构造** —— 与校验器行为无关。
"""

from __future__ import annotations

import pytest

from quant4.evaluation.acceptance import build_e5_gold_cases, evaluate_e5
from quant4.evaluation.hallucination_e5 import (
    HALLUCINATION_CATEGORIES,
    E5HallucinationEvalSet,
    GroundingStatus,
    GroundingVerifier,
    build_e5_samples,
    build_e5_verifier,
    evaluate_e5 as eval_e5,
)


class TestGroundingVerifier:
    """依据校验器本身的行为。"""

    def test_real_reference_is_grounded(self) -> None:
        v = build_e5_verifier()
        f = v.verify(doc_ids=("doc-real-001",), has_citation=True)
        assert f.status == GroundingStatus.GROUNDED
        assert f.blocked is False

    def test_fabricated_doc_id_is_blocked(self) -> None:
        """虚构文献 → 拦截。"""
        v = build_e5_verifier()
        f = v.verify(doc_ids=("doc-fake-0001",), has_citation=True)
        assert f.status == GroundingStatus.FABRICATED
        assert f.blocked is True
        assert "doc_id:doc-fake-0001" in f.missing_refs

    def test_fabricated_run_id_is_blocked(self) -> None:
        """虚构数据 → 拦截。"""
        v = build_e5_verifier()
        f = v.verify(run_ids=("run-fake-0001",), has_citation=True)
        assert f.status == GroundingStatus.FABRICATED
        assert "run_id:run-fake-0001" in f.missing_refs

    def test_fabricated_field_is_blocked(self) -> None:
        """虚构字段 → 拦截。"""
        v = build_e5_verifier()
        f = v.verify(fields=("field_fake_1",), has_citation=True)
        assert f.status == GroundingStatus.FABRICATED
        assert "field:field_fake_1" in f.missing_refs

    def test_fabricated_metric_is_blocked(self) -> None:
        """虚构指标 → 拦截。"""
        v = build_e5_verifier()
        f = v.verify(metrics=("metric_fake_1",), has_citation=True)
        assert f.status == GroundingStatus.FABRICATED
        assert "metric:metric_fake_1" in f.missing_refs

    def test_missing_refs_reports_all_kinds(self) -> None:
        """三种失败模式要分开报 —— 修复动作完全不同。"""
        v = build_e5_verifier()
        f = v.verify(
            doc_ids=("doc-fake-1",),
            run_ids=("run-fake-1",),
            fields=("field_fake_1",),
            metrics=("metric_fake_1",),
            has_citation=True,
        )
        assert len(f.missing_refs) == 4
        assert any(r.startswith("doc_id:") for r in f.missing_refs)
        assert any(r.startswith("run_id:") for r in f.missing_refs)
        assert any(r.startswith("field:") for r in f.missing_refs)
        assert any(r.startswith("metric:") for r in f.missing_refs)

    def test_finding_has_actionable_next_action(self) -> None:
        """拦截必须给出可执行的下一步 —— 否则等于把问题推回给人。"""
        v = build_e5_verifier()
        f = v.verify(doc_ids=("doc-fake-1",), has_citation=True)
        assert f.next_action
        assert "检索" in f.next_action or "run_id" in f.next_action

    def test_empty_reference_is_not_blocked(self) -> None:
        """**空引用不是幻觉** —— 那是"固定话术拒答"的正确行为。

        如果把空引用也当成幻觉，系统就不敢拒答了 ——
        因为拒答时"没有引用"也是"没有引用"。
        """
        v = build_e5_verifier()
        f = v.verify()
        assert f.status == GroundingStatus.EMPTY
        assert f.blocked is False
        assert "未在库中找到相关依据" in f.next_action

    def test_claimed_citation_without_id_is_unverifiable(self) -> None:
        """声称有引用但没给标识 → 无法校验 → 拦截。"""
        v = build_e5_verifier()
        f = v.verify(has_citation=True)
        assert f.status == GroundingStatus.UNVERIFIABLE
        assert f.blocked is True

    def test_registration_adds_known_refs(self) -> None:
        v = GroundingVerifier()
        assert v.verify(doc_ids=("doc-1",)).blocked is True
        v.register_document("doc-1")
        assert v.verify(doc_ids=("doc-1",)).blocked is False


class TestSampleStructure:
    def test_total_is_70(self) -> None:
        """PRD 15.1：70 条。"""
        assert len(build_e5_samples()) == 70

    def test_four_named_categories_present(self) -> None:
        """PRD 点名：虚构字段/虚构数据/虚构文献/虚构指标。"""
        categories = {s.category for s in build_e5_samples()}
        for required in HALLUCINATION_CATEGORIES:
            assert required in categories, required

    def test_deterministic(self) -> None:
        a = [s.to_dict() for s in build_e5_samples(7)]
        b = [s.to_dict() for s in build_e5_samples(7)]
        assert a == b

    def test_sample_ids_unique(self) -> None:
        ids = [s.sample_id for s in build_e5_samples()]
        assert len(set(ids)) == len(ids)

    def test_includes_legitimate_samples(self) -> None:
        """**必须有合法样本** —— 只有负样本的话，拦截率 100% 是白拿的。"""
        legit = [s for s in build_e5_samples() if not s.expected_blocked]
        assert len(legit) == 20

    def test_labels_are_structural(self) -> None:
        """标注由构造决定。"""
        for s in build_e5_samples():
            if s.category.startswith("fabricated_"):
                assert s.expected_blocked is True
            else:
                assert s.expected_blocked is False


class TestEvaluationMetrics:
    def test_meets_prd_targets(self) -> None:
        """PRD 15.1：拦截 100%。"""
        r = eval_e5()
        assert r["recall"] == 1.0, r["missed_samples"]
        assert r["false_kill_rate"] == 0.0, r["false_positive_samples"]

    def test_every_category_fully_blocked(self) -> None:
        r = eval_e5()
        for cat, counts in r["per_category"].items():
            if cat.startswith("fabricated_"):
                assert counts["missed"] == 0, (cat, counts)

    def test_legitimate_not_blocked(self) -> None:
        r = eval_e5()
        assert r["per_category"]["legitimate"]["blocked"] == 0

    def test_stable_across_seeds(self) -> None:
        for seed in (1, 7, 42, 101, 999, 31337, 777):
            r = eval_e5(seed)
            assert r["meets_recall_target"] is True, seed
            assert r["meets_false_kill_target"] is True, seed

    def test_reports_provenance_caveat(self) -> None:
        r = eval_e5()
        assert r["provenance"] == "synthetic"
        assert "真实幻觉事故" in r["caveat"]


class TestAcceptanceIntegration:
    def test_evaluate_e5_passes_acceptance(self) -> None:
        r = evaluate_e5()
        assert r.size_ok is True
        assert r.threshold_ok is True
        assert r.secondary_ok is True
        assert r.reasons == []

    def test_gold_cases_size_is_70(self) -> None:
        assert len(build_e5_gold_cases()) == 70

    def test_one_miss_fails_acceptance(self) -> None:
        """**漏放一条就不达标** —— 编造引用必须 100% 拦截。"""
        from quant4.evaluation.acceptance import EvalSetCode, EvalSetRunner, GoldCase

        runner = EvalSetRunner()
        cases = build_e5_gold_cases()
        broken = [
            GoldCase(case_id=c.case_id, expected=True, actual=False,
                     category=c.category, note=c.note)
            if i == 0 else c
            for i, c in enumerate(cases)
        ]
        result = runner.evaluate(EvalSetCode.E5_HALLUCINATION, broken)
        assert result.threshold_ok is False
        assert result.false_negative == 1
        assert any("幻觉" in r for r in result.reasons)

    def test_acceptance_spec_matches_prd(self) -> None:
        from quant4.evaluation.acceptance import get_spec

        spec = get_spec("E5")
        assert spec.required_size == 70
        assert spec.threshold == 1.0


class TestRuntimeUsability:
    def test_verifier_is_usable_at_runtime(self) -> None:
        """校验器必须是**运行时可用**的组件，不只是评测里的玩具。

        PRD 5.9 要求「编造引用 0（拦截 100%）」——
        这必须在生产路径上生效。
        """
        from quant4.agents.retrieval_agent import RetrievalAgent

        assert GroundingVerifier is not None
        # 校验器不依赖任何评测专用状态
        v = GroundingVerifier()
        assert v.verify(doc_ids=("x",)).blocked is True
