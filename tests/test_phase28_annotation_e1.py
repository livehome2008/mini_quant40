"""E1 主金标集标注基础设施测试（PRD 15.1 · 120 条 · 一致率 ≥ 95%）。

核心命题：
- **模板不含标注** —— 标注必须来自人，模块不猜；
- **双标 + 仲裁** —— 金标只统计已定论样本；
- **分歧不是噪音** —— 分歧率是指标，不是错误；
- **金标是基准，门禁是被测对象** —— 方向不可互换。
"""

from __future__ import annotations

import pytest

from quant4.evaluation.annotation_e1 import (
    ANNOTATION_CATEGORIES,
    E1_COVERAGE,
    Annotation,
    AnnotationLedger,
    AnnotationTemplate,
    build_e1_templates,
)


class TestTemplates:
    def test_total_is_120(self) -> None:
        """PRD 15.1：120 条。"""
        assert len(build_e1_templates()) == 120

    def test_covers_all_ten_agents(self) -> None:
        """PRD 要求"覆盖 9 个 Agent 的典型产出" + A0 编排。"""
        agents = {t.agent_id for t in build_e1_templates()}
        assert agents == set(E1_COVERAGE)
        assert len(agents) == 10

    def test_each_agent_has_12_cases(self) -> None:
        from collections import Counter

        counts = Counter(t.agent_id for t in build_e1_templates())
        assert set(counts.values()) == {12}

    def test_no_annotations_prefilled(self) -> None:
        """**模板不含任何标注** —— 这是本模块最重要的一条。

        如果模板里带着"猜好的" expected，
        那 E1 就变成了自证：系统和自己一致。
        """
        for t in build_e1_templates():
            assert t.expected is None
            assert t.category == ""
            assert t.rationale == ""
            assert t.annotator == ""
            assert t.annotated is False

    def test_case_ids_unique(self) -> None:
        ids = [t.case_id for t in build_e1_templates()]
        assert len(set(ids)) == len(ids)

    def test_each_case_has_gate_and_summary(self) -> None:
        """标注人需要足够上下文才能判断 —— 不能只给个空壳。"""
        for t in build_e1_templates():
            assert t.gate
            assert len(t.artifact_summary) > 10

    def test_template_serializable(self) -> None:
        t = build_e1_templates()[0]
        import json

        payload = json.loads(t.to_json())
        assert payload["case_id"] == "E1-001"
        assert payload["expected"] is None


class TestDoubleAnnotation:
    def test_agreement_is_ground_truth(self) -> None:
        led = AnnotationLedger()
        led.add_annotation(Annotation("c1", "a1", True, "should_pass", "ok"))
        led.add_annotation(Annotation("c1", "a2", True, "should_pass", "同意"))
        assert led.ground_truth() == {"c1": True}

    def test_disagreement_not_in_ground_truth(self) -> None:
        """**分歧未仲裁前不进金标** ——
        否则等于让仲裁人"改答案"来凑一致率。"""
        led = AnnotationLedger()
        led.add_annotation(Annotation("c1", "a1", True, "should_pass", "ok"))
        led.add_annotation(Annotation("c1", "a2", False, "should_reject", "有前视"))
        assert led.ground_truth() == {}
        assert led.disagreement_cases() == ["c1"]
        assert led.unresolved_cases() == ["c1"]

    def test_arbitration_resolves(self) -> None:
        led = AnnotationLedger()
        led.add_annotation(Annotation("c1", "a1", True, "should_pass", "ok"))
        led.add_annotation(Annotation("c1", "a2", False, "should_reject", "有前视"))
        led.arbitrate(Annotation("c1", "arb", True, "should_pass", "裁定：前视扫描无违规"))
        assert led.ground_truth() == {"c1": True}
        assert led.unresolved_cases() == []

    def test_single_annotation_is_not_disagreement(self) -> None:
        """只有一条标注 = 还没被第二个人看过，不算分歧。"""
        led = AnnotationLedger()
        led.add_annotation(Annotation("c1", "a1", True, "should_pass", "ok"))
        assert led.disagreement_cases() == []
        assert led.ground_truth() == {"c1": True}

    def test_agreement_rate_of_agreement(self) -> None:
        led = AnnotationLedger()
        for i in range(10):
            led.add_annotation(
                Annotation(f"c{i}", "a1", i % 2 == 0, "should_pass", "ok")
            )
            led.add_annotation(
                Annotation(f"c{i}", "a2", i % 2 == 0, "should_pass", "同意")
            )
        assert led.disagreement_rate() == 0.0

    def test_disagreement_rate_detects_divergence(self) -> None:
        """**分歧率是标注规范的体检指标** —— 太高说明规范不清。"""
        led = AnnotationLedger()
        for i in range(10):
            led.add_annotation(
                Annotation(f"c{i}", "a1", True, "should_pass", "ok")
            )
            # 只有 i 为偶数的 5 条分歧（i % 2 == 0 → expected False）
            led.add_annotation(
                Annotation(f"c{i}", "a2", i % 2 != 0, "should_reject", "不同意")
            )
        assert led.disagreement_rate() == pytest.approx(0.5)


class TestAnnotationQuality:
    def test_annotation_requires_rationale(self) -> None:
        """**没理由的标注不可复核** —— 必须拒绝。"""
        led = AnnotationLedger()
        with pytest.raises(ValueError):
            led.add_annotation(Annotation("c1", "a1", True, "should_pass", ""))

    def test_arbitration_requires_rationale(self) -> None:
        led = AnnotationLedger()
        with pytest.raises(ValueError):
            led.arbitrate(Annotation("c1", "arb", True, "should_pass", ""))


class TestScoring:
    def test_scores_agreement_rate(self) -> None:
        """PRD 15.1：门禁判定一致率 ≥ 95%。"""
        led = AnnotationLedger()
        for i in range(10):
            led.add_annotation(
                Annotation(f"c{i}", "a1", True, "should_pass", "ok")
            )
            led.add_annotation(
                Annotation(f"c{i}", "a2", True, "should_pass", "同意")
            )
        decisions = {f"c{i}": (i < 9) for i in range(10)}
        s = led.score(decisions)
        assert s["total"] == 10
        assert s["matched"] == 9
        assert s["agreement_rate"] == pytest.approx(0.9)
        assert s["meets_threshold"] is False
        assert len(s["disagreements"]) == 1

    def test_perfect_scores_pass(self) -> None:
        led = AnnotationLedger()
        for i in range(10):
            led.add_annotation(
                Annotation(f"c{i}", "a1", True, "should_pass", "ok")
            )
        s = led.score({f"c{i}": True for i in range(10)})
        assert s["agreement_rate"] == 1.0
        assert s["meets_threshold"] is True

    def test_missing_gate_decision_counts_as_disagreement(self) -> None:
        """门禁没给出判定的样本**不能算通过** —— 要显式记为不一致。"""
        led = AnnotationLedger()
        led.add_annotation(Annotation("c1", "a1", True, "should_pass", "ok"))
        s = led.score({})
        assert s["matched"] == 0
        assert s["agreement_rate"] == 0.0
        assert s["disagreements"][0]["actual"] is None

    def test_unresolved_cases_excluded_from_scoring(self) -> None:
        """**未仲裁的分歧不进一致率**。"""
        led = AnnotationLedger()
        led.add_annotation(Annotation("c1", "a1", True, "should_pass", "ok"))
        led.add_annotation(Annotation("c1", "a2", False, "should_reject", "不同意"))
        led.add_annotation(Annotation("c2", "a1", True, "should_pass", "ok"))
        s = led.score({"c1": False, "c2": True})
        assert s["total"] == 1          # 只有 c2 计入
        assert s["matched"] == 1
        assert s["n_unresolved"] == 1

    def test_coverage_reported(self) -> None:
        led = AnnotationLedger()
        led.register_templates(build_e1_templates())
        led.add_annotation(Annotation("E1-001", "a1", True, "should_pass", "ok"))
        s = led.score({"E1-001": True})
        assert s["n_templates"] == 120
        assert s["n_annotated"] == 1
        assert s["coverage"] == pytest.approx(1 / 120)


class TestHonesty:
    def test_module_does_not_provide_annotations(self) -> None:
        """**这个模块不能提供标注** —— 它只提供基础设施。

        这是本模块与 E2–E7 的根本区别：
        E2–E7 的正确答案可由构造决定，E1 的不能。
        """
        templates = build_e1_templates()
        assert all(t.expected is None for t in templates)
        # 台账初始为空 —— 没有预置的"金标"
        led = AnnotationLedger()
        assert led.ground_truth() == {}
        assert led.annotations == ()
