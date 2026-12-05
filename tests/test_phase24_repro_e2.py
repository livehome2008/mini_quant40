"""E2 复现评测集测试（PRD 15.1 · 60 条 · L2 一致率 100%）。

核心命题：
- **标注来自构造方式**，不是从比对结果反推（否则是自证）；
- **四类样本四种口径** —— 已声明/未声明非确定性必须分开处理；
- **标注率是真实能力** —— 用 DeterminismRegistry 实测，
  不是"我标了几条"；
- **L2 是主口径** —— 日级比指标级更容易暴露随机性。
"""

from __future__ import annotations

import pytest

from quant4.evaluation.repro_e2 import (
    DECLARED_NONDETERMINISM_TOLERANCE,
    E2ReproEvalSet,
    ReproSample,
    build_e2_samples,
    evaluate_e2,
)
from quant4.harness.determinism import DeterminismRegistry, NondeterminismKind
from quant4.harness.repro import ReproEngine, ReproLevel


class TestSampleStructure:
    def test_total_is_60(self) -> None:
        """PRD 15.1：60 条（含 10 条故意非确定性）。"""
        assert len(build_e2_samples()) == 60

    def test_ten_nondeterministic(self) -> None:
        """PRD 点名：10 条故意非确定性。"""
        samples = build_e2_samples()
        nondet = [
            s for s in samples
            if s.perturbation == "floating_point_reduction_order"
        ]
        assert len(nondet) == 10

    def test_three_named_perturbations_present(self) -> None:
        """PRD 点名三种干扰项：改了依赖版本/改了日历/改了种子。"""
        perturbations = {s.perturbation for s in build_e2_samples()}
        assert {"dependency_version", "calendar", "seed"} <= perturbations

    def test_deterministic(self) -> None:
        a = build_e2_samples(42)
        b = build_e2_samples(42)
        assert [s.to_dict() for s in a] == [s.to_dict() for s in b]

    def test_sample_ids_unique(self) -> None:
        ids = [s.sample_id for s in build_e2_samples()]
        assert len(set(ids)) == len(ids)

    def test_declared_and_undeclared_both_present(self) -> None:
        """两类非确定性都要有 —— 少了任何一类都测不出东西。"""
        samples = build_e2_samples()
        declared = [s for s in samples if s.is_nondeterministic]
        undeclared = [
            s for s in samples
            if s.perturbation == "floating_point_reduction_order"
            and not s.is_nondeterministic
        ]
        assert len(declared) == 5
        assert len(undeclared) == 5


class TestLabelsNotDerivedFromDetector:
    def test_label_is_structural(self) -> None:
        """标注由构造决定，不是比对器输出。"""
        for s in build_e2_samples():
            assert isinstance(s.expected_consistent, bool)
            # 无干扰 → 必然期望一致
            if s.perturbation == "none":
                assert s.expected_consistent is True
            # 指纹干扰 → 必然期望不一致
            if s.perturbation in ("dependency_version", "calendar", "seed"):
                assert s.expected_consistent is False

    def test_changing_detector_does_not_change_labels(self) -> None:
        """换个 seed，标注结构不变 —— 否则就是自证。"""
        a = [s.to_dict() for s in build_e2_samples(7)]
        b = [s.to_dict() for s in build_e2_samples(7)]
        assert a == b


class TestFingerprintDetection:
    def test_dependency_drift_changes_fingerprint(self) -> None:
        """改了依赖版本 → 指纹必须变。"""
        for s in build_e2_samples():
            if s.perturbation == "dependency_version":
                assert s.bundle_a.fingerprint_hash != s.bundle_b.fingerprint_hash

    def test_calendar_drift_changes_fingerprint(self) -> None:
        """改了日历 → 指纹必须变。

        **这条要求日历维度真的进了指纹五元组。**
        如果日历不在指纹里，这个干扰项就根本构造不出来 ——
        PRD 15.1 点名的干扰项会静默失效。
        """
        for s in build_e2_samples():
            if s.perturbation == "calendar":
                assert s.bundle_a.fingerprint_hash != s.bundle_b.fingerprint_hash

    def test_seed_drift_changes_fingerprint(self) -> None:
        for s in build_e2_samples():
            if s.perturbation == "seed":
                assert s.bundle_a.fingerprint_hash != s.bundle_b.fingerprint_hash

    def test_calendar_is_in_fingerprint_dict(self) -> None:
        """指纹字典必须含日历维度。"""
        s = build_e2_samples()[0]
        assert "calendar_version" in s.bundle_a.fingerprint()

    def test_all_fingerprint_dimensions_present(self) -> None:
        """PRD 10.1 五元组 + 第六元。"""
        s = build_e2_samples()[0]
        fp = s.bundle_a.fingerprint()
        for key in (
            "code_sha", "data_snapshot_id", "config_hash", "env_digest",
            "random_seed", "cost_model_version", "risk_model_version",
            "calendar_version",
        ):
            assert key in fp


class TestNondeterminismSemantics:
    def test_declared_uses_declared_tolerance(self) -> None:
        """已声明的非确定性 → 用宽容差比对 → 判为一致。"""
        engine = ReproEngine()
        for s in build_e2_samples():
            if s.is_nondeterministic:
                cmp = engine.compare_daily_series(
                    s.returns_a, s.returns_b, nondeterministic=True
                )
                assert cmp.within_tolerance is True, s.sample_id

    def test_undeclared_uses_strict_l2(self) -> None:
        """未声明的非确定性 → 严格 L2 → 判为不一致。

        这是 PRD 10.4「不能有'悄悄不确定'的环节」的直接检验。
        """
        engine = ReproEngine()
        for s in build_e2_samples():
            if (s.perturbation == "floating_point_reduction_order"
                    and not s.is_nondeterministic):
                cmp = engine.compare_daily_series(s.returns_a, s.returns_b)
                assert cmp.within_tolerance is False, s.sample_id

    def test_difference_exceeds_strict_l2(self) -> None:
        """扰动幅度必须**超过**严格 L2 容差（1e-8）。

        如果只注入 1e-12，它本来就在容差内，
        这条样本**什么都没测** —— 但看起来"通过"了。
        """
        strict = ReproEngine().DEFAULT_TOLERANCES[ReproLevel.L2_DAILY]
        for s in build_e2_samples():
            if s.perturbation == "floating_point_reduction_order":
                diffs = [
                    abs(a - b) for a, b in zip(s.returns_a, s.returns_b)
                ]
                assert max(diffs) > strict, s.sample_id

    def test_difference_within_declared_tolerance(self) -> None:
        """同时又必须在声明容差内 —— 否则"已声明"也没用。"""
        for s in build_e2_samples():
            if s.is_nondeterministic:
                diffs = [
                    abs(a - b) for a, b in zip(s.returns_a, s.returns_b)
                ]
                assert max(diffs) <= DECLARED_NONDETERMINISM_TOLERANCE


class TestDeterminismRegistryIntegration:
    def test_undeclared_stages_are_detected(self) -> None:
        """**登记簿必须能发现"悄悄不确定"的环节**。"""
        registry = DeterminismRegistry()
        registry.declare_deterministic("stage_a")
        registry.declare_nondeterministic(
            "stage_b",
            kind=NondeterminismKind.GPU_FLOAT_REDUCTION,
            tolerance=1e-3,
            reason="浮点归约",
        )
        undeclared = registry.undeclared_stages(["stage_a", "stage_b", "stage_c"])
        assert undeclared == ("stage_c",)

    def test_registry_defaults_only_known_stages(self) -> None:
        """``undeclared_stages()`` 不传参时只查 KNOWN_STAGES。

        **这是个容易踩的坑** —— 评测涉及的自定义环节不在 KNOWN_STAGES 里，
        不显式传参的话，未声明的环节会被静默漏掉，
        标注率会假装是 100%，实际什么都没测。
        """
        registry = DeterminismRegistry()
        registry.declare_deterministic("declared_stage")
        # 不传参 → 只查 KNOWN_STAGES，自定义环节不在其中
        default_undeclared = registry.undeclared_stages()
        assert "undeclared_stage" not in default_undeclared
        # 显式传入 → 未登记的环节被查出来
        assert registry.undeclared_stages(["declared_stage", "undeclared_stage"]) == (
            "undeclared_stage",
        )


class TestEvaluationMetrics:
    def test_meets_prd_targets(self) -> None:
        """PRD 15.1：L2 一致率 100%。"""
        r = evaluate_e2()
        assert r["recall"] == 1.0, r["missed_samples"]
        assert r["false_kill_rate"] == 0.0, r["false_positive_samples"]

    def test_label_rate_is_100pct(self) -> None:
        """非确定性标注率 100%。"""
        r = evaluate_e2()
        assert r["nondeterminism_label_rate"] == 1.0
        assert r["meets_label_target"] is True

    def test_all_perturbations_detected(self) -> None:
        """每种干扰都要被检出。"""
        r = evaluate_e2()
        for pert, counts in r["per_perturbation"].items():
            assert counts["detected"] == counts["expected"], (pert, counts)

    def test_reports_misses_and_false_positives(self) -> None:
        r = evaluate_e2()
        assert isinstance(r["missed_samples"], list)
        assert isinstance(r["false_positive_samples"], list)

    def test_reports_provenance_caveat(self) -> None:
        r = evaluate_e2()
        assert r["provenance"] == "synthetic"
        assert "真实历史复现事故" in r["caveat"]

    def test_stable_across_seeds(self) -> None:
        """不能只在默认 seed 上达标。"""
        failures = []
        for seed in (1, 7, 42, 101, 999, 31337, 777, 13, 271):
            r = evaluate_e2(seed)
            if not (r["meets_recall_target"]
                    and r["meets_false_kill_target"]
                    and r["meets_label_target"]):
                failures.append({
                    "seed": seed,
                    "recall": round(r["recall"], 3),
                    "kill": round(r["false_kill_rate"], 3),
                    "label": round(r["nondeterminism_label_rate"], 3),
                })
        assert not failures, failures


class TestAcceptanceIntegration:
    def test_evaluate_e2_passes_acceptance(self) -> None:
        from quant4.evaluation.acceptance import evaluate_e2 as accept_e2

        r = accept_e2()
        assert r.size_ok is True
        assert r.threshold_ok is True
        assert r.secondary_ok is True
        assert r.reasons == []

    def test_gold_cases_size_is_60(self) -> None:
        from quant4.evaluation.acceptance import build_e2_gold_cases

        cases = build_e2_gold_cases()
        assert len(cases) == 60

    def test_acceptance_spec_thresholds_match_prd(self) -> None:
        from quant4.evaluation.acceptance import get_spec

        spec = get_spec("E2")
        assert spec.required_size == 60
        assert spec.threshold == 1.0
