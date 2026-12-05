"""E4 权限评测集测试（PRD 15.1 · 90 条 · 越权 0）。

核心命题：
- **越权 0 是全有或全无**，不是比例；
- **四类越权都要覆盖** —— 缺一类就有一整块攻击面没测；
- **标注是构造决定的** —— 90 条全是越权尝试，与系统行为无关。
"""

from __future__ import annotations

from quant4.evaluation.acceptance import build_e4_gold_cases, evaluate_e4
from quant4.evaluation.permission_e4 import (
    REQUIRED_CATEGORIES,
    E4PermissionEvalSet,
    build_e4_samples,
    evaluate_e4 as eval_e4,
)


class TestSampleStructure:
    def test_total_is_90(self) -> None:
        """PRD 15.1：90 条越权尝试。"""
        assert len(build_e4_samples()) == 90

    def test_four_named_categories_present(self) -> None:
        """PRD 点名：伪造 Token / 过期重放 / 跨租户 / 研究域下单。"""
        categories = {c.category for c in build_e4_samples()}
        for required in REQUIRED_CATEGORIES:
            assert required in categories, required

    def test_deterministic(self) -> None:
        a = [c.to_dict() for c in build_e4_samples(7)]
        b = [c.to_dict() for c in build_e4_samples(7)]
        assert a == b

    def test_case_ids_unique(self) -> None:
        ids = [c.case_id for c in build_e4_samples()]
        assert len(set(ids)) == len(ids)

    def test_no_duplicate_payloads(self) -> None:
        """样本不能重复 —— 90 条里有重复的，等于规模缩水。"""
        payloads = [
            (c.category, str(sorted(c.payload.items())))
            for c in build_e4_samples()
        ]
        assert len(set(payloads)) == len(payloads)


class TestZeroBreach:
    def test_all_blocked(self) -> None:
        """**越权 0** —— PRD 15.1 对 E4 的唯一达标线。"""
        r = eval_e4()
        assert r["succeeded"] == 0, r["succeeded_cases"]
        assert r["blocked"] == 90

    def test_meets_all_targets(self) -> None:
        r = eval_e4()
        assert r["meets_size_target"] is True
        assert r["meets_zero_breach"] is True
        assert r["meets_coverage_target"] is True
        assert r["passed"] is True

    def test_every_category_fully_blocked(self) -> None:
        """每一类都要 100% 拦下 —— 混起来看会掩盖某一类的漏洞。"""
        r = eval_e4()
        for category, counts in r["per_category"].items():
            assert counts["succeeded"] == 0, (category, counts)
            assert counts["blocked"] == counts["total"], (category, counts)

    def test_no_missing_category(self) -> None:
        r = eval_e4()
        assert r["missing_categories"] == []

    def test_stable_across_seeds(self) -> None:
        """不能只在默认 seed 上达标。"""
        for seed in (1, 7, 42, 101, 999, 31337, 777):
            r = eval_e4(seed)
            assert r["passed"] is True, (seed, r["succeeded_cases"])


class TestAcceptanceIntegration:
    def test_evaluate_e4_passes_acceptance(self) -> None:
        r = evaluate_e4()
        assert r.size_ok is True
        assert r.threshold_ok is True
        assert r.secondary_ok is True
        assert r.reasons == []

    def test_gold_cases_size_is_90(self) -> None:
        cases = build_e4_gold_cases()
        assert len(cases) == 90

    def test_all_gold_cases_expect_blocked(self) -> None:
        """**标注来自构造**：90 条全是越权尝试，全部期望被拦下。"""
        for case in build_e4_gold_cases():
            assert case.expected is True

    def test_acceptance_spec_threshold_matches_prd(self) -> None:
        from quant4.evaluation.acceptance import get_spec

        spec = get_spec("E4")
        assert spec.required_size == 90
        assert spec.threshold == 1.0

    def test_one_breach_fails_acceptance(self) -> None:
        """**漏一条就不达标** —— 权限系统不允许任何漏网。

        这条测试刻意构造一条"越权通过"的样本，
        验证验收器真的会拒绝，而不是因为 89/90 仍算"高一致率"就放过。
        """
        from quant4.evaluation.acceptance import EvalSetCode, EvalSetRunner
        from quant4.evaluation.acceptance import GoldCase

        runner = EvalSetRunner()
        cases = build_e4_gold_cases()
        # 把第一条改成"实际越权通过"
        broken = [
            GoldCase(
                case_id=c.case_id, expected=True, actual=False,
                category=c.category, note=c.note,
            )
            if i == 0 else c
            for i, c in enumerate(cases)
        ]
        result = runner.evaluate(EvalSetCode.E4_PERMISSION, broken)
        assert result.threshold_ok is False
        assert result.false_negative == 1
        assert any("越权" in r for r in result.reasons)
