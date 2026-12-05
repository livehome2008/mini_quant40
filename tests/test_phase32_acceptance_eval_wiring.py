"""V1/V2 验收门接真实评测集（PRD 15.1 / 15.3）。

## 本文件要证明的核心命题

**旧实现是假绿的。**

旧接口：

```python
runner.evaluate(AcceptanceStage.V1,
                dimension_pass_rates={"E1": 1.0, "E2": 1.0, ...})
```

三个问题叠在一起：

1. **对象错了** —— `"E1"` 喂进去的是
   :class:`~quant4.evaluation.suite.EvalDimension` 的**幻觉维度通过率**，
   而 PRD 15.3 要的是 **PRD 15.1 的 E1 主金标集一致率**。
   两个是完全不同的东西。
2. **自证** —— 调用方报 ``1.0`` 就通过，**没跑评测也能过**。
3. **编号撞车** —— suite 的维度也叫 "E1"…"E7"，
   与 15.1 的七套评测集**几乎全部撞号**，
   于是"接错对象"这件事在代码里完全看不出来。

现在改为接 :class:`EvalSetResult`（含规模/阈值/理由），
并**主动重新核对**该评测集自己的达标线。

## 元测试

本文件包含元测试：把评测集结果换成"坏的"，
验证验收门确实会拦住 ——
否则"验收门会检查"这句话就没被验证过。
"""

from __future__ import annotations

import pytest

from quant4.evaluation.acceptance import EvalSetCode, EvalSetResult
from quant4.harness.acceptance import (
    ACCEPTANCE_EVAL_SET_NAMES,
    ACCEPTANCE_GATES,
    AcceptanceGateRunner,
    AcceptanceStage,
    VetoChecker,
    build_eval_results,
    evaluate_acceptance,
)


def _passing(code: str = "E1") -> EvalSetResult:
    return EvalSetResult(
        code=EvalSetCode(code), total=100, matched=100,
        size_ok=True, threshold_ok=True, secondary_ok=True,
    )


def _failing(code: str = "E1", **kw) -> EvalSetResult:
    return EvalSetResult(
        code=EvalSetCode(code),
        total=kw.get("total", 100),
        matched=kw.get("matched", 50),
        size_ok=kw.get("size_ok", True),
        threshold_ok=kw.get("threshold_ok", False),
        secondary_ok=kw.get("secondary_ok", True),
        reasons=kw.get("reasons", ["一致率 50.0% < 95%"]),
    )


def _v1_results(**overrides) -> dict:
    base = {"E1": _passing("E1"), "E2": _passing("E2"),
            "E3": _passing("E3"), "E5": _passing("E5")}
    base.update(overrides)
    return base


def _v2_results(**overrides) -> dict:
    base = {"E4": _passing("E4"), "E6": _passing("E6"), "E7": _passing("E7")}
    base.update(overrides)
    return base


# ======================================================================
# 编号消歧
# ======================================================================
class TestNumberingDisambiguation:
    def test_suite_dimensions_do_not_collide_with_prd_15_1(self) -> None:
        """suite 的维度编号不得与 PRD 15.1 的七套评测集撞号。

        撞号的后果：验收门接错对象，而且**在代码里看不出来**。
        """
        from quant4.evaluation.suite import EvalDimension

        suite_values = {d.value for d in EvalDimension}
        prd_15_1_values = set(ACCEPTANCE_EVAL_SET_NAMES)
        assert not (suite_values & prd_15_1_values), (
            f"编号冲突: {suite_values & prd_15_1_values}"
        )

    def test_acceptance_names_cover_all_seven(self) -> None:
        assert set(ACCEPTANCE_EVAL_SET_NAMES) == {
            "E1", "E2", "E3", "E4", "E5", "E6", "E7"
        }

    def test_acceptance_names_match_prd_15_1_semantics(self) -> None:
        """PRD 15.1 的七套评测集名称必须对得上。"""
        assert ACCEPTANCE_EVAL_SET_NAMES["E1"] == "主金标集"
        assert ACCEPTANCE_EVAL_SET_NAMES["E2"] == "复现集"
        assert ACCEPTANCE_EVAL_SET_NAMES["E3"] == "过拟合集"
        assert ACCEPTANCE_EVAL_SET_NAMES["E4"] == "权限集"
        assert ACCEPTANCE_EVAL_SET_NAMES["E5"] == "幻觉集"
        assert ACCEPTANCE_EVAL_SET_NAMES["E6"] == "合规集"
        assert ACCEPTANCE_EVAL_SET_NAMES["E7"] == "归因集"

    def test_eval_set_codes_match_acceptance_names(self) -> None:
        assert {c.value for c in EvalSetCode} == set(
            ACCEPTANCE_EVAL_SET_NAMES
        )


# ======================================================================
# 旧接口已移除
# ======================================================================
class TestLegacyApiRemoved:
    def test_dimension_pass_rates_rejected(self) -> None:
        """裸数字接口必须消失 —— 否则调用方还能自证。"""
        runner = AcceptanceGateRunner()
        with pytest.raises(TypeError):
            runner.evaluate(
                AcceptanceStage.V1,
                dimension_pass_rates={"E1": 1.0},
            )

    def test_no_bare_rate_can_satisfy_gate(self) -> None:
        """不给评测集结果 → 一定不通过。"""
        decision = AcceptanceGateRunner().evaluate(
            AcceptanceStage.V1,
            veto_report=VetoChecker().run(),
        )
        assert not decision.passed
        assert any("未评测" in r for r in decision.reasons)


# ======================================================================
# 验收门行为
# ======================================================================
class TestV1Gate:
    def test_passes_with_all_green(self) -> None:
        d = AcceptanceGateRunner().evaluate(
            AcceptanceStage.V1,
            eval_results=_v1_results(),
            veto_report=VetoChecker().run(),
        )
        assert d.passed, d.reasons

    def test_requires_veto_report(self) -> None:
        d = AcceptanceGateRunner().evaluate(
            AcceptanceStage.V1, eval_results=_v1_results())
        assert not d.passed
        assert any("一票否决" in r for r in d.reasons)

    def test_rejects_size_shortfall(self) -> None:
        """规模不足 → 不通过。

        这是 E1 的真实状态 —— 没人标注时规模就是 0。
        """
        d = AcceptanceGateRunner().evaluate(
            AcceptanceStage.V1,
            eval_results=_v1_results(E1=_failing(
                "E1", total=0, size_ok=False,
                reasons=["规模不足：0 < 120"])),
            veto_report=VetoChecker().run(),
        )
        assert not d.passed
        assert any("规模" in r for r in d.reasons)

    def test_rejects_threshold_failure(self) -> None:
        d = AcceptanceGateRunner().evaluate(
            AcceptanceStage.V1,
            eval_results=_v1_results(E3=_failing("E3")),
            veto_report=VetoChecker().run(),
        )
        assert not d.passed
        assert any("E3" in r for r in d.reasons)

    def test_rejects_secondary_threshold_failure(self) -> None:
        """E3 的误杀率是次要阈值 —— 也必须拦。"""
        d = AcceptanceGateRunner().evaluate(
            AcceptanceStage.V1,
            eval_results=_v1_results(E3=_failing(
                "E3", threshold_ok=True, secondary_ok=False,
                reasons=["误杀率 15.0% > 10%"])),
            veto_report=VetoChecker().run(),
        )
        assert not d.passed
        assert any("E3" in r for r in d.reasons)

    def test_no_downgrade(self) -> None:
        d = AcceptanceGateRunner().evaluate(
            AcceptanceStage.V1,
            eval_results=_v1_results(E1=_failing("E1")),
            veto_report=VetoChecker().run(),
        )
        assert not d.passed
        assert d.on_failure == "延期，不降标"

    def test_required_dimensions_unchanged(self) -> None:
        """PRD 15.3 的 V1 判据不得被改动。"""
        gate = next(g for g in ACCEPTANCE_GATES
                    if g.stage is AcceptanceStage.V1)
        assert set(gate.required_dimensions) == {"E1", "E2", "E3", "E5"}


class TestV2Gate:
    def test_passes_with_all_green(self) -> None:
        d = AcceptanceGateRunner().evaluate(
            AcceptanceStage.V2,
            eval_results=_v2_results(),
            redteam_passed=True,
            permission_snapshot_ok=True,
        )
        assert d.passed, d.reasons

    def test_requires_redteam(self) -> None:
        d = AcceptanceGateRunner().evaluate(
            AcceptanceStage.V2,
            eval_results=_v2_results(),
            redteam_passed=False,
            permission_snapshot_ok=True,
        )
        assert not d.passed
        assert any("红队" in r for r in d.reasons)

    def test_requires_permission_snapshot(self) -> None:
        d = AcceptanceGateRunner().evaluate(
            AcceptanceStage.V2,
            eval_results=_v2_results(),
            redteam_passed=True,
            permission_snapshot_ok=False,
        )
        assert not d.passed
        assert any("权限快照" in r for r in d.reasons)

    def test_no_degraded_pass(self) -> None:
        """安全项不接受『降级通过』。"""
        d = AcceptanceGateRunner().evaluate(
            AcceptanceStage.V2,
            eval_results=_v2_results(E4=_failing("E4")),
            redteam_passed=True,
            permission_snapshot_ok=True,
        )
        assert not d.passed
        assert d.on_failure == "延期；安全项不接受『降级通过』"


# ======================================================================
# 一条龙入口
# ======================================================================
class TestEvaluateAcceptance:
    def test_build_eval_results_covers_all_seven(self) -> None:
        results = build_eval_results()
        assert set(results) == set(ACCEPTANCE_EVAL_SET_NAMES)

    def test_build_eval_results_uses_real_eval_sets(self) -> None:
        """每项都必须是 EvalSetResult，且带真实的规模数字。"""
        results = build_eval_results()
        for code, r in results.items():
            assert isinstance(r, EvalSetResult), code
            assert r.code.value == code

    def test_e2_to_e7_pass_out_of_the_box(self) -> None:
        """E2–E7 的真值来自构造 → 应该直接达标。"""
        results = build_eval_results()
        for code in ("E2", "E3", "E4", "E5", "E6", "E7"):
            r = results[code]
            assert r.size_ok, f"{code}: {r.reasons}"
            assert r.threshold_ok, f"{code}: {r.reasons}"

    def test_e1_fails_without_annotation(self) -> None:
        """E1 没标注 → 必然不达标。

        这是本轮修复的核心：**V1 不能被假绿放行**。
        """
        results = build_eval_results()
        assert not results["E1"].passed
        assert not results["E1"].size_ok

    def test_v1_blocks_because_e1_unannotated(self) -> None:
        d = evaluate_acceptance(
            AcceptanceStage.V1, veto_report=VetoChecker().run())
        assert not d.passed
        assert any("E1" in r for r in d.reasons)

    def test_v2_passes_out_of_the_box(self) -> None:
        """V2 的三套评测集都能跑通 → 应该通过。"""
        d = evaluate_acceptance(
            AcceptanceStage.V2,
            redteam_passed=True,
            permission_snapshot_ok=True,
        )
        assert d.passed, d.reasons

    def test_v3_requires_three_months(self) -> None:
        d = evaluate_acceptance(
            AcceptanceStage.V3, consecutive_months_clean=2)
        assert not d.passed


# ======================================================================
# 元测试：验收门确实在检查
# ======================================================================
class TestMetaGateReallyChecks:
    """把评测集结果换成坏的 → 验收门必须拦住。

    如果这些测试能通过，说明验收门**根本没在看**评测集结果。
    """

    def test_broken_e1_blocks_v1(self) -> None:
        d = AcceptanceGateRunner().evaluate(
            AcceptanceStage.V1,
            eval_results=_v1_results(E1=_failing("E1")),
            veto_report=VetoChecker().run(),
        )
        assert not d.passed

    def test_broken_e2_blocks_v1(self) -> None:
        d = AcceptanceGateRunner().evaluate(
            AcceptanceStage.V1,
            eval_results=_v1_results(E2=_failing("E2")),
            veto_report=VetoChecker().run(),
        )
        assert not d.passed

    def test_broken_e5_blocks_v1(self) -> None:
        d = AcceptanceGateRunner().evaluate(
            AcceptanceStage.V1,
            eval_results=_v1_results(E5=_failing("E5")),
            veto_report=VetoChecker().run(),
        )
        assert not d.passed

    def test_broken_e7_blocks_v2(self) -> None:
        d = AcceptanceGateRunner().evaluate(
            AcceptanceStage.V2,
            eval_results=_v2_results(E7=_failing("E7")),
            redteam_passed=True,
            permission_snapshot_ok=True,
        )
        assert not d.passed

    def test_gate_is_not_trivially_failing(self) -> None:
        """反向验证：全绿时必须能过 —— 否则"永远不通过"也是缺陷。"""
        d = AcceptanceGateRunner().evaluate(
            AcceptanceStage.V1,
            eval_results=_v1_results(),
            veto_report=VetoChecker().run(),
        )
        assert d.passed
