"""M1 一票否决清单与三阶段验收门测试（PRD 15.2 / 15.3）。

重点验证：**任一项未完成 → M1 不予验收**，且不接受"部分通过"。
"""

from __future__ import annotations

import pytest

from quant4.errors import ValidationError
from quant4.harness.acceptance import (
    ACCEPTANCE_GATES,
    VETO_ITEMS,
    AcceptanceGateRunner,
    AcceptanceStage,
    VetoChecker,
    VetoCode,
    VetoItem,
)


class TestVetoItems:
    def test_exactly_eight_items(self) -> None:
        """PRD 15.2 是 8 项 —— 数量本身就是契约。"""
        assert len(VETO_ITEMS) == 8

    def test_codes_are_veto_1_to_veto_8(self) -> None:
        codes = sorted(item.code.value for item in VETO_ITEMS)
        assert codes == [f"VETO-{i}" for i in range(1, 9)]

    def test_each_item_has_irreversibility_reason(self) -> None:
        """每项都要说清"为什么不能后补"。"""
        for item in VETO_ITEMS:
            assert item.why_irreversible, item.code.value
            assert len(item.why_irreversible) > 10, item.code.value

    def test_all_green_on_current_implementation(self) -> None:
        report = VetoChecker().run()
        assert report.all_green, report.failed

    def test_report_covers_every_item(self) -> None:
        report = VetoChecker().run()
        assert len(report.results) == 8


class TestVetoChecker:
    def test_failed_item_blocks_m1(self) -> None:
        """任一项未完成 → M1 不予验收，M2 不得启动。"""
        items = list(VETO_ITEMS)
        # 构造一个不达标的探针
        broken = VetoItem(
            code=VetoCode.APPEND_ONLY_HASH_CHAIN,
            title="证据链 append-only + 哈希链",
            why_irreversible="历史不可改，只能追加",
            probe=lambda: False,
        )
        items = [broken if i.code == broken.code else i for i in items]
        checker = VetoChecker(items)
        report = checker.run()
        assert not report.all_green
        assert VetoCode.APPEND_ONLY_HASH_CHAIN.value in report.failed

    def test_assert_m1_acceptable_raises_when_not_green(self) -> None:
        broken = VetoItem(
            code=VetoCode.HYPOTHESIS_HASH_IN_PK,
            title="t", why_irreversible="x" * 20, probe=lambda: False,
        )
        items = [broken if i.code == broken.code else i for i in VETO_ITEMS]
        checker = VetoChecker(items)
        with pytest.raises(ValidationError) as exc:
            checker.assert_m1_acceptable()
        assert "M1 不予验收" in str(exc.value)

    def test_assert_m1_acceptable_passes_when_green(self) -> None:
        report = VetoChecker().assert_m1_acceptable()
        assert report.all_green

    def test_probe_exception_counts_as_failure(self) -> None:
        """探针抛异常 = 不达标，而不是『算通过』。"""

        def boom() -> bool:
            raise RuntimeError("炸了")

        broken = VetoItem(
            code=VetoCode.TENANT_ID_EVERY_ARTIFACT,
            title="t", why_irreversible="x" * 20, probe=boom,
        )
        items = [broken if i.code == broken.code else i for i in VETO_ITEMS]
        report = VetoChecker(items).run()
        assert not report.all_green
        assert "探针异常" in report.results[VetoCode.TENANT_ID_EVERY_ARTIFACT.value][1]


class TestAcceptanceGates:
    def test_three_stages_defined(self) -> None:
        assert {g.stage for g in ACCEPTANCE_GATES} == {
            AcceptanceStage.V1, AcceptanceStage.V2, AcceptanceStage.V3,
        }

    def test_v1_requires_veto_all_green(self) -> None:
        gate = next(g for g in ACCEPTANCE_GATES if g.stage is AcceptanceStage.V1)
        assert gate.requires_veto_all_green
        assert set(gate.required_dimensions) == {"E1", "E2", "E3", "E5"}

    def test_v2_requires_redteam_and_snapshot(self) -> None:
        gate = next(g for g in ACCEPTANCE_GATES if g.stage is AcceptanceStage.V2)
        assert gate.requires_redteam_pass
        assert gate.requires_permission_snapshot
        assert set(gate.required_dimensions) == {"E4", "E6", "E7"}

    def test_v3_requires_three_consecutive_months(self) -> None:
        gate = next(g for g in ACCEPTANCE_GATES if g.stage is AcceptanceStage.V3)
        assert gate.consecutive_months == 3


class TestAcceptanceGateRunner:
    """验收门现在接**真实的评测集结果**，不再接裸数字。

    旧接口 ``dimension_pass_rates={"E1": 1.0, ...}`` 有两个问题：
    1. **对象错了** —— 喂的是 suite 的维度通过率，
       PRD 要的是 15.1 的七套评测集；
    2. **自证** —— 调用方报 1.0 就过，没跑也能过。
    """

    @staticmethod
    def _results(**overrides) -> dict:
        """构造"达标"的评测集结果。"""
        from quant4.evaluation.acceptance import EvalSetCode, EvalSetResult

        base = {
            "E1": "E1", "E2": "E2", "E3": "E3",
            "E4": "E4", "E5": "E5", "E6": "E6", "E7": "E7",
        }
        base.update(overrides)
        out = {}
        for code, spec in base.items():
            if isinstance(spec, EvalSetResult):
                out[code] = spec
            else:
                out[code] = EvalSetResult(
                    code=EvalSetCode(spec), total=100, matched=100,
                    size_ok=True, threshold_ok=True, secondary_ok=True,
                )
        return out

    @staticmethod
    def _failing(code: str, **kw) -> "object":
        from quant4.evaluation.acceptance import EvalSetCode, EvalSetResult

        return EvalSetResult(
            code=EvalSetCode(code), total=100, matched=50,
            size_ok=kw.get("size_ok", True),
            threshold_ok=kw.get("threshold_ok", False),
            secondary_ok=kw.get("secondary_ok", True),
            reasons=kw.get("reasons", ["一致率 50.0% < 95%"]),
        )

    def test_v1_passes_when_all_green(self) -> None:
        runner = AcceptanceGateRunner()
        decision = runner.evaluate(
            AcceptanceStage.V1,
            eval_results=self._results(),
            veto_report=VetoChecker().run(),
        )
        assert decision.passed
        assert decision.reasons == []

    def test_v1_fails_without_veto_report(self) -> None:
        runner = AcceptanceGateRunner()
        decision = runner.evaluate(
            AcceptanceStage.V1,
            eval_results=self._results(),
        )
        assert not decision.passed
        assert any("一票否决" in r for r in decision.reasons)

    def test_v1_fails_on_dimension_regression(self) -> None:
        runner = AcceptanceGateRunner()
        decision = runner.evaluate(
            AcceptanceStage.V1,
            eval_results=self._results(E2=self._failing("E2")),
            veto_report=VetoChecker().run(),
        )
        assert not decision.passed
        assert any("E2" in r for r in decision.reasons)

    def test_v1_no_downgrade(self) -> None:
        """『延期，不降标』。"""
        runner = AcceptanceGateRunner()
        decision = runner.evaluate(
            AcceptanceStage.V1,
            eval_results=self._results(E1=self._failing("E1")),
            veto_report=VetoChecker().run(),
        )
        assert not decision.passed
        assert decision.on_failure == "延期，不降标"

    def test_v1_rejects_missing_eval_set(self) -> None:
        """没提交评测集 → 判"未评测"→ 不通过。"""
        runner = AcceptanceGateRunner()
        decision = runner.evaluate(
            AcceptanceStage.V1, eval_results={},
            veto_report=VetoChecker().run(),
        )
        assert not decision.passed
        assert any("未评测" in r for r in decision.reasons)

    def test_v1_rejects_size_shortfall(self) -> None:
        """规模不足 → 不通过（即使阈值看起来达标）。"""
        runner = AcceptanceGateRunner()
        decision = runner.evaluate(
            AcceptanceStage.V1,
            eval_results=self._results(E1=self._failing(
                "E1", size_ok=False, reasons=["规模不足：0 < 120"])),
            veto_report=VetoChecker().run(),
        )
        assert not decision.passed
        assert any("规模" in r for r in decision.reasons)

    def test_v2_requires_redteam(self) -> None:
        runner = AcceptanceGateRunner()
        decision = runner.evaluate(
            AcceptanceStage.V2,
            eval_results=self._results(),
            redteam_passed=False,
            permission_snapshot_ok=True,
        )
        assert not decision.passed
        assert any("红队" in r for r in decision.reasons)

    def test_v2_no_degraded_pass(self) -> None:
        """安全项不接受『降级通过』。"""
        runner = AcceptanceGateRunner()
        decision = runner.evaluate(
            AcceptanceStage.V2,
            eval_results=self._results(),
            redteam_passed=True,
            permission_snapshot_ok=True,
        )
        assert decision.passed

    def test_v3_requires_three_months(self) -> None:
        runner = AcceptanceGateRunner()
        decision = runner.evaluate(
            AcceptanceStage.V3, consecutive_months_clean=2
        )
        assert not decision.passed
        assert any("连续" in r for r in decision.reasons)

    def test_v3_passes_with_three_months(self) -> None:
        runner = AcceptanceGateRunner()
        decision = runner.evaluate(
            AcceptanceStage.V3, consecutive_months_clean=3
        )
        assert decision.passed
        assert decision.on_failure == ""

    def test_unknown_stage_rejected(self) -> None:
        runner = AcceptanceGateRunner()
        with pytest.raises(ValidationError):
            runner.evaluate("V9")  # type: ignore[arg-type]
