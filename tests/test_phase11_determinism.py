"""PRD 10.4 非确定性声明与确定性基线测试。

核心断言：**没有"沉默"这个选项** —— 要么声明确定，要么声明不确定并给出容差与来源。
"""

from __future__ import annotations

import pytest

from quant4.errors import ReasonCode, ValidationError
from quant4.harness.determinism import (
    BaselineGate,
    DeterminismRegistry,
    NondeterminismDeclaration,
    NondeterminismKind,
)


class TestDeclarationValidation:
    def test_deterministic_requires_zero_tolerance(self) -> None:
        with pytest.raises(ValidationError):
            NondeterminismDeclaration(
                stage="backtest", deterministic=True, tolerance=1e-6
            )

    def test_nondeterministic_requires_positive_tolerance(self) -> None:
        """不允许'无限容差'。"""
        with pytest.raises(ValidationError) as exc:
            NondeterminismDeclaration(
                stage="backtest", deterministic=False,
                kind=NondeterminismKind.GPU_FLOAT_REDUCTION,
                tolerance=0.0, reason="GPU 归约顺序",
            )
        assert exc.value.reason_code is ReasonCode.NONDETERMINISTIC_UNDECLARED

    def test_nondeterministic_requires_reason(self) -> None:
        """不允许'我不确定' —— 必须说明来源。"""
        with pytest.raises(ValidationError):
            NondeterminismDeclaration(
                stage="backtest", deterministic=False,
                kind=NondeterminismKind.GPU_FLOAT_REDUCTION,
                tolerance=0.005, reason="",
            )

    def test_nondeterministic_requires_kind(self) -> None:
        with pytest.raises(ValidationError):
            NondeterminismDeclaration(
                stage="backtest", deterministic=False,
                kind=None, tolerance=0.005, reason="未知来源",
            )

    def test_valid_nondeterministic_declaration(self) -> None:
        decl = NondeterminismDeclaration(
            stage="llm_inference", deterministic=False,
            kind=NondeterminismKind.GPU_FLOAT_REDUCTION,
            tolerance=0.005, reason="GPU 浮点归约顺序不确定",
            mitigation="容差 0.5%",
        )
        assert decl.tolerance == 0.005


class TestRegistry:
    def test_declare_and_get(self) -> None:
        registry = DeterminismRegistry()
        registry.declare_deterministic("backtest_simulation")
        assert registry.get("backtest_simulation").deterministic is True

    def test_undeclared_stages_listed(self) -> None:
        """未登记的环节必须能被查出 —— 防止'悄悄不确定'。"""
        registry = DeterminismRegistry()
        registry.declare_deterministic("backtest_simulation")
        undeclared = registry.undeclared_stages()
        assert "backtest_simulation" not in undeclared
        assert "llm_inference" in undeclared

    def test_coverage_must_reach_100_percent(self) -> None:
        registry = DeterminismRegistry()
        assert registry.coverage() == 0.0
        for stage in DeterminismRegistry.KNOWN_STAGES:
            registry.declare_deterministic(stage)
        assert registry.coverage() == 1.0

    def test_nondeterministic_stages_tracked(self) -> None:
        registry = DeterminismRegistry()
        registry.declare_deterministic("backtest_simulation")
        registry.declare_nondeterministic(
            "llm_inference", kind=NondeterminismKind.GPU_FLOAT_REDUCTION,
            tolerance=0.005, reason="GPU 归约顺序",
        )
        assert registry.nondeterministic_stages() == ("llm_inference",)

    def test_to_dict_shape(self) -> None:
        registry = DeterminismRegistry()
        registry.declare_deterministic("backtest_simulation")
        data = registry.to_dict()
        assert set(data) == {
            "declarations", "nondeterministic_stages",
            "undeclared_stages", "coverage", "baselines",
        }


class TestBaselineGate:
    def _fully_declared(self) -> DeterminismRegistry:
        registry = DeterminismRegistry()
        for stage in DeterminismRegistry.KNOWN_STAGES:
            registry.declare_deterministic(stage)
        return registry

    def test_all_deterministic_no_baseline_needed(self) -> None:
        registry = self._fully_declared()
        ok, reasons = BaselineGate(registry).check(run_id="r1")
        assert ok is True
        assert reasons == []

    def test_undeclared_stage_blocks(self) -> None:
        registry = DeterminismRegistry()
        registry.declare_deterministic("backtest_simulation")
        ok, reasons = BaselineGate(registry).check(run_id="r1")
        assert ok is False
        assert any("未登记" in r for r in reasons)

    def test_nondeterministic_without_baseline_blocks(self) -> None:
        """声明了非确定性却没有基线 —— 不允许'先上线再补'。"""
        registry = self._fully_declared()
        registry.declare_nondeterministic(
            "llm_inference", kind=NondeterminismKind.GPU_FLOAT_REDUCTION,
            tolerance=0.005, reason="GPU 归约顺序",
        )
        ok, reasons = BaselineGate(registry).check(run_id="r1")
        assert ok is False
        assert any("确定性基线" in r for r in reasons)

    def test_nondeterministic_with_baseline_passes(self) -> None:
        registry = self._fully_declared()
        registry.declare_nondeterministic(
            "llm_inference", kind=NondeterminismKind.GPU_FLOAT_REDUCTION,
            tolerance=0.005, reason="GPU 归约顺序",
        )
        registry.register_baseline(run_id="r1", config_hash="cfg1")
        ok, reasons = BaselineGate(registry).check(run_id="r1")
        assert ok is True, reasons

    def test_baseline_must_be_verified(self) -> None:
        registry = self._fully_declared()
        registry.declare_nondeterministic(
            "llm_inference", kind=NondeterminismKind.GPU_FLOAT_REDUCTION,
            tolerance=0.005, reason="GPU 归约顺序",
        )
        baseline = registry.register_baseline(run_id="r1")
        baseline.verified = False
        ok, reasons = BaselineGate(registry).check(run_id="r1")
        assert ok is False
        assert any("未通过验证" in r for r in reasons)

    def test_baseline_is_deterministic_itself(self) -> None:
        """基线本身必须是确定性的 —— 非确定性基线没有基准意义。"""
        registry = DeterminismRegistry()
        baseline = registry.register_baseline(run_id="r1")
        assert baseline.declaration.deterministic is True
        assert baseline.verified is True
