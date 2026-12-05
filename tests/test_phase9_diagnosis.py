"""PRD 18.2 五步定位法测试。

重点验证：**固定顺序不跳步**、**不强行编故事**（不可归因是合法结论）、
**预注册判别器 vs 事后解释**。
"""

from __future__ import annotations

import pytest

from quant4.errors import ValidationError
from quant4.harness.diagnosis import (
    STEP_ORDER,
    UNATTRIBUTABLE,
    DiagnosisStep,
    FiveStepDiagnosisRunner,
    PreregisteredRegime,
    RegimeSwitchDetector,
)


@pytest.fixture()
def runner() -> FiveStepDiagnosisRunner:
    return FiveStepDiagnosisRunner()


def _all_ok(**overrides):
    payload = dict(
        data_ok=True,
        factor_ok=True,
        portfolio_ok=True,
        execution_ok=True,
        market_ok=True,
    )
    payload.update(overrides)
    return payload


class TestStepOrder:
    def test_five_steps_in_fixed_order(self) -> None:
        assert STEP_ORDER == (
            DiagnosisStep.DATA,
            DiagnosisStep.FACTOR,
            DiagnosisStep.PORTFOLIO,
            DiagnosisStep.EXECUTION,
            DiagnosisStep.MARKET,
        )


class TestFiveStepDiagnosis:
    def test_data_failure_is_first(self, runner: FiveStepDiagnosisRunner) -> None:
        """数据是最先查的一步。"""
        outcome = runner.diagnose(
            strategy_id="s1",
            data_ok=False,
            data_detail="快照 ID 与回测时不一致",
            factor_ok=False, factor_detail="因子也有问题",
            portfolio_ok=True, execution_ok=True, market_ok=True,
        )
        assert outcome.root_cause_step is DiagnosisStep.DATA
        assert outcome.root_cause == "数据侧"

    def test_skips_to_factor_when_data_ok(self, runner: FiveStepDiagnosisRunner) -> None:
        outcome = runner.diagnose(
            strategy_id="s1",
            data_ok=True,
            factor_ok=False, factor_detail="前视扫描有违规",
            portfolio_ok=False, portfolio_detail="约束未满足",
            execution_ok=True, market_ok=True,
        )
        assert outcome.root_cause_step is DiagnosisStep.FACTOR

    def test_skips_to_portfolio(self, runner: FiveStepDiagnosisRunner) -> None:
        outcome = runner.diagnose(
            strategy_id="s1",
            data_ok=True, factor_ok=True,
            portfolio_ok=False, portfolio_detail="风险预算击穿",
            execution_ok=False, execution_detail="滑点超标",
            market_ok=True,
        )
        assert outcome.root_cause_step is DiagnosisStep.PORTFOLIO

    def test_skips_to_execution(self, runner: FiveStepDiagnosisRunner) -> None:
        outcome = runner.diagnose(
            strategy_id="s1",
            data_ok=True, factor_ok=True, portfolio_ok=True,
            execution_ok=False, execution_detail="实际滑点超模型 1.5 倍",
            market_ok=True,
        )
        assert outcome.root_cause_step is DiagnosisStep.EXECUTION
        assert outcome.root_cause == "执行侧"

    def test_skips_to_market(self, runner: FiveStepDiagnosisRunner) -> None:
        outcome = runner.diagnose(
            strategy_id="s1",
            data_ok=True, factor_ok=True, portfolio_ok=True, execution_ok=True,
            market_ok=False, market_detail="市场状态已切换",
        )
        assert outcome.root_cause_step is DiagnosisStep.MARKET
        assert outcome.root_cause == "状态切换"

    def test_ic_cliff_points_to_data_not_factor(
        self, runner: FiveStepDiagnosisRunner
    ) -> None:
        """IC 断崖多为数据/执行问题 —— 不要先动因子。"""
        outcome = runner.diagnose(
            strategy_id="s1",
            data_ok=True,
            factor_ok=False, factor_detail="IC 断崖",
            ic_decay_shape="cliff",
            portfolio_ok=True, execution_ok=True, market_ok=True,
        )
        assert outcome.root_cause_step is DiagnosisStep.FACTOR
        assert "数据或执行" in outcome.explanation

    def test_ic_gradual_points_to_crowding(
        self, runner: FiveStepDiagnosisRunner
    ) -> None:
        """IC 缓降多为因子失效或拥挤。"""
        outcome = runner.diagnose(
            strategy_id="s1",
            data_ok=True,
            factor_ok=False, factor_detail="IC 缓降",
            ic_decay_shape="gradual",
            portfolio_ok=True, execution_ok=True, market_ok=True,
        )
        assert "因子失效或拥挤" in outcome.explanation
        assert "拥挤度" in outcome.remediation

    def test_all_ok_is_unattributable(
        self, runner: FiveStepDiagnosisRunner
    ) -> None:
        """五步都没查到 → 不可归因，不强行编故事。"""
        outcome = runner.diagnose(strategy_id="s1", **_all_ok())
        assert outcome.unattributable
        assert outcome.root_cause == UNATTRIBUTABLE
        assert outcome.root_cause_step is None
        assert "不强行编故事" in outcome.remediation

    def test_step_findings_recorded(self, runner: FiveStepDiagnosisRunner) -> None:
        outcome = runner.diagnose(strategy_id="s1", **_all_ok())
        for step in STEP_ORDER:
            assert step.value in outcome.step_findings

    def test_outcome_serializable(self, runner: FiveStepDiagnosisRunner) -> None:
        outcome = runner.diagnose(
            strategy_id="s1",
            data_ok=False, data_detail="x",
            factor_ok=True, portfolio_ok=True, execution_ok=True, market_ok=True,
        )
        data = outcome.to_dict()
        assert data["root_cause_step"] == "data"
        assert data["root_cause"] == "数据侧"


class TestRegimeDetector:
    def test_preregistration_required(self) -> None:
        detector = RegimeSwitchDetector()
        with pytest.raises(ValidationError):
            detector.get("regime_1")

    def test_cannot_overwrite_preregistered(self) -> None:
        detector = RegimeSwitchDetector()
        regime = PreregisteredRegime(
            regime_id="r1", rule="波动率分位 > 80%",
            preregistered_at="2026-01-01", expected_behavior="震荡",
        )
        detector.preregister(regime)
        with pytest.raises(ValidationError):
            detector.preregister(regime)

    def test_post_hoc_detector_not_usable_as_root_cause(self) -> None:
        """判别器预注册晚于上线 → 事后解释，不可作根因。"""
        detector = RegimeSwitchDetector()
        detector.preregister(PreregisteredRegime(
            regime_id="r1", rule="波动率分位 > 80%",
            preregistered_at="2026-06-01", expected_behavior="震荡",
        ))
        result = detector.detect_switch(
            regime_id="r1", strategy_launched_at="2026-01-01",
            current_regime="高波动", behavior_changed=True,
        )
        assert result["usable_as_root_cause"] is False
        assert "事后解释" in result["reason"]

    def test_preregistered_detector_usable(self) -> None:
        detector = RegimeSwitchDetector()
        detector.preregister(PreregisteredRegime(
            regime_id="r1", rule="波动率分位 > 80%",
            preregistered_at="2026-01-01", expected_behavior="震荡",
        ))
        result = detector.detect_switch(
            regime_id="r1", strategy_launched_at="2026-03-01",
            current_regime="高波动", behavior_changed=True,
        )
        assert result["usable_as_root_cause"] is True

    def test_no_switch_not_root_cause(self) -> None:
        detector = RegimeSwitchDetector()
        detector.preregister(PreregisteredRegime(
            regime_id="r1", rule="x", preregistered_at="2026-01-01",
            expected_behavior="震荡",
        ))
        result = detector.detect_switch(
            regime_id="r1", strategy_launched_at="2026-03-01",
            current_regime="震荡", behavior_changed=False,
        )
        assert result["usable_as_root_cause"] is False
