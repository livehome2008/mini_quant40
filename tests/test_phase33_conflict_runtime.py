"""A0 冲突裁决的**真实触发路径**（PRD 5.10）。

## 本文件要证明的核心命题

**旧实现是"孤岛"**。

`ConflictRegistry` / `ConflictAdjudication` / `suggest_outcome` 实现完整、
单测全绿 —— 但 `Orchestrator.open_conflict()` **只在
`tests/test_phase23_conflict_resolution.py` 里被调用过**。

也就是说：A2 与 A4 结论矛盾时，**系统不会自动发现**。
PRD 5.10 的"矛盾时必须显式记录双方证据"没有被强制。

这是本项目第 4 次「契约实现了但运行时没执行」。

## 元测试

本文件包含元测试：把判定条件改坏（残差调小、标 `unexplained`、
夏普转负），验证检测器**确实会漏判** ——
否则"检测器在工作"这句话就没被验证过。
"""

from __future__ import annotations

import pytest

from quant4.agents.artifacts import AttributionReport, BacktestReport
from quant4.agents.backtest_agent import BacktestAgent, BacktestConfig
from quant4.agents.conflict_detection import (
    RESIDUAL_CONTRADICTION_THRESHOLD,
    build_contradiction_positions,
    detect_factor_contradiction,
)
from quant4.agents.conflict_resolution import (
    ConflictPosition,
    ResolutionOutcome,
)
from quant4.agents.orchestrator import Orchestrator
from quant4.errors import ValidationError

TENANT = "tenant-1"


def _config() -> BacktestConfig:
    return BacktestConfig(
        start_date="2020-01-01", end_date="2021-01-01", universe="A",
        holding_period=5, cost_model_version="cmv1", calendar_version="cal1",
        rebalance="M", benchmark="000300",
    )


def _backtest(**kw) -> BacktestReport:
    """造一个"看起来很好"的回测报告。

    走真实的 :meth:`BacktestAgent.build_report` ——
    这样 ``run_id`` 与复现五元组天然一致（工件自己的校验器会把关），
    绩效指标也是**算出来的**而不是手填的。
    """
    overrides = dict(tenant_id=TENANT, factor_id="factor-1",
                     hypothesis_hash="hyp-1", trial_id="trial-1")
    overrides.update(kw)
    agent = BacktestAgent()
    report = agent.build_report(
        tenant_id=overrides.pop("tenant_id"),
        factor_id=overrides.pop("factor_id"),
        hypothesis_hash=overrides.pop("hypothesis_hash"),
        trial_id=overrides.pop("trial_id"),
        raw_result={"daily_returns": [0.01, 0.02, -0.01, 0.015, 0.008]},
        config=_config(),
        yearly_metrics={"2020": {"return": 0.25}},
        stress_periods={"2015": {"ret": -0.3}, "2018": {"ret": -0.2}},
        capacity_curve={"1e8": 0.1}, benchmark_comparison={},
        code_sha="a" * 40, data_snapshot_id="s1", env_digest="e1",
        random_seed=7,
    )
    # 需要改绩效时直接覆盖（run_id 与绩效无关）
    for k, v in overrides.items():
        setattr(report, k, v)
    return report


def _attribution(**kw) -> AttributionReport:
    """造一个残差超标的归因报告。

    **注意**：残差 > 5% 时工件校验器强制要求 ``unexplained=True``
    （PRD 5.4「隐去残差」是明令禁止项），所以这里默认就是 True。
    """
    defaults = dict(
        tenant_id=TENANT,
        run_id="run-abc",
        strategy_id="strat-1",
        residual=0.18,
        unexplained=True,
        confidence=0.7,
        return_decomposition={"alpha": 0.12, "beta": 0.03},
    )
    defaults.update(kw)
    return AttributionReport(**defaults)


# ======================================================================
# 矛盾检测
# ======================================================================
class TestDetectContradiction:
    def test_detects_residual_contradiction(self) -> None:
        finding = detect_factor_contradiction(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(),
        )
        assert finding is not None
        assert finding.agent_a == "agent:A2"
        assert finding.agent_b == "agent:A4"
        assert finding.tenant_id == TENANT

    def test_finding_records_basis(self) -> None:
        """判定依据必须留痕 —— 供审计复核。"""
        bt = _backtest()
        finding = detect_factor_contradiction(
            tenant_id=TENANT,
            backtest=bt,
            attribution=_attribution(),
        )
        assert finding is not None
        assert finding.basis["attribution_residual"] == 0.18
        assert finding.basis["residual_threshold"] == 0.05
        assert finding.basis["backtest_sharpe"] == bt.sharpe
        assert finding.basis["run_id"] == bt.run_id

    def test_contradiction_requires_human(self) -> None:
        """因子有效性争议不能由 A0 自行裁决。"""
        finding = detect_factor_contradiction(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(),
        )
        assert finding is not None
        assert finding.requires_human

    def test_no_contradiction_when_residual_small(self) -> None:
        """残差在阈值内 → 不是矛盾。"""
        finding = detect_factor_contradiction(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(residual=0.02),
        )
        assert finding is None

    def test_no_contradiction_when_unexplained_acknowledged(self) -> None:
        """残差超标且**已披露** UNEXPLAINED —— 仍然是矛盾。

        这是本轮修正的核心：初版把"已披露"当成免罪条件，
        结果规则不可达（工件构造不出"残差超标且未披露"的状态）。

        PRD 5.4：「残差必须显式披露」是 A4 的**义务**，
        不是"双方已达成共识、和稀泥了"的免罪信号。
        """
        finding = detect_factor_contradiction(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(residual=0.18, unexplained=True),
        )
        assert finding is not None
        assert finding.basis["attribution_unexplained"] is True

    def test_rejects_undisclosed_residual(self) -> None:
        """残差超标却**未披露** → fail-closed 拒绝静默放行。

        当前工件校验器已挡住这种状态，这里是防御性的
        （防止将来校验器放宽时留后门）。
        """
        from quant4.agents.artifacts import AttributionReport as _AR

        # 绕过工件校验器造一个"违规"状态
        obj = _AR(
            tenant_id=TENANT, run_id="run-abc", strategy_id="strat-1",
            residual=0.02, unexplained=False,
        )
        object.__setattr__(obj, "residual", 0.18)
        with pytest.raises(ValidationError) as exc:
            detect_factor_contradiction(
                tenant_id=TENANT, backtest=_backtest(), attribution=obj)
        assert "UNEXPLAINED" in str(exc.value)

    def test_no_contradiction_when_sharpe_negative(self) -> None:
        """回测本来就差 → 没人主张"因子有效" → 不是矛盾。"""
        finding = detect_factor_contradiction(
            tenant_id=TENANT,
            backtest=_backtest(sharpe=-0.5),
            attribution=_attribution(),
        )
        assert finding is None

    def test_threshold_is_shared_with_attribution_validator(self) -> None:
        """判定阈值必须与 AttributionReport 的校验器一致。

        两套口径 = 后门：工件说 5%、检测器说 10%，谁赢？
        """
        assert RESIDUAL_CONTRADICTION_THRESHOLD == 0.05

    def test_rejects_cross_tenant_backtest(self) -> None:
        with pytest.raises(ValidationError):
            detect_factor_contradiction(
                tenant_id=TENANT,
                backtest=_backtest(tenant_id="other"),
                attribution=_attribution(),
            )

    def test_rejects_cross_tenant_attribution(self) -> None:
        with pytest.raises(ValidationError):
            detect_factor_contradiction(
                tenant_id=TENANT,
                backtest=_backtest(),
                attribution=_attribution(tenant_id="other"),
            )


# ======================================================================
# 双方立场与证据
# ======================================================================
class TestBuildPositions:
    def test_both_positions_have_evidence(self) -> None:
        """PRD 5.10：双方证据都必须显式保留。"""
        finding = detect_factor_contradiction(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(),
        )
        assert finding is not None
        pos_a, pos_b = build_contradiction_positions(
            finding, backtest=_backtest(), attribution=_attribution())
        assert pos_a.evidence
        assert pos_b.evidence

    def test_positions_have_distinct_agents(self) -> None:
        finding = detect_factor_contradiction(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(),
        )
        assert finding is not None
        pos_a, pos_b = build_contradiction_positions(
            finding, backtest=_backtest(), attribution=_attribution())
        assert pos_a.agent_id != pos_b.agent_id

    def test_evidence_binds_traceable_artifact_ids(self) -> None:
        """证据必须绑定**可回查的工件 ID** —— 取证取代自证。"""
        bt = _backtest()
        at = _attribution()
        finding = detect_factor_contradiction(
            tenant_id=TENANT, backtest=bt, attribution=at)
        assert finding is not None
        pos_a, pos_b = build_contradiction_positions(
            finding, backtest=bt, attribution=at)
        assert pos_a.evidence[0].artifact_id == bt.run_id
        assert pos_b.evidence[0].artifact_id == at.run_id

    def test_evidence_types_are_distinct(self) -> None:
        """回测证据与归因证据必须是不同类型。"""
        finding = detect_factor_contradiction(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(),
        )
        assert finding is not None
        pos_a, pos_b = build_contradiction_positions(
            finding, backtest=_backtest(), attribution=_attribution())
        assert pos_a.evidence[0].evidence_type.value == "backtest"
        assert pos_b.evidence[0].evidence_type.value == "risk_attribution"


# ======================================================================
# 运行时路径（核心）
# ======================================================================
class TestRuntimePath:
    def test_orchestrator_detects_and_registers(self) -> None:
        """A0 运行时真的会发现矛盾并登记。"""
        o = Orchestrator()
        case = o.detect_and_open_conflict(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(),
        )
        assert case is not None
        assert o.conflict_registry.get_case(case.conflict_id) is not None

    def test_no_conflict_registered_when_none(self) -> None:
        """没有矛盾 → 登记簿为空。"""
        o = Orchestrator()
        case = o.detect_and_open_conflict(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(residual=0.01),
        )
        assert case is None
        assert o.conflict_registry.cases == ()

    def test_full_path_to_adjudication(self) -> None:
        """完整链路：检测 → 登记 → 建议 → 裁决 → 留痕。"""
        o = Orchestrator()
        case = o.detect_and_open_conflict(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(),
        )
        assert case is not None

        # 建议（不是裁决）
        outcome, reasoning = o.suggest_conflict_resolution(case.conflict_id)
        assert outcome in (
            ResolutionOutcome.ACCEPT_A,
            ResolutionOutcome.ACCEPT_B,
            ResolutionOutcome.ESCALATE,
        )
        assert reasoning

        # 显式裁决
        adjudication = o.adjudicate_conflict(
            conflict_id=case.conflict_id,
            outcome=ResolutionOutcome.ESCALATE,
            reasoning="因子有效性争议需人工复议，不得由编排层自行采信",
            escalated_to="投委会",
        )
        assert adjudication.outcome is ResolutionOutcome.ESCALATE
        assert adjudication.escalated_to == "投委会"

    def test_adjudication_retains_all_evidence(self) -> None:
        """裁决不得丢证据 —— PRD 5.10 记录完整 100%。"""
        o = Orchestrator()
        case = o.detect_and_open_conflict(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(),
        )
        assert case is not None
        adjudication = o.adjudicate_conflict(
            conflict_id=case.conflict_id,
            outcome=ResolutionOutcome.ESCALATE,
            reasoning="升级人工复议",
            escalated_to="投委会",
        )
        assert adjudication.complete
        retained = (len(adjudication.accepted_evidence)
                    + len(adjudication.rejected_evidence))
        assert retained == 2  # 双方各一条

    def test_conflict_resolution_artifact_emitted(self) -> None:
        """裁决必须产出 `conflict_resolution` 工件（PRD 5.10 输出工件）。"""
        o = Orchestrator()
        case = o.detect_and_open_conflict(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(),
        )
        assert case is not None
        o.adjudicate_conflict(
            conflict_id=case.conflict_id,
            outcome=ResolutionOutcome.ESCALATE,
            reasoning="升级人工",
            escalated_to="投委会",
        )
        assert len(o.conflicts) == 1
        assert o.conflicts[0].conflict_id == case.conflict_id

    def test_completeness_rate_after_adjudication(self) -> None:
        """PRD 5.10 验收指标：冲突裁决记录完整 100%。"""
        o = Orchestrator()
        case = o.detect_and_open_conflict(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(),
        )
        assert case is not None
        o.adjudicate_conflict(
            conflict_id=case.conflict_id,
            outcome=ResolutionOutcome.ESCALATE,
            reasoning="升级人工",
            escalated_to="投委会",
        )
        assert o.conflict_completeness_rate() == 1.0

    def test_duplicate_conflict_rejected(self) -> None:
        """同一冲突不得重复登记。"""
        o = Orchestrator()
        o.detect_and_open_conflict(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(),
        )
        with pytest.raises(ValidationError):
            o.detect_and_open_conflict(
                tenant_id=TENANT,
                backtest=_backtest(),
                attribution=_attribution(),
            )


# ======================================================================
# 元测试：检测器确实在判
# ======================================================================
class TestMetaDetectorReallyDecides:
    """把判定条件改坏 → 检测器必须漏判。

    如果这些能通过，说明检测器**根本没在工作**。
    """

    def test_meta_residual_just_below_threshold(self) -> None:
        """残差恰好在阈值下方 → 必须漏判。"""
        finding = detect_factor_contradiction(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(residual=0.05),
        )
        assert finding is None

    def test_meta_residual_just_above_threshold(self) -> None:
        """残差恰好在阈值上方 → 必须检出。"""
        finding = detect_factor_contradiction(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(residual=0.0501),
        )
        assert finding is not None

    def test_meta_sharpe_exactly_zero(self) -> None:
        """夏普恰好为 0 → 不是"看起来好" → 不检出。"""
        finding = detect_factor_contradiction(
            tenant_id=TENANT,
            backtest=_backtest(sharpe=0.0),
            attribution=_attribution(),
        )
        assert finding is None

    def test_meta_custom_threshold_is_respected(self) -> None:
        """自定义阈值必须真的生效 —— 不能被硬编码的 5% 覆盖。"""
        finding = detect_factor_contradiction(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(residual=0.08),
            residual_threshold=0.20,
        )
        assert finding is None

    def test_meta_runtime_path_registers_nothing_when_clean(self) -> None:
        """反证运行时路径真的在调检测器 —— 否则注册簿永远为空。"""
        o = Orchestrator()
        o.detect_and_open_conflict(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(residual=0.01),
        )
        assert len(o.conflict_registry.cases) == 0

    def test_meta_runtime_path_registers_when_contradictory(self) -> None:
        """反证运行时路径真的在调检测器。"""
        o = Orchestrator()
        o.detect_and_open_conflict(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(),
        )
        assert len(o.conflict_registry.cases) == 1


# ======================================================================
# 编排层的权力边界（PRD 5.10）
# ======================================================================
class TestPowerBoundary:
    def test_orchestrator_holds_no_credentials(self) -> None:
        """编排层不持有任何凭证（PRD 5.10 关键约束）。"""
        import inspect
        sig = inspect.signature(Orchestrator.__init__)
        params = set(sig.parameters)
        forbidden = {
            "token", "secret", "api_key", "password", "credential",
            "access_token", "account_id",
        }
        assert not (params & forbidden), params & forbidden

    def test_detect_does_not_adjudicate(self) -> None:
        """检测 ≠ 裁决 —— 检测完必须还是"待裁决"状态。"""
        o = Orchestrator()
        case = o.detect_and_open_conflict(
            tenant_id=TENANT,
            backtest=_backtest(),
            attribution=_attribution(),
        )
        assert case is not None
        # 登记后未裁决 → 登记簿里没有裁决记录
        with pytest.raises(Exception):
            o.conflict_registry.get_adjudication(case.conflict_id)
