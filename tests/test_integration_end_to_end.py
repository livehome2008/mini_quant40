"""端到端集成测试：完整研究流 + 执行流。

覆盖 PRD 的**核心叙事**：
假设 → 数据 → 因子 → 回测 → 过拟合 → 归因 → 合规 → 审批 → 上线 → 监控 → 熔断。

以及**三条核心红线**：
1. 自然语言永不成单；
2. HARKing 被哈希拦截；
3. 门禁 fail-closed。
"""

from __future__ import annotations

import time

import pytest

from quant4.agents.backtest_agent import BacktestAgent, BacktestConfig, Bar, CostModel
from quant4.agents.data_agent import DataAgent, DataRequest
from quant4.agents.factor_agent import FactorAgent, FactorProposal
from quant4.agents.monitoring_agent import MonitoringAgent
from quant4.common.enums import Action, Domain, GateCode, LifecycleState, Verdict
from quant4.harness.approval import ApprovalWorkflow
from quant4.harness.audit import AuditLog, KillSwitch
from quant4.harness.gates import GateContext, GateEngine
from quant4.harness.hypothesis import HypothesisCard, HypothesisVault
from quant4.harness.ledger import Decision, EventType, EvidenceLedger
from quant4.harness.order_firewall import OrderFirewall, OrderSpec
from quant4.harness.permission import PermissionFabric
from quant4.harness.repro import ReproEngine, ReproLevel
from quant4.harness.trials import TrialOutcome, TrialRegistry
from quant4.lifecycle import DualLoopOrchestrator, LifecycleMachine, LoopOutcome, LoopStage


@pytest.fixture
def platform():
    """搭建完整的治理平台。"""

    class Platform:
        pass

    p = Platform()
    p.ledger = EvidenceLedger()
    p.gates = GateEngine()
    p.vault = HypothesisVault()
    p.trials = TrialRegistry(default_quota=500)
    p.approvals = ApprovalWorkflow()
    p.audit = AuditLog()
    p.kill_switch = KillSwitch()
    p.fabric = PermissionFabric(secret="integration-secret")
    p.fabric.grant(
        "agent:A1", Domain.RESEARCH,
        {Action.READ_DATA, Action.WRITE_ARTIFACT, Action.COMPUTE},
    )
    p.fabric.grant(
        "agent:A3", Domain.RESEARCH,
        {Action.READ_DATA, Action.WRITE_ARTIFACT, Action.COMPUTE},
    )
    p.fabric.grant("agent:A8", Domain.PROD, {Action.SUBMIT_ORDER})
    p.repro = ReproEngine()
    p.machine = LifecycleMachine()
    p.data_agent = DataAgent(
        data_dictionary={"daily.close": "收盘价", "daily.volume": "成交量"}
    )
    p.factor_agent = FactorAgent()
    p.backtest_agent = BacktestAgent(cost_model=CostModel(version="v1"))
    p.monitor = MonitoringAgent()
    p.firewall = OrderFirewall()
    return p


def _hypothesis_card() -> HypothesisCard:
    return HypothesisCard(
        hypothesis_id="hyp-1",
        tenant_id="t1",
        economic_logic="短期资金压力推高成交量，价格超调后在 5 个交易日内均值回归",
        falsifiable_prediction="在震荡市该因子 T+5 日 IC 大于 0.02，且分年度 IC 同号率不低于 70%",
        applicable_regime="高换手震荡市",
        failure_condition="若趋势市占比超过 60%，本假设失效",
        data_dependency="daily.close, daily.volume",
        researcher="R1:alice",
    )


def _g2_kwargs(hypothesis_hash: str) -> dict:
    return dict(
        signed_hypothesis_hash=hypothesis_hash,
        report_hypothesis_hash=hypothesis_hash,
        field_level_lookahead_violations=0,
        logic_level_lookahead_violations=0,
        cost_model_version="v1",
        has_full_period=True,
        yearly_metrics_count=5,
        stress_period_count=2,
        has_capacity_curve=True,
        same_benchmark_window=True,
        same_benchmark_universe=True,
    )


# ======================================================================
# 完整研究流
# ======================================================================
def test_full_research_flow_through_all_gates(platform):
    """一条完整的策略从假设走到上线授权，全部通过。"""
    ctx = GateContext(subject_id="st-1", tenant_id="t1")

    # ---------- G0：假设门 + 哈希锁定 ----------
    card = _hypothesis_card()
    g0 = platform.gates.gate_hypothesis(
        ctx,
        card={
            "hypothesis_id": card.hypothesis_id,
            "economic_logic": card.economic_logic,
            "falsifiable_prediction": card.falsifiable_prediction,
            "applicable_regime": card.applicable_regime,
            "failure_condition": card.failure_condition,
            "data_dependency": card.data_dependency,
        },
    )
    assert g0.verdict is Verdict.PASS
    locked = platform.vault.lock(card, signed_by="R2:director")
    hyp_event = platform.ledger.append(
        event_type=EventType.HYPOTHESIS_SIGNED, actor="R2:director", tenant_id="t1",
        artifact_id=card.hypothesis_id, artifact_hash=locked.hypothesis_hash,
        decision=Decision.PASS,
    )

    # ---------- G1：数据门 ----------
    req = DataRequest(
        request_id="r1", tenant_id="t1", fields=("daily.close", "daily.volume"),
        frequency="daily", start_date="2024-01-01", end_date="2024-06-30",
        universe="A", as_of="2024-06-30",
    )
    rows = [
        {"event_time": f"2024-01-{d:02d}", "publish_time": f"2024-01-{d:02d}",
         "ingest_time": f"2024-01-{d:02d}"}
        for d in range(1, 20)
    ]
    snapshot = platform.data_agent.build_snapshot(tenant_id="t1", request=req, rows=rows)
    snap_event = platform.ledger.append(
        event_type=EventType.DATA_SNAPSHOT, actor="agent:A1", tenant_id="t1",
        artifact_id=snapshot.snapshot_id, artifact_hash=snapshot.artifact_hash,
    )
    g1 = platform.gates.gate_data(
        ctx, fields=list(req.fields),
        dictionary_fields=list(platform.data_agent._dictionary),
        pit_timestamps_complete=True, coverage=1.0,
        authorization_match=True, checksum_ok=True,
    )
    assert g1.verdict is Verdict.PASS

    # ---------- A2：因子挖掘（辩论） ----------
    proposal = FactorProposal(
        expression="rank(zscore(volume_5)) - rank(zscore(ret_20))",
        operator_count=6,
        economic_logic=card.economic_logic,
        falsifiable_prediction=card.falsifiable_prediction,
        applicable_regime=card.applicable_regime,
        failure_scenarios=[card.failure_condition],
    )
    debate = platform.factor_agent.run_debate(
        tenant_id="t1", proposal=proposal, registered_data_sources=[],
        max_corr_existing=0.2,
        pre_registered_falsification=[card.falsifiable_prediction],
    )
    assert debate.converged is True
    spec = platform.factor_agent.build_factor_spec(
        tenant_id="t1", hypothesis_id="hyp-1", proposal=proposal,
        debate=debate, max_corr_existing=0.2,
    )
    spec_event = platform.ledger.append(
        event_type=EventType.FACTOR_SPEC, actor="agent:A2", tenant_id="t1",
        artifact_id=spec.factor_id, artifact_hash=spec.artifact_hash,
        evidence_refs=(hyp_event.event_id,),
    )

    # ---------- A3：回测（先登记试验） ----------
    trial = platform.trials.register(
        hypothesis_id="hyp-1", hypothesis_hash=locked.hypothesis_hash,
        snapshot_id=snapshot.snapshot_id, config_hash="cfg-1",
        researcher="R1:alice", factor_spec_hash=spec.artifact_hash,
        outcome=TrialOutcome.SUCCESS,
    )
    bars = [
        Bar(ts=f"2024-01-{i+1:02d}", symbol="600000", close=10.0 + i * 0.05, volume=1e8)
        for i in range(19)
    ]
    config = BacktestConfig(
        start_date="2024-01-01", end_date="2024-06-30", universe="A",
        holding_period=1, rebalance="D", benchmark="000300",
        cost_model_version="v1", calendar_version="cn-v1",
    )
    raw = platform.backtest_agent.engine.run(
        bars=bars, signals={"2024-01-01": {"600000": 1.0}}, config=config
    )
    report = platform.backtest_agent.build_report(
        tenant_id="t1", factor_id=spec.factor_id, hypothesis_hash=locked.hypothesis_hash,
        trial_id=trial.trial_id, raw_result=raw, config=config,
        yearly_metrics={"2024": {"return": 0.05}},
        stress_periods={"2020": {"ret": -0.1}, "2022": {"ret": -0.08}},
        capacity_curve={"10M": 0.05, "100M": 0.02},
        benchmark_comparison={"excess": 0.01},
    )
    platform.ledger.append(
        event_type=EventType.BACKTEST_RUN, actor="agent:A3", tenant_id="t1",
        artifact_id=report.run_id, artifact_hash=report.artifact_hash,
        evidence_refs=(spec_event.event_id, snap_event.event_id),
    )

    # ---------- G2：回测门 ----------
    g2 = platform.gates.gate_backtest(ctx, **_g2_kwargs(locked.hypothesis_hash))
    assert g2.verdict is Verdict.PASS

    # ---------- G3：过拟合门 ----------
    g3 = platform.gates.gate_overfitting(
        ctx, trial_count=platform.trials.total_trials(),
        registry_trustworthy=platform.trials.is_denominator_trustworthy(),
        metrics={"failed_checks": []}, thresholds={"dsr": 0.95},
    )
    assert g3.verdict is Verdict.PASS

    # ---------- G4：归因门 ----------
    g4 = platform.gates.gate_attribution(
        ctx, residual=0.01, exposure_as_expected=True,
        strategy_correlation=0.2, returns_explainable=True,
    )
    assert g4.verdict is Verdict.PASS

    # ---------- G5：合规门 ----------
    g5 = platform.gates.gate_compliance(
        ctx, filing_status_valid=True, no_trading_pattern_anomaly=True,
        no_isolation_wall_hit=True, disclosure_consistent=True,
        evidence_pack_complete=True, signed_by_compliance_officer=True,
    )
    assert g5.verdict is Verdict.PASS

    # ---------- 审批（G6 双人放行） ----------
    approval = platform.approvals.submit(
        subject_id="st-1", tenant_id="t1", gate_code=GateCode.G6_LAUNCH,
        submitted_by="R1:alice", required_approvals=2,
    )
    platform.approvals.approve(approval.approval_id, "R5:chair")
    platform.approvals.approve(approval.approval_id, "R3:risk")
    assert approval.status.value == "approved"

    # ---------- G6：上线门 ----------
    g6 = platform.gates.gate_launch(
        ctx, approver_1="R5:chair", approver_2="R3:risk",
        quota_matches_capacity=True, portfolio_correlation=0.2,
        marginal_information_ratio=0.3, stress_test_passed=True,
        rollback_plan="48h 内回滚到 paper",
        submitted_by="R1:alice",
        repro_level="L2", repro_consistent=True,
    )
    assert g6.verdict is Verdict.PASS

    # ---------- 证据链完整 ----------
    assert platform.ledger.verify_chain() is True
    lineage = platform.ledger.trace_lineage(report.run_id)
    assert snapshot.snapshot_id in lineage


# ======================================================================
# 红线 1：HARKing 被拦截
# ======================================================================
def test_harking_after_lock_is_detected(platform):
    card = _hypothesis_card()
    locked = platform.vault.lock(card, signed_by="R2:director")

    # 研究员看完结果后改假设
    card.economic_logic = "改写后的逻辑，看起来好很多"

    with pytest.raises(Exception):
        platform.vault.assert_valid("hyp-1")
    assert platform.vault.verify("hyp-1") is False


def test_report_hash_mismatch_blocks(platform):
    card = _hypothesis_card()
    locked = platform.vault.lock(card, signed_by="R2:director")
    with pytest.raises(Exception):
        platform.vault.check_report_hash("hyp-1", "fake-hash")


def test_g2_detects_hash_mismatch(platform):
    ctx = GateContext(subject_id="st-1", tenant_id="t1")
    kwargs = _g2_kwargs("hash-A")
    kwargs["report_hypothesis_hash"] = "hash-B"
    decision = platform.gates.gate_backtest(ctx, **kwargs)
    assert decision.verdict is Verdict.REJECT
    assert any("HARKing" in g for g in decision.gaps)


# ======================================================================
# 红线 2：自然语言永不成单
# ======================================================================
def test_natural_language_never_becomes_an_order(platform):
    with pytest.raises(Exception):
        platform.firewall.validate_schema(
            {
                "symbol": "600000",
                "side": "buy",
                "qty": 1000,
                "natural_language": "if the market drops, buy aggressively",
            }
        )


def test_full_order_path_with_authorization(platform):
    payload = {
        "strategy_id": "st-1", "tenant_id": "t1", "symbol": "600000",
        "side": "buy", "qty": 1000, "price_type": "limit", "limit_price": 10.0,
        "account_id": "acct-1",
    }
    spec = OrderSpec(**payload)
    now = time.time()
    grant = platform.firewall.authorizer.issue(
        order_id=spec.order_id, strategy_id=spec.strategy_id,
        account_id=spec.account_id, quota=2000,
        window_start=now - 1, window_end=now + 300,
        operators=["R6:supervisor", "R3:risk"],
    )
    result = platform.firewall.submit(
        payload, grant=grant,
        risk_context={
            "portfolio_value": 1e9, "current_position_value": 0, "available_cash": 1e9
        },
        now=now,
    )
    assert result["status"] == "ACCEPTED"
    # 一单一令：同一授权不能复用
    with pytest.raises(Exception):
        platform.firewall.submit(
            payload, grant=grant,
            risk_context={"portfolio_value": 1e9, "current_position_value": 0},
            now=now,
        )


def test_agent_token_for_research_cannot_submit_orders(platform):
    with pytest.raises(Exception):
        platform.fabric.issue_token(
            subject="agent:A3", tenant_id="t1", domain=Domain.RESEARCH,
            action=Action.SUBMIT_ORDER,
        )


# ======================================================================
# 红线 3：门禁 fail-closed
# ======================================================================
def test_all_gates_fail_closed_when_service_down(platform):
    platform.gates.set_available(False)
    ctx = GateContext(subject_id="st-1", tenant_id="t1")
    with pytest.raises(Exception):
        platform.gates.gate_hypothesis(ctx, card={})
    with pytest.raises(Exception):
        platform.gates.gate_overfitting(
            ctx, trial_count=10, registry_trustworthy=True, metrics={}, thresholds={}
        )
    with pytest.raises(Exception):
        platform.gates.gate_launch(
            ctx, approver_1="a", approver_2="b", quota_matches_capacity=True,
            portfolio_correlation=0.1, marginal_information_ratio=0.2,
            stress_test_passed=True, rollback_plan="p",
        )


# ======================================================================
# 复现：同输入同输出
# ======================================================================
def test_repro_bundle_is_deterministic():
    engine = ReproEngine()
    kwargs = dict(
        run_id="run-1", code_sha="sha", data_snapshot_id="snap",
        config={"start_date": "2024-01-01", "end_date": "2024-06-30",
                "rebalance": "M", "holding_period": 20},
        env_digest="img@sha256:abc", random_seed=42,
        cost_model_version="v1", risk_model_version="barra",
        calendar_version="cn-v1",
    )
    a = engine.build_bundle(**kwargs)
    b = engine.build_bundle(**kwargs)
    assert a.bundle_hash() == b.bundle_hash()
    assert engine.compare_fingerprints(a, b).consistent is True


def test_daily_series_repro_is_exact(platform):
    series = [0.001, -0.002, 0.003, 0.0005]
    cmp = platform.repro.compare_daily_series(series, list(series))
    assert cmp.consistent is True
    assert cmp.level is ReproLevel.L2_DAILY


# ======================================================================
# 监控 → 熔断 → 内环回外环
# ======================================================================
def test_monitor_alert_triggers_risk_action_and_kill_switch(platform):
    alert = platform.monitor.build_alert(
        tenant_id="t1", strategy_id="st-1", metric="drawdown", actual=0.12,
    )
    assert alert.level == "P0"
    assert alert.action_taken == "escalate_to_risk_manager"

    action = platform.monitor.propose_risk_action(
        tenant_id="t1", action_type="halt_all", target="st-1", reason="回撤超限",
    )
    assert action.action_type == "halt_all"

    platform.kill_switch.trigger("回撤超限")
    assert platform.kill_switch.is_active is True
    platform.audit.record(
        event_type="kill_switch", actor="R3:risk", actor_type="human",
        tenant_id="t1", action="halt_all", resource="st-1", decision="anomaly",
    )
    assert platform.audit.coverage(["R3:risk"]) == 1.0


def test_inner_loop_pulls_strategy_back_to_outer_loop(platform):
    orch = DualLoopOrchestrator()
    outer = (
        LoopStage.RESEARCH_HYPOTHESIS, LoopStage.RESEARCH_DATA,
        LoopStage.RESEARCH_FACTOR, LoopStage.RESEARCH_BACKTEST,
        LoopStage.RESEARCH_ATTRIBUTION, LoopStage.RESEARCH_COMPLIANCE,
        LoopStage.RESEARCH_APPROVAL, LoopStage.RESEARCH_LAUNCH,
    )
    inner = (
        LoopStage.EXECUTION_MONITOR, LoopStage.EXECUTION_ALERT,
        LoopStage.EXECUTION_RISK_ACTION, LoopStage.EXECUTION_REVIEW,
    )
    for stage in outer + inner:
        orch.register(
            stage, lambda ctx, s=stage: LoopOutcome(stage=s, verdict=Verdict.PASS)
        )
    orch.enter_inner_loop(LoopStage.EXECUTION_MONITOR)
    orch.reenter_outer_loop(LoopStage.RESEARCH_BACKTEST)
    assert orch.current_stage is LoopStage.RESEARCH_BACKTEST
    assert orch.reentry_count == 1


# ======================================================================
# 试验分母：真实 N
# ======================================================================
def test_denominator_counts_failures(platform):
    for i in range(5):
        platform.trials.register(
            hypothesis_id="hyp-1", hypothesis_hash="hh", snapshot_id="snap",
            config_hash="cfg", researcher="R1:alice",
            outcome=TrialOutcome.FAILED if i % 2 else TrialOutcome.SUCCESS,
        )
    assert platform.trials.total_trials() == 5
    assert platform.trials.failed_count() == 2
    assert platform.trials.is_denominator_trustworthy() is True


def test_g3_blocked_without_registry_entry(platform):
    ctx = GateContext(subject_id="st-1", tenant_id="t1")
    decision = platform.gates.gate_overfitting(
        ctx, trial_count=0, registry_trustworthy=True, metrics={}, thresholds={}
    )
    assert decision.verdict is Verdict.BLOCKED


# ======================================================================
# 生命周期与上线
# ======================================================================
def test_strategy_reaches_live_with_full_gate_pass(platform):
    machine = platform.machine
    machine.create(strategy_id="st-1", tenant_id="t1")
    path = [
        LifecycleState.HYPOTHESIS_PENDING, LifecycleState.HYPOTHESIS_LOCKED,
        LifecycleState.BACKTESTING, LifecycleState.VALIDATED,
        LifecycleState.ATTRIBUTION_PENDING, LifecycleState.COMPLIANCE_PENDING,
        LifecycleState.APPROVED, LifecycleState.PAPER, LifecycleState.LIVE,
    ]
    for target in path:
        machine.transition(
            strategy_id="st-1", tenant_id="t1", to_state=target,
            actor="R5:chair", actor_type="human", human_confirmed=True,
        )
    assert machine.state_of("st-1") is LifecycleState.LIVE
