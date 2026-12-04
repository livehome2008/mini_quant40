"""Phase 5：Agent 层 A0–A9。"""

from __future__ import annotations

import pytest

from quant4.agents import (
    ALERT_LEVELS,
    MISSING,
    REFUSAL_MESSAGE,
    AttributionAgent,
    BacktestAgent,
    BacktestConfig,
    Bar,
    ComplianceAgent,
    ComplianceRule,
    DataAgent,
    DataRequest,
    DataSource,
    DebateOutcome,
    Document,
    ExecutionAgent,
    FactorAgent,
    FactorProposal,
    MonitoringAgent,
    Orchestrator,
    PortfolioAgent,
    PortfolioConstraints,
    RetrievalAgent,
    SimpleKeywordIndex,
    Task,
    build_order_spec,
)
from quant4.agents.attribution_agent import BrinsonAttribution
from quant4.agents.backtest_agent import CostModel
from quant4.agents.compliance_agent import ComplianceAgent as CA
from quant4.common.enums import AutonomyLevel, Domain
from quant4.harness.order_firewall import PriceType, Side
from quant4.domain.base import Artifact
from quant4.errors import QuantError, ReasonCode


# ======================================================================
# BaseAgent 契约
# ======================================================================
def test_agent_failure_is_explicit_with_reason_code():
    agent = DataAgent(data_dictionary={"daily.close": "收盘价"})
    task = Task(
        task_id="t1",
        tenant_id="t1",
        agent_id="agent:A1",
        payload={"request": "not-a-request"},
    )
    result = agent.execute(task)
    assert result.ok is False
    assert result.artifact is None
    assert result.reason_code == ReasonCode.INVALID_ARGUMENT.value


def test_agent_is_idempotent_same_task_id():
    agent = DataAgent(data_dictionary={"daily.close": "收盘价"})
    req = DataRequest(
        request_id="r1", tenant_id="t1", fields=("daily.close",), frequency="daily",
        start_date="2024-01-01", end_date="2024-01-10", universe="A", as_of="2024-01-10",
    )
    rows = [
        {"event_time": "2024-01-02", "publish_time": "2024-01-02", "ingest_time": "2024-01-02"}
    ]
    task = Task(task_id="t1", tenant_id="t1", agent_id="agent:A1", payload={"request": req, "rows": rows})
    first = agent.execute(task)
    second = agent.execute(task)
    assert first.artifact is not None and second.artifact is not None
    assert first.artifact.artifact_id == second.artifact.artifact_id


def test_agent_budget_exceeded_fails_explicitly():
    agent = DataAgent(budget_limit=10)
    task = Task(task_id="t1", tenant_id="t1", agent_id="agent:A1", budget=999)
    result = agent.execute(task)
    assert result.ok is False
    assert result.reason_code == ReasonCode.BUDGET_EXCEEDED.value


# ======================================================================
# A1 · 数据
# ======================================================================
def _rows(n: int = 3) -> list[dict]:
    return [
        {"event_time": f"2024-01-0{i+1}", "publish_time": f"2024-01-0{i+1}",
         "ingest_time": f"2024-01-0{i+1}"}
        for i in range(n)
    ]


def test_data_agent_rejects_field_not_in_dictionary():
    agent = DataAgent(data_dictionary={"daily.close": "收盘价"})
    req = DataRequest(
        request_id="r1", tenant_id="t1", fields=("hallucinated.field",), frequency="daily",
        start_date="2024-01-01", end_date="2024-01-10", universe="A", as_of="2024-01-10",
    )
    task = Task(task_id="t1", tenant_id="t1", agent_id="agent:A1", payload={"request": req, "rows": _rows()})
    result = agent.execute(task)
    assert result.ok is False
    assert result.reason_code == ReasonCode.FIELD_NOT_IN_DICTIONARY.value


def test_data_agent_blocks_missing_pit_timestamps():
    agent = DataAgent(data_dictionary={"daily.close": "收盘价"})
    req = DataRequest(
        request_id="r1", tenant_id="t1", fields=("daily.close",), frequency="daily",
        start_date="2024-01-01", end_date="2024-01-10", universe="A", as_of="2024-01-10",
    )
    task = Task(
        task_id="t1", tenant_id="t1", agent_id="agent:A1",
        payload={"request": req, "rows": [{"event_time": "2024-01-01", "publish_time": "2024-01-01"}]},
    )
    result = agent.execute(task)
    assert result.ok is False
    assert result.reason_code == ReasonCode.PIT_VIOLATION.value


def test_data_agent_pit_filter_removes_future_rows():
    agent = DataAgent()
    rows = [
        {"publish_time": "2024-01-01"},
        {"publish_time": "2024-02-01"},
    ]
    visible = agent.filter_by_publish_time(rows, as_of="2024-01-15")
    assert len(visible) == 1
    assert visible[0]["publish_time"] == "2024-01-01"


def test_data_agent_missing_is_not_zero():
    assert MISSING == "MISSING"
    assert MISSING != 0


def test_data_agent_extraction_requires_source_anchor():
    agent = DataAgent()
    result = agent.extract(
        tenant_id="t1", source_doc_id="doc-1", quoted_text="净利润同比增长 30%",
        start_offset=10, end_offset=30, sentiment=0.6, certainty=0.8,
    )
    assert result.source_doc_id == "doc-1"
    assert result.start_offset == 10


def test_data_agent_low_confidence_is_flagged():
    agent = DataAgent()
    result = agent.extract(
        tenant_id="t1", source_doc_id="doc-1", quoted_text="含糊表述",
        start_offset=0, end_offset=4, sentiment=0.0, certainty=0.3, parse_confidence=0.5,
    )
    assert result.low_confidence is True


def test_data_agent_source_unavailable_is_explicit():
    agent = DataAgent(sources=[DataSource(source_id="s1", table="t", fields=(), available=False)])
    with pytest.raises(QuantError) as exc:
        agent.probe_source("s1")
    assert exc.value.reason_code == ReasonCode.SOURCE_UNAVAILABLE


# ======================================================================
# A2 · 因子
# ======================================================================
def _proposal(**overrides) -> FactorProposal:
    kwargs = dict(
        expression="rank(zscore(volume_5)) - rank(zscore(ret_20))",
        operator_count=6,
        economic_logic="短期资金压力推高成交量，随后价格超调并在 5 日内均值回归",
        falsifiable_prediction="该因子在震荡市 T+5 日 IC 显著大于 0.02",
        applicable_regime="高换手震荡市",
        failure_scenarios=["趋势市占比超过 60%"],
    )
    kwargs.update(overrides)
    return FactorProposal(**kwargs)


def test_factor_agent_debate_requires_three_rounds():
    agent = FactorAgent()
    outcome = agent.run_debate(
        tenant_id="t1", proposal=_proposal(), registered_data_sources=[],
        max_corr_existing=0.1, pre_registered_falsification=["T+5 IC > 0.02"],
    )
    assert outcome.converged is True
    assert len(outcome.rounds) >= 3


def test_factor_agent_blocks_unfalsifiable_proposal():
    agent = FactorAgent()
    outcome = agent.run_debate(
        tenant_id="t1", proposal=_proposal(failure_scenarios=[]),
        registered_data_sources=[], max_corr_existing=0.1,
        pre_registered_falsification=["x"],
    )
    assert outcome.converged is False
    assert outcome.status == "LOW_INTERPRETABILITY"


def test_factor_agent_blocks_without_preregistered_falsification():
    agent = FactorAgent()
    outcome = agent.run_debate(
        tenant_id="t1", proposal=_proposal(), registered_data_sources=[],
        max_corr_existing=0.1, pre_registered_falsification=[],
    )
    assert outcome.converged is False
    assert outcome.status == "LOW_INTERPRETABILITY"


def test_factor_agent_debater_rejects_high_correlation():
    agent = FactorAgent()
    outcome = agent.run_debate(
        tenant_id="t1", proposal=_proposal(), registered_data_sources=[],
        max_corr_existing=0.85, pre_registered_falsification=["x"],
    )
    assert outcome.converged is False
    assert any("已有因子" in o for r in outcome.rounds for o in r.debater_objections)


def test_factor_agent_debater_rejects_vague_language():
    agent = FactorAgent()
    outcome = agent.run_debate(
        tenant_id="t1",
        proposal=_proposal(economic_logic="我觉得这个因子肯定有效"),
        registered_data_sources=[], max_corr_existing=0.1,
        pre_registered_falsification=["x"],
    )
    assert outcome.converged is False


def test_factor_agent_debater_rejects_unregistered_source():
    agent = FactorAgent()
    outcome = agent.run_debate(
        tenant_id="t1", proposal=_proposal(literature_refs=["未登记源"]),
        registered_data_sources=[], max_corr_existing=0.1,
        pre_registered_falsification=["x"],
    )
    assert outcome.converged is False


def test_factor_spec_requires_debate_hash():
    agent = FactorAgent()
    proposal = _proposal()
    debate = agent.run_debate(
        tenant_id="t1", proposal=proposal, registered_data_sources=[],
        max_corr_existing=0.1, pre_registered_falsification=["T+5 IC > 0.02"],
    )
    spec = agent.build_factor_spec(
        tenant_id="t1", hypothesis_id="hyp-1", proposal=proposal,
        debate=debate, max_corr_existing=0.1,
    )
    assert spec.debate_hash
    assert spec.debate_rounds >= 3
    assert spec.max_correlation_existing == 0.1


def test_factor_spec_rejects_debate_with_too_few_rounds():
    agent = FactorAgent()
    with pytest.raises(Exception):
        agent.build_factor_spec(
            tenant_id="t1", hypothesis_id="hyp-1", proposal=_proposal(),
            debate=DebateOutcome(converged=True, rounds=[]), max_corr_existing=0.1,
        )


def test_factor_agent_rejects_too_complex_expression():
    agent = FactorAgent()
    outcome = agent.run_debate(
        tenant_id="t1", proposal=_proposal(operator_count=20),
        registered_data_sources=[], max_corr_existing=0.1,
        pre_registered_falsification=["x"],
    )
    assert outcome.converged is False


# ======================================================================
# A3 · 回测
# ======================================================================
def _config() -> BacktestConfig:
    return BacktestConfig(
        start_date="2024-01-01", end_date="2024-02-01", universe="A",
        holding_period=1, rebalance="D", benchmark="000300",
        cost_model_version="v1", calendar_version="cn-v1",
    )


def test_backtest_agent_produces_unfavorable_output():
    agent = BacktestAgent()
    bars = [
        Bar(ts=f"2024-01-{i+1:02d}", symbol="600000", close=10.0 + i * 0.1, volume=1e8)
        for i in range(10)
    ]
    signals = {"2024-01-01": {"600000": 1.0}}
    raw = agent.engine.run(bars=bars, signals=signals, config=_config())
    report = agent.build_report(
        tenant_id="t1", factor_id="fac-1", hypothesis_hash="hh", trial_id="trl-1",
        raw_result=raw, config=_config(),
        yearly_metrics={"2024": {"return": 0.1}},
        stress_periods={"2020crisis": {"ret": -0.2}, "2022bear": {"ret": -0.1}},
        capacity_curve={"10M": 0.05, "100M": 0.01},
        benchmark_comparison={"excess": 0.02},
    )
    assert report.worst_year == "2024"
    assert report.max_drawdown_window is not None
    assert report.capacity_inflection_aum is not None
    assert report.turnover_peak is not None


def test_backtest_blocks_limit_up_buy():
    agent = BacktestAgent()
    bars = [
        Bar(ts="2024-01-01", symbol="600000", close=11.0, volume=1e8, limit_up=True),
        Bar(ts="2024-01-02", symbol="600000", close=11.1, volume=1e8),
    ]
    raw = agent.engine.run(bars=bars, signals={"2024-01-01": {"600000": 1.0}}, config=_config())
    assert any(r["reason"] == "limit_up" for r in raw["rejected"])


def test_backtest_blocks_suspended():
    agent = BacktestAgent()
    bars = [
        Bar(ts="2024-01-01", symbol="600000", close=10.0, volume=1e8, suspended=True),
        Bar(ts="2024-01-02", symbol="600000", close=10.1, volume=1e8),
    ]
    raw = agent.engine.run(bars=bars, signals={"2024-01-01": {"600000": 1.0}}, config=_config())
    assert any(r["reason"] == "suspended" for r in raw["rejected"])


def test_backtest_blocks_st_stock():
    agent = BacktestAgent()
    bars = [
        Bar(ts="2024-01-01", symbol="600000", close=10.0, volume=1e8, is_st=True),
        Bar(ts="2024-01-02", symbol="600000", close=10.1, volume=1e8),
    ]
    raw = agent.engine.run(bars=bars, signals={"2024-01-01": {"600000": 1.0}}, config=_config())
    assert any(r["reason"] == "st" for r in raw["rejected"])


def test_cost_model_includes_stamp_duty_on_sell():
    cm = CostModel(version="v1")
    buy = cm.estimate_cost(100000, is_sell=False, participation=0.01)
    sell = cm.estimate_cost(100000, is_sell=True, participation=0.01)
    assert sell > buy
    assert cm.fingerprint()["version"] == "v1"


def test_backtest_config_hash_includes_cost_model():
    a = BacktestAgent(cost_model=CostModel(version="v1"))
    b = BacktestAgent(cost_model=CostModel(version="v2"))
    assert a.config_hash(_config()) != b.config_hash(_config())


# ======================================================================
# A4 · 归因
# ======================================================================
def test_attribution_residual_over_5pct_must_be_marked():
    agent = AttributionAgent()
    report = agent.build_report(
        tenant_id="t1", run_id="r1", strategy_id="s1",
        return_decomposition={"total": 0.1}, risk_decomposition={}, residual=0.08,
    )
    assert report.unexplained is True


def test_attribution_small_residual_not_flagged():
    agent = AttributionAgent()
    report = agent.build_report(
        tenant_id="t1", run_id="r1", strategy_id="s1",
        return_decomposition={"total": 0.1}, risk_decomposition={}, residual=0.01,
    )
    assert report.unexplained is False


def test_attribution_report_rejects_smoothed_residual():
    with pytest.raises(Exception):
        AttributionAgent().build_report(
            tenant_id="t1", run_id="r1", strategy_id="s1",
            return_decomposition={}, risk_decomposition={}, residual=0.2, unexplained=False,
        )


def test_agent_attribution_must_sum_to_total():
    agent = AttributionAgent()
    with pytest.raises(QuantError) as exc:
        agent.attribute_to_agents(
            tenant_id="t1", run_id="r1", strategy_id="s1",
            return_decomposition={"total": 0.1},
            agent_contributions={"agent:A2": 0.05},
        )
    assert exc.value.reason_code == ReasonCode.SCHEMA_INVALID


def test_agent_attribution_succeeds_when_balanced():
    agent = AttributionAgent()
    report = agent.attribute_to_agents(
        tenant_id="t1", run_id="r1", strategy_id="s1",
        return_decomposition={"total": 0.1},
        agent_contributions={"agent:A2": 0.06, "agent:A3": 0.04},
    )
    assert len(report.agent_level) == 2


def test_brinson_attribution_is_deterministic():
    args = dict(
        portfolio_weights={"A": 0.6, "B": 0.4},
        benchmark_weights={"A": 0.5, "B": 0.5},
        portfolio_returns={"A": 0.10, "B": 0.02},
        benchmark_returns={"A": 0.08, "B": 0.03},
        total_portfolio_return=0.068,
        total_benchmark_return=0.055,
    )
    r1 = BrinsonAttribution.compute(**args)
    r2 = BrinsonAttribution.compute(**args)
    assert r1 == r2
    assert set(r1) == {"allocation", "selection", "interaction", "total", "active_return"}


# ======================================================================
# A5 · 监控
# ======================================================================
def test_monitoring_alert_levels():
    agent = MonitoringAgent()
    assert agent.classify("drawdown", 0.02)[0] == "P3"
    assert agent.classify("drawdown", 0.07)[0] == "P1"
    assert agent.classify("drawdown", 0.15)[0] == "P0"


def test_monitoring_rejects_unregistered_metric():
    agent = MonitoringAgent()
    with pytest.raises(QuantError):
        agent.classify("unknown_metric", 1.0)


def test_monitoring_risk_action_is_unidirectional():
    agent = MonitoringAgent()
    action = agent.propose_risk_action(
        tenant_id="t1", action_type="reduce_leverage", target="st-1", reason="回撤超限",
    )
    assert action.action_type == "reduce_leverage"
    assert action.requires_human_confirmation is True
    with pytest.raises(QuantError):
        agent.propose_risk_action(
            tenant_id="t1", action_type="add_position", target="st-1", reason="x",
        )


def test_monitoring_cannot_resume_strategy():
    agent = MonitoringAgent()
    with pytest.raises(QuantError):
        agent.propose_risk_action(
            tenant_id="t1", action_type="resume_strategy", target="st-1", reason="x",
        )


# ======================================================================
# A6 · 合规
# ======================================================================
def _rules() -> list[ComplianceRule]:
    return [
        ComplianceRule("max_turnover", "第12条", "2026.1", "2026-01-01", "high", "年换手不超过 15 倍"),
        ComplianceRule("max_single_stock_weight", "第18条", "2026.1", "2026-01-01", "high", "单票不超过 10%"),
        ComplianceRule("no_st_trading", "第23条", "2026.1", "2026-01-01", "medium", "禁止交易 ST 股"),
    ]


def test_compliance_detects_rule_hits():
    agent = ComplianceAgent(rules=_rules())
    hits = agent.check_parameters(
        tenant_id="t1", params={"annual_turnover": 20, "max_weight": 0.15, "include_st": True},
    )
    assert len(hits) == 3
    assert all(h.clause_anchor for h in hits)
    assert all(h.rule_version for h in hits)


def test_compliance_rejects_inactive_rule():
    rules = _rules()
    inactive = ComplianceRule("old_rule", "第1条", "2024.1", "2024-01-01", "low", "旧规则", active=False)
    agent = ComplianceAgent(rules=list(rules) + [inactive])
    with pytest.raises(QuantError) as exc:
        agent.lookup_rule("old_rule")
    assert exc.value.reason_code == ReasonCode.CLAUSE_NOT_FOUND


def test_compliance_evidence_pack_requires_manual_items():
    agent = ComplianceAgent(rules=_rules())
    with pytest.raises(Exception):
        agent.build_evidence_pack(
            tenant_id="t1", strategy_id="s1", rule_hits=[], evidence={}, manual_items=[],
        )


def test_compliance_default_manual_items_not_empty():
    agent = ComplianceAgent(rules=_rules())
    items = agent.default_manual_items(checked=["参数集中度"])
    assert items and items[0].startswith("已确认无风险")


def test_compliance_agent_does_not_sign():
    agent = ComplianceAgent(rules=_rules())
    pack = agent.build_evidence_pack(
        tenant_id="t1", strategy_id="s1", rule_hits=[],
        evidence={}, manual_items=agent.default_manual_items(checked=["a"]),
    )
    assert pack.signed_by_compliance_officer is None


# ======================================================================
# A7 · 组合
# ======================================================================
def test_portfolio_returns_infeasible_with_violated_constraints():
    agent = PortfolioAgent()
    result = agent.solve(
        tenant_id="t1", strategy_id="s1",
        target_weights={"600000": 0.5, "600001": 0.5},
        constraints=PortfolioConstraints(max_single_weight=0.10),
    )
    assert result.solver_status == "INFEASIBLE"
    violated = [c.constraint_name for c in result.constraints if not c.satisfied]
    assert "max_single_weight" in violated


def test_portfolio_optimal_when_constraints_met():
    agent = PortfolioAgent()
    result = agent.solve(
        tenant_id="t1", strategy_id="s1",
        target_weights={"600000": 0.05, "600001": 0.05},
    )
    assert result.solver_status == "OPTIMAL"
    assert result.weights


def test_portfolio_does_not_silently_relax_constraints():
    agent = PortfolioAgent()
    result = agent.solve(
        tenant_id="t1", strategy_id="s1",
        target_weights={"600000": 0.5},
        constraints=PortfolioConstraints(max_single_weight=0.10),
    )
    assert result.weights == {}
    assert result.solver_status == "INFEASIBLE"


# ======================================================================
# A8 · 执行
# ======================================================================
def test_execution_agent_builds_order_spec_without_free_text():
    from quant4.harness.order_firewall import OrderSpec as _OrderSpec

    spec = build_order_spec(
        tenant_id="t1", strategy_id="s1", account_id="a1",
        symbol="600000", side=Side.BUY, qty=100, price_type=PriceType.LIMIT, limit_price=10.0,
    )
    assert spec.symbol == "600000"
    assert "instruction" not in _OrderSpec.model_fields


def test_execution_report_has_slippage_decomposition():
    agent = ExecutionAgent()
    report = agent.build_execution_report(
        tenant_id="t1", order_ids=["o1"], algo="vwap",
        fills=[{"order_id": "o1", "ts": "2024-01-01", "symbol": "600000",
                "side": "buy", "price": 10.0, "qty": 100, "slippage": 0.01}],
        slippage_decomposition={"spread": 0.005, "impact": 0.005},
        unfilled_reasons={},
    )
    assert report.slippage_decomposition["spread"] == 0.005
    assert report.fill_rate > 0


# ======================================================================
# A9 · 检索
# ======================================================================
def test_retrieval_returns_chunks_with_anchors():
    index = SimpleKeywordIndex()
    index.add(Document(doc_id="doc-1", version="2026.1", text="动量反转因子在震荡市有效"))
    agent = RetrievalAgent(index=index)
    result = agent.retrieve(tenant_id="t1", query="动量反转")
    assert result.refused is False
    assert result.chunks
    assert result.chunks[0].doc_id == "doc-1"
    assert result.chunks[0].start_offset >= 0


def test_retrieval_refuses_with_fixed_message():
    agent = RetrievalAgent()
    result = agent.retrieve(tenant_id="t1", query="完全不存在的主题")
    assert result.refused is True
    assert result.refusal_message == REFUSAL_MESSAGE
    assert result.chunks == []


def test_retrieval_includes_rejection_library():
    agent = RetrievalAgent()
    result = agent.retrieve(
        tenant_id="t1", query="overfitting",
        rejection_library=[{"approval_id": "a1", "reason_code": "overfitting",
                            "reason_text": "DSR 0.62"}],
    )
    assert result.refused is False
    assert any(c.doc_id.startswith("rejection:") for c in result.chunks)


def test_retrieval_skips_inactive_documents():
    index = SimpleKeywordIndex()
    index.add(Document(doc_id="doc-1", version="2024.1", text="动量反转", active=False))
    agent = RetrievalAgent(index=index)
    result = agent.retrieve(tenant_id="t1", query="动量反转")
    assert result.refused is True


# ======================================================================
# A0 · 编排
# ======================================================================
def test_orchestrator_decomposes_task_graph():
    orch = Orchestrator()
    graph = orch.decompose(
        "root",
        [
            {"task_id": "n1", "agent_id": "agent:A1"},
            {"task_id": "n2", "agent_id": "agent:A2", "depends_on": ["n1"]},
        ],
    )
    assert len(graph.nodes) == 2
    assert graph.edges == [{"from": "n1", "to": "n2"}]


def test_orchestrator_action_request_has_no_credentials():
    orch = Orchestrator()
    req = orch.issue_action(
        tenant_id="t1", action_type="run_backtest", target="fac-1", requester="agent:A0",
    )
    assert req["contains_credentials"] is False
    assert req["requires_harness_approval"] is True


def test_orchestrator_allocates_budget():
    orch = Orchestrator(agent_budgets={"agent:A1": 0, "agent:A2": 0, "agent:A3": 0})
    alloc = orch.allocate_budget("R1:alice", "t1", 100)
    assert sum(alloc.allocations.values()) == 100


def test_orchestrator_conflict_keeps_both_evidence():
    orch = Orchestrator()
    conflict = orch.resolve_conflict(
        conflict_id="c1", tenant_id="t1",
        position_a={"claim": "动量有效"}, position_b={"claim": "动量失效"},
        evidence_a=["e1"], evidence_b=["e2"], resolution="驳回",
    )
    assert conflict.evidence_a == ["e1"]
    assert conflict.evidence_b == ["e2"]


def test_orchestrator_conflict_requires_evidence():
    orch = Orchestrator()
    with pytest.raises(ValueError):
        orch.resolve_conflict(
            conflict_id="c1", tenant_id="t1",
            position_a={}, position_b={},
            evidence_a=[], evidence_b=["e2"], resolution="x",
        )
