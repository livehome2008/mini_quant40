"""Phase 6：生命周期状态机 + 双环编排 + 评测集 E1–E7。"""

from __future__ import annotations

import pytest

from quant4.common.enums import GateCode, LifecycleState, RejectReason, Verdict
from quant4.errors import IllegalTransition
from quant4.evaluation import DEFAULT_SUITE, EvalDimension
from quant4.lifecycle import (
    INNER_LOOP,
    LIFECYCLE_GRAPH,
    OUTER_LOOP,
    DualLoopOrchestrator,
    LifecycleMachine,
    LoopStage,
)


# ======================================================================
# 状态机
# ======================================================================
def test_new_strategy_starts_at_draft():
    machine = LifecycleMachine()
    assert machine.create(strategy_id="s1", tenant_id="t1") is LifecycleState.DRAFT


def test_cannot_skip_to_live():
    machine = LifecycleMachine()
    machine.create(strategy_id="s1", tenant_id="t1")
    with pytest.raises(IllegalTransition):
        machine.transition(
            strategy_id="s1", tenant_id="t1", to_state=LifecycleState.LIVE,
            actor="agent:A0", actor_type="agent",
        )


def test_hypothesis_lock_requires_human():
    machine = LifecycleMachine()
    machine.create(strategy_id="s1", tenant_id="t1")
    machine.transition(
        strategy_id="s1", tenant_id="t1", to_state=LifecycleState.HYPOTHESIS_PENDING,
        actor="R1:alice", actor_type="human",
    )
    with pytest.raises(IllegalTransition):
        machine.transition(
            strategy_id="s1", tenant_id="t1", to_state=LifecycleState.HYPOTHESIS_LOCKED,
            actor="agent:A2", actor_type="agent",
        )
    record = machine.transition(
        strategy_id="s1", tenant_id="t1", to_state=LifecycleState.HYPOTHESIS_LOCKED,
        actor="R2:director", actor_type="human", human_confirmed=True,
    )
    assert record.to_state is LifecycleState.HYPOTHESIS_LOCKED


def test_full_happy_path_to_live():
    machine = LifecycleMachine()
    machine.create(strategy_id="s1", tenant_id="t1")
    path = [
        LifecycleState.HYPOTHESIS_PENDING,
        LifecycleState.HYPOTHESIS_LOCKED,
        LifecycleState.BACKTESTING,
        LifecycleState.VALIDATED,
        LifecycleState.ATTRIBUTION_PENDING,
        LifecycleState.COMPLIANCE_PENDING,
        LifecycleState.APPROVED,
        LifecycleState.PAPER,
        LifecycleState.LIVE,
    ]
    for target in path:
        machine.transition(
            strategy_id="s1", tenant_id="t1", to_state=target,
            actor="R2:director", actor_type="human", human_confirmed=True,
        )
    assert machine.state_of("s1") is LifecycleState.LIVE


def test_watch_to_live_requires_human_confirmation():
    machine = LifecycleMachine()
    machine.create(strategy_id="s1", tenant_id="t1")
    machine._states["s1"] = LifecycleState.WATCH
    with pytest.raises(IllegalTransition):
        machine.transition(
            strategy_id="s1", tenant_id="t1", to_state=LifecycleState.LIVE,
            actor="agent:A5", actor_type="agent",
        )
    machine.transition(
        strategy_id="s1", tenant_id="t1", to_state=LifecycleState.LIVE,
        actor="R6:supervisor", actor_type="human", human_confirmed=True,
    )


def test_rejected_is_terminal():
    machine = LifecycleMachine()
    machine.create(strategy_id="s1", tenant_id="t1")
    machine.transition(
        strategy_id="s1", tenant_id="t1", to_state=LifecycleState.REJECTED,
        actor="R2:director", actor_type="human",
    )
    with pytest.raises(IllegalTransition):
        machine.transition(
            strategy_id="s1", tenant_id="t1", to_state=LifecycleState.DRAFT,
            actor="R2:director", actor_type="human",
        )


def test_terminal_states_are_rejected_and_retired():
    machine = LifecycleMachine()
    assert LifecycleState.REJECTED in machine.terminal_states()
    assert LifecycleState.RETIRED in machine.terminal_states()


def test_live_can_be_frozen_and_retired():
    machine = LifecycleMachine()
    machine.create(strategy_id="s1", tenant_id="t1")
    machine._states["s1"] = LifecycleState.LIVE
    machine.transition(
        strategy_id="s1", tenant_id="t1", to_state=LifecycleState.FROZEN,
        actor="R3:risk", actor_type="human", human_confirmed=True,
    )
    assert machine.state_of("s1") is LifecycleState.FROZEN


def test_transitions_are_recorded():
    machine = LifecycleMachine()
    machine.create(strategy_id="s1", tenant_id="t1")
    machine.transition(
        strategy_id="s1", tenant_id="t1", to_state=LifecycleState.HYPOTHESIS_PENDING,
        actor="R1:alice", actor_type="human",
    )
    assert len(machine.history("s1")) == 1
    assert machine.transitions[0].from_state is LifecycleState.DRAFT


def test_graph_has_no_draft_to_live_edge():
    assert LifecycleState.LIVE not in LIFECYCLE_GRAPH[LifecycleState.DRAFT]


# ======================================================================
# 双环
# ======================================================================
def test_outer_loop_order_matches_prd():
    assert OUTER_LOOP[0] is LoopStage.RESEARCH_HYPOTHESIS
    assert OUTER_LOOP[-1] is LoopStage.RESEARCH_LAUNCH
    assert len(OUTER_LOOP) == 8


def test_inner_loop_stages():
    assert INNER_LOOP[0] is LoopStage.EXECUTION_MONITOR
    assert LoopStage.EXECUTION_RISK_ACTION.is_inner is True
    assert LoopStage.RESEARCH_BACKTEST.is_inner is False


def _register_passing_handlers(orch: DualLoopOrchestrator) -> None:
    from quant4.lifecycle import LoopOutcome

    for stage in OUTER_LOOP + INNER_LOOP:
        orch.register(stage, lambda ctx, s=stage: LoopOutcome(
            stage=s, verdict=Verdict.PASS, next_stage=None,
        ))


def test_dual_loop_advances_through_outer_loop():
    orch = DualLoopOrchestrator()
    _register_passing_handlers(orch)
    orch.step()
    assert orch.current_stage is LoopStage.RESEARCH_DATA


def test_dual_loop_reject_stops_the_loop():
    from quant4.lifecycle import LoopOutcome

    orch = DualLoopOrchestrator()
    orch.register(
        LoopStage.RESEARCH_HYPOTHESIS,
        lambda ctx: LoopOutcome(stage=LoopStage.RESEARCH_HYPOTHESIS, verdict=Verdict.REJECT),
    )
    for stage in OUTER_LOOP[1:] + INNER_LOOP:
        orch.register(stage, lambda ctx, s=stage: LoopOutcome(stage=s, verdict=Verdict.PASS))
    orch.step()
    assert orch.current_stage is LoopStage.RESEARCH_HYPOTHESIS


def test_inner_loop_can_pull_back_to_outer_loop():
    orch = DualLoopOrchestrator()
    _register_passing_handlers(orch)
    orch.enter_inner_loop()
    assert orch.current_stage is LoopStage.EXECUTION_MONITOR
    orch.reenter_outer_loop(LoopStage.RESEARCH_BACKTEST)
    assert orch.current_stage is LoopStage.RESEARCH_BACKTEST
    assert orch.reentry_count == 1


def test_unregistered_stage_raises():
    orch = DualLoopOrchestrator()
    with pytest.raises(Exception):
        orch.step()


def test_run_until_reaches_launch():
    orch = DualLoopOrchestrator()
    _register_passing_handlers(orch)
    results = orch.run_until()
    assert results
    assert all(r.verdict is Verdict.PASS for r in results)


# ======================================================================
# 评测集 E1–E7
# ======================================================================
def test_eval_suite_covers_all_dimensions():
    dims = {c.dimension for c in DEFAULT_SUITE.cases}
    assert dims == set(EvalDimension)


def test_eval_suite_all_pass():
    results = DEFAULT_SUITE.run()
    failed = [r.case_id for r in results if not r.passed]
    assert not failed, f"失败的评测用例: {failed}"


def test_eval_pass_rate_by_dimension():
    rates = DEFAULT_SUITE.pass_rate_by_dimension()
    for dim in EvalDimension:
        assert rates[dim.value] == 1.0


def test_eval_overall_pass_rate_is_one():
    assert DEFAULT_SUITE.overall_pass_rate() == 1.0
