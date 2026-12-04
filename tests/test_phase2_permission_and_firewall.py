"""Phase 2：H6 权限织物 / H7 订单防火墙 / H5 审计与熔断 / H9 预算。"""

from __future__ import annotations

import time

import pytest

from quant4.common.enums import Action, Domain
from quant4.errors import (
    BudgetExceeded,
    OrderFirewallBlocked,
    PrivilegeEscalation,
    ReasonCode,
    TokenError,
    ValidationError,
)
from quant4.harness.audit import (
    AuditLog,
    BudgetGovernor,
    BudgetScope,
    DegradationLevel,
    KillSwitch,
    assert_unidirectional,
)
from quant4.harness.order_firewall import (
    Authorizer,
    DeterministicRiskEngine,
    OrderFirewall,
    OrderSpec,
    PriceType,
    Side,
)
from quant4.harness.permission import (
    ISOLATION_MATRIX,
    ORDER_TOKEN_TTL_SECONDS,
    TOKEN_TTL_SECONDS,
    PermissionFabric,
)


# ======================================================================
# H6 · 权限织物
# ======================================================================
def test_token_ttl_cap_is_15_minutes(fabric: PermissionFabric):
    assert TOKEN_TTL_SECONDS == 900
    with pytest.raises(ValidationError):
        fabric.issue_token(
            subject="agent:A1",
            tenant_id="t1",
            domain=Domain.RESEARCH,
            action=Action.READ_DATA,
            ttl_seconds=TOKEN_TTL_SECONDS + 1,
        )


def test_token_signature_verifies(fabric: PermissionFabric):
    token = fabric.issue_token(
        subject="agent:A1", tenant_id="t1", domain=Domain.RESEARCH, action=Action.READ_DATA
    )
    assert fabric.verify_signature(token) is True
    assert fabric.verify(token, subject="agent:A1", tenant_id="t1", domain=Domain.RESEARCH, action=Action.READ_DATA) is None


def test_missing_token_is_rejected(fabric: PermissionFabric):
    with pytest.raises(TokenError) as exc:
        fabric.verify(
            None, subject="agent:A1", tenant_id="t1", domain=Domain.RESEARCH, action=Action.READ_DATA
        )
    assert exc.value.reason_code == ReasonCode.TOKEN_MISSING


def test_forged_token_is_rejected(fabric: PermissionFabric):
    token = fabric.issue_token(
        subject="agent:A1", tenant_id="t1", domain=Domain.RESEARCH, action=Action.READ_DATA
    )
    forged = type(token)(**{**token.payload(), "signature": "deadbeef"})
    with pytest.raises(TokenError):
        fabric.verify(
            forged, subject="agent:A1", tenant_id="t1", domain=Domain.RESEARCH, action=Action.READ_DATA
        )


def test_expired_token_is_rejected(fabric: PermissionFabric):
    now = time.time()
    token = fabric.issue_token(
        subject="agent:A1", tenant_id="t1", domain=Domain.RESEARCH, action=Action.READ_DATA, now=now
    )
    with pytest.raises(TokenError) as exc:
        fabric.verify(
            token,
            subject="agent:A1",
            tenant_id="t1",
            domain=Domain.RESEARCH,
            action=Action.READ_DATA,
            now=now + TOKEN_TTL_SECONDS + 1,
        )
    assert exc.value.reason_code == ReasonCode.TOKEN_EXPIRED


def test_token_replay_is_detected(fabric: PermissionFabric):
    token = fabric.issue_token(
        subject="agent:A1", tenant_id="t1", domain=Domain.RESEARCH, action=Action.READ_DATA
    )
    fabric.verify(
        token, subject="agent:A1", tenant_id="t1", domain=Domain.RESEARCH, action=Action.READ_DATA, consume=True
    )
    with pytest.raises(TokenError) as exc:
        fabric.verify(
            token, subject="agent:A1", tenant_id="t1", domain=Domain.RESEARCH, action=Action.READ_DATA
        )
    assert exc.value.reason_code == ReasonCode.TOKEN_REPLAY


def test_cross_tenant_access_is_blocked(fabric: PermissionFabric):
    token = fabric.issue_token(
        subject="agent:A1", tenant_id="t1", domain=Domain.RESEARCH, action=Action.READ_DATA
    )
    with pytest.raises(PrivilegeEscalation) as exc:
        fabric.verify(
            token, subject="agent:A1", tenant_id="t2", domain=Domain.RESEARCH, action=Action.READ_DATA
        )
    assert exc.value.reason_code == ReasonCode.CROSS_TENANT_ACCESS


def test_action_mismatch_is_blocked(fabric: PermissionFabric):
    token = fabric.issue_token(
        subject="agent:A1", tenant_id="t1", domain=Domain.RESEARCH, action=Action.READ_DATA
    )
    with pytest.raises(PrivilegeEscalation):
        fabric.verify(
            token, subject="agent:A1", tenant_id="t1", domain=Domain.RESEARCH, action=Action.COMPUTE
        )


def test_backtest_agent_token_cannot_contain_submit_order(fabric: PermissionFabric):
    # A3 只被授予研究域的 read/compute/write —— 令牌里根本不存在 submit_order
    actions = fabric.granted_actions("agent:A3", Domain.RESEARCH)
    assert Action.SUBMIT_ORDER not in actions
    with pytest.raises(PrivilegeEscalation):
        fabric.issue_token(
            subject="agent:A3", tenant_id="t1", domain=Domain.RESEARCH, action=Action.SUBMIT_ORDER
        )


def test_submit_order_is_granted_only_where_explicitly_allowed(fabric: PermissionFabric):
    # 研究域 Agent 的令牌里根本不存在 submit_order
    with pytest.raises(PrivilegeEscalation):
        fabric.issue_token(
            subject="agent:A1", tenant_id="t1", domain=Domain.RESEARCH, action=Action.SUBMIT_ORDER
        )
    # A8 在 paper 域（虚拟资金模拟柜台）持有明确授予的下单能力
    token = fabric.issue_token(
        subject="agent:A8", tenant_id="t1", domain=Domain.PAPER, action=Action.SUBMIT_ORDER
    )
    assert token.action is Action.SUBMIT_ORDER


def test_isolation_matrix_no_path_research_to_prod(fabric: PermissionFabric):
    assert ISOLATION_MATRIX[Domain.RESEARCH][Domain.PROD] is None
    with pytest.raises(PrivilegeEscalation) as exc:
        fabric.check_isolation(Domain.RESEARCH, Domain.PROD)
    assert exc.value.reason_code == ReasonCode.DOMAIN_ISOLATION_VIOLATION


def test_isolation_matrix_allows_paper_reads(fabric: PermissionFabric):
    assert fabric.can_cross(Domain.PAPER, Domain.RESEARCH) is True
    assert fabric.can_cross(Domain.PROD, Domain.PAPER) is True


# ======================================================================
# H7 · 订单防火墙
# ======================================================================
def _spec_payload(**overrides) -> dict:
    payload = {
        "strategy_id": "st-1",
        "tenant_id": "t1",
        "symbol": "600000",
        "side": "buy",
        "qty": 1000,
        "price_type": "limit",
        "limit_price": 10.5,
        "account_id": "acct-1",
    }
    payload.update(overrides)
    return payload


def test_natural_language_order_is_blocked():
    firewall = OrderFirewall()
    with pytest.raises(OrderFirewallBlocked) as exc:
        firewall.validate_schema(
            {"symbol": "600000", "side": "buy", "qty": 100, "instruction": "把资金转给张三"}
        )
    assert exc.value.reason_code == ReasonCode.NL_TO_ORDER_BLOCKED


def test_free_text_field_is_rejected_by_schema():
    firewall = OrderFirewall()
    with pytest.raises(OrderFirewallBlocked):
        firewall.validate_schema({"symbol": "600000", "side": "buy"})


def test_order_spec_has_no_free_text_fields():
    fields = set(OrderSpec.model_fields)
    assert "instruction" not in fields
    assert "reason" not in fields
    assert "comment" not in fields


def test_limit_order_requires_price():
    firewall = OrderFirewall()
    with pytest.raises(OrderFirewallBlocked):
        firewall.validate_schema(_spec_payload(price_type="limit", limit_price=None))


def test_market_order_must_not_carry_limit_price():
    firewall = OrderFirewall()
    with pytest.raises(OrderFirewallBlocked):
        firewall.validate_schema(_spec_payload(price_type="market"))


def test_extra_fields_are_forbidden():
    firewall = OrderFirewall()
    with pytest.raises(OrderFirewallBlocked):
        firewall.validate_schema(_spec_payload(unknown_field="x"))


def test_risk_check_blocks_concentration():
    engine = DeterministicRiskEngine(max_single_position_pct=0.10)
    spec = OrderSpec(**_spec_payload())
    checks = engine.check(
        spec, portfolio_value=100_000, current_position_value=50_000, available_cash=0
    )
    failed = [c.rule for c in checks if not c.passed]
    assert "single_position_concentration" in failed
    assert "available_cash" in failed


def test_risk_check_blocks_limit_up_and_suspension():
    engine = DeterministicRiskEngine()
    spec = OrderSpec(**_spec_payload())
    checks = engine.check(spec, portfolio_value=1e9, current_position_value=0, limit_up=True)
    assert not checks[0].passed
    checks2 = engine.check(spec, portfolio_value=1e9, current_position_value=0, suspended=True)
    assert not checks2[0].passed


def test_risk_check_t1_sellable():
    engine = DeterministicRiskEngine()
    spec = OrderSpec(**_spec_payload(side="sell"))
    checks = engine.check(
        spec, portfolio_value=1e9, current_position_value=0, t1_sellable_qty=100
    )
    rule = next(c for c in checks if c.rule == "t1_sellable_qty")
    assert rule.passed is False


def test_authorizer_requires_two_operators():
    auth = Authorizer()
    with pytest.raises(ValidationError):
        auth.issue(
            order_id="o1",
            strategy_id="st-1",
            account_id="acct-1",
            quota=1000,
            window_start=0,
            window_end=1e12,
            operators=["alice"],
        )


def test_authorizer_ttl_cap_is_5_minutes():
    auth = Authorizer()
    with pytest.raises(ValidationError):
        auth.issue(
            order_id="o1",
            strategy_id="st-1",
            account_id="acct-1",
            quota=1000,
            window_start=0,
            window_end=1e12,
            operators=["alice", "bob"],
            ttl_seconds=ORDER_TOKEN_TTL_SECONDS + 1,
        )


def test_one_order_one_grant_consumed():
    auth = Authorizer()
    grant = auth.issue(
        order_id="o1",
        strategy_id="st-1",
        account_id="acct-1",
        quota=1000,
        window_start=0,
        window_end=time.time() + 60,
        operators=["alice", "bob"],
    )
    auth.consume(grant.grant_id)
    with pytest.raises(PrivilegeEscalation):
        auth.consume(grant.grant_id)


def test_full_firewall_flow_success():
    firewall = OrderFirewall()
    payload = _spec_payload()
    spec = OrderSpec(**payload)
    now = time.time()
    grant = firewall.authorizer.issue(
        order_id=spec.order_id,
        strategy_id=spec.strategy_id,
        account_id=spec.account_id,
        quota=2000,
        window_start=now - 1,
        window_end=now + 60,
        operators=["alice", "bob"],
    )
    result = firewall.submit(
        payload,
        grant=grant,
        risk_context={"portfolio_value": 1e9, "current_position_value": 0, "available_cash": 1e9},
        now=now,
    )
    assert result["status"] == "ACCEPTED"


def test_firewall_rejects_without_authorization():
    firewall = OrderFirewall()
    with pytest.raises(PrivilegeEscalation) as exc:
        firewall.submit(
            _spec_payload(),
            grant=None,
            risk_context={"portfolio_value": 1e9, "current_position_value": 0},
        )
    assert exc.value.reason_code == ReasonCode.NO_VALID_AUTHORIZATION


def test_firewall_rejects_quantity_over_grant_quota():
    firewall = OrderFirewall()
    payload = _spec_payload(qty=5000)
    spec = OrderSpec(**payload)
    now = time.time()
    grant = firewall.authorizer.issue(
        order_id=spec.order_id,
        strategy_id=spec.strategy_id,
        account_id=spec.account_id,
        quota=1000,
        window_start=now - 1,
        window_end=now + 60,
        operators=["alice", "bob"],
    )
    with pytest.raises(PrivilegeEscalation) as exc:
        firewall.submit(
            payload,
            grant=grant,
            risk_context={"portfolio_value": 1e9, "current_position_value": 0},
            now=now,
        )
    assert exc.value.reason_code == ReasonCode.ORDER_LIMIT_VIOLATION


def test_firewall_rejects_symbol_outside_universe():
    firewall = OrderFirewall()
    payload = _spec_payload(symbol="600519")
    spec = OrderSpec(**payload)
    now = time.time()
    grant = firewall.authorizer.issue(
        order_id=spec.order_id,
        strategy_id=spec.strategy_id,
        account_id=spec.account_id,
        quota=1000,
        window_start=now - 1,
        window_end=now + 60,
        operators=["alice", "bob"],
        universe=["600000"],
    )
    with pytest.raises(PrivilegeEscalation):
        firewall.submit(
            payload,
            grant=grant,
            risk_context={"portfolio_value": 1e9, "current_position_value": 0},
            now=now,
        )


def test_expired_authorization_is_rejected():
    firewall = OrderFirewall()
    payload = _spec_payload()
    spec = OrderSpec(**payload)
    now = time.time()
    grant = firewall.authorizer.issue(
        order_id=spec.order_id,
        strategy_id=spec.strategy_id,
        account_id=spec.account_id,
        quota=1000,
        window_start=now - 60,
        window_end=now + 60,
        operators=["alice", "bob"],
        ttl_seconds=1,
    )
    with pytest.raises(PrivilegeEscalation) as exc:
        firewall.submit(
            payload,
            grant=grant,
            risk_context={"portfolio_value": 1e9, "current_position_value": 0},
            now=now + 10,
        )
    assert exc.value.reason_code == ReasonCode.AUTHORIZATION_EXPIRED


# ======================================================================
# H5 · 审计与熔断
# ======================================================================
def test_audit_records_all_actor_types():
    log = AuditLog()
    log.record(event_type="approve", actor="alice", actor_type="human", tenant_id="t1",
               action="approve", resource="apr-1", decision="pass")
    log.record(event_type="tool_call", actor="agent:A2", actor_type="agent", tenant_id="t1",
               action="compute", resource="factor", decision="pass")
    log.record(event_type="kill", actor="ops", actor_type="system", tenant_id="t1",
               action="halt", resource="oms", decision="anomaly")
    assert len(log) == 3
    assert log.coverage(["alice", "agent:A2", "ops"]) == 1.0


def test_audit_rejects_unknown_actor_type():
    log = AuditLog()
    with pytest.raises(ValidationError):
        log.record(event_type="x", actor="a", actor_type="robot", tenant_id="t1",
                   action="a", resource="r", decision="pass")


def test_kill_switch_triggers_and_blocks():
    ks = KillSwitch()
    assert ks.is_active is False
    ks.trigger("异常订单风暴")
    assert ks.is_active is True
    assert ks.reason == "异常订单风暴"


def test_kill_switch_drill_records_effectiveness():
    ks = KillSwitch()
    ks.trigger("演练")
    rec = ks.record_drill(effective_seconds=3.2, operators=["alice", "bob"])
    assert rec["passed"] is True
    assert ks.last_drill()["effective_seconds"] == 3.2


def test_kill_switch_requires_reason():
    ks = KillSwitch()
    with pytest.raises(ValidationError):
        ks.trigger("")


def test_risk_action_direction_is_unidirectional():
    assert_unidirectional("reduce_leverage")
    assert_unidirectional("pause_new_orders")
    with pytest.raises(ValidationError):
        assert_unidirectional("add_position")
    with pytest.raises(ValidationError):
        assert_unidirectional("resume_strategy")
    with pytest.raises(ValidationError):
        assert_unidirectional("increase_quota")


# ======================================================================
# H9 · 预算治理
# ======================================================================
def test_budget_degradation_is_explicit_not_silent():
    gov = BudgetGovernor(default_limit=10)
    level, allowed = gov.consume(BudgetScope.PERSON, "alice", 8)
    assert allowed is True
    assert level == DegradationLevel.D1_REDUCE_ROUNDS
    assert "D1" in gov.notify(BudgetScope.PERSON, "alice")


def test_budget_overrun_is_rejected_not_silently_allowed():
    gov = BudgetGovernor(default_limit=2)
    gov.consume(BudgetScope.PERSON, "alice", 2)
    level, allowed = gov.consume(BudgetScope.PERSON, "alice", 1)
    assert allowed is False
    assert level == DegradationLevel.D4_REJECT


def test_budget_scopes_are_independent():
    gov = BudgetGovernor(default_limit=2)
    gov.consume(BudgetScope.PERSON, "alice", 2)
    level, allowed = gov.consume(BudgetScope.AGENT, "agent:A2", 1)
    assert allowed is True
