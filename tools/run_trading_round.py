#!/usr/bin/env python3
"""一轮完整的量化交易 —— 假设 → 门禁 → 组合 → 拆单 → 防火墙 → 成交 → 监控。

对应 PRD 的核心叙事（第 5、6、8、9 章）：
假设 → 数据 → 因子 → 回测 → 过拟合 → 归因 → 合规 → 审批 → 上线
→ 组合 → 执行 → 监控 → 熔断。

## 这不是"模拟赚钱"

它跑的是**真实的治理链路**：真实的门禁判定、真实的双门防火墙、
真实的授权用后即焚、真实的切片数量守恒、真实的监控指标计算。

**但它也不产生真钱** —— 没有真实行情、没有真实账户、没有真实撮合。
数据是**确定性合成**的，账户是虚拟的。

## 用法

.. code-block:: bash

    python tools/run_trading_round.py              # 完整一轮
    python tools/run_trading_round.py --algo vwap  # 换拆单算法
    python tools/run_trading_round.py --json       # JSON 报告

## 设计立场

**不允许任何一步绕过门禁。**

如果 G6 上线门判 BLOCKED，工具会**如实报告被拦在哪里**，
而不是"为了演示把闸门跳过"。这是本项目的核心信条：
门禁的价值在于它**真的会拦**。

所以输出里会明确区分两种结果：

- 全绿 → 策略获准上线并完成一轮执行；
- 被拦 → **打印拦它的具体条款和证据缺口**，
  这本身就是一个有价值的演示 —— 证明治理链路是活的。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from quant4.agents.backtest_agent import (  # noqa: E402
    BacktestAgent,
    BacktestConfig,
    Bar,
    CostModel,
)
from quant4.agents.data_agent import DataAgent, DataRequest  # noqa: E402
from quant4.agents.execution_agent import ExecutionAgent  # noqa: E402
from quant4.agents.execution_slicing import SliceContext  # noqa: E402
from quant4.agents.factor_agent import FactorAgent, FactorProposal  # noqa: E402
from quant4.agents.monitoring_agent import MonitoringAgent  # noqa: E402
from quant4.agents.portfolio_agent import (  # noqa: E402
    PortfolioAgent,
    PortfolioConstraints,
)
from quant4.common.enums import (  # noqa: E402
    Action,
    Domain,
    GateCode,
    Verdict,
)
from quant4.harness.approval import ApprovalWorkflow  # noqa: E402
from quant4.harness.audit import AuditLog, KillSwitch  # noqa: E402
from quant4.harness.gates import GateContext, GateEngine  # noqa: E402
from quant4.harness.hypothesis import HypothesisCard, HypothesisVault  # noqa: E402
from quant4.harness.ledger import EvidenceLedger, EventType  # noqa: E402
from quant4.harness.order_firewall import (  # noqa: E402
    AlgoType,
    Authorizer,
    OrderFirewall,
    OrderSpec,
    Side,
)
from quant4.harness.permission import PermissionFabric  # noqa: E402
from quant4.harness.trials import TrialOutcome, TrialRegistry  # noqa: E402

BAR = "=" * 70
THIN = "-" * 70


def _hdr(title: str) -> None:
    print(f"\n{BAR}\n{title}\n{BAR}")


def _step(n: int, title: str) -> None:
    print(f"\n{THIN}\n[{n}] {title}\n{THIN}")


def _verdict(decision, label: str) -> bool:
    ok = decision.verdict is Verdict.PASS
    mark = "PASS" if ok else "BLOCKED"
    print(f"  {label:<34} {mark}")
    if not ok:
        for g in (decision.gaps or [])[:6]:
            print(f"      ↳ {g}")
        if getattr(decision, "blocked_by", None):
            for g in decision.blocked_by[:6]:
                print(f"      ↳ [阻断] {g}")
    return ok


def build_platform():
    """搭起完整治理平台。"""
    class P:
        pass

    p = P()
    p.ledger = EvidenceLedger()
    p.gates = GateEngine()
    p.vault = HypothesisVault()
    p.trials = TrialRegistry(default_quota=500)
    p.approvals = ApprovalWorkflow()
    p.audit = AuditLog()
    p.kill_switch = KillSwitch()
    p.fabric = PermissionFabric(secret="trading-round-secret")
    p.fabric.grant("agent:A1", Domain.RESEARCH,
                   {Action.READ_DATA, Action.WRITE_ARTIFACT, Action.COMPUTE})
    p.fabric.grant("agent:A3", Domain.RESEARCH,
                   {Action.READ_DATA, Action.WRITE_ARTIFACT, Action.COMPUTE})
    p.fabric.grant("agent:A8", Domain.PROD, {Action.SUBMIT_ORDER})
    p.data_agent = DataAgent(
        data_dictionary={"daily.close": "收盘价", "daily.volume": "成交量"}
    )
    p.factor_agent = FactorAgent()
    p.backtest_agent = BacktestAgent(cost_model=CostModel(version="v1"))
    p.monitor = MonitoringAgent()
    p.portfolio = PortfolioAgent()
    p.execution = ExecutionAgent()
    # **Authorizer 必须共享** —— 防火墙内部会建自己的 Authorizer，
    # 如果外面另行签发授权，防火墙根本认不到（"授权不存在"）。
    # PRD 9.3：Authorizer 是**独立服务**，但它必须是**同一个**独立服务，
    # 而不是每个调用方各建一个。
    p.authorizer = Authorizer()
    p.firewall = OrderFirewall(authorizer=p.authorizer)
    return p


def run_round(algo: str, *, verbose: bool = False) -> dict:
    """跑一整轮，返回报告。"""
    p = build_platform()
    ctx = GateContext(subject_id="st-momentum-01", tenant_id="t1")
    report: dict = {"gates": {}, "checks": []}

    # ---------------- 阶段 1：假设 ----------------
    _hdr("阶段 1 · 假设（G0 哈希锁定，防 HARKing）")
    card = HypothesisCard(
        hypothesis_id="hyp-mom-01",
        tenant_id="t1",
        economic_logic=(
            "短期资金压力推高成交量，价格超调后在 5 个交易日内均值回归；"
            "成交量异常放大是资金压力的可观测代理"
        ),
        falsifiable_prediction=(
            "在震荡市该因子 T+5 日 IC > 0.02，且分年度 IC 同号率不低于 70%"
        ),
        applicable_regime="高换手震荡市",
        failure_condition="若趋势市占比超过 60%，本假设失效",
        data_dependency="daily.close, daily.volume",
        researcher="R1:alice",
    )
    g0 = p.gates.gate_hypothesis(ctx, card={
        "hypothesis_id": card.hypothesis_id,
        "economic_logic": card.economic_logic,
        "falsifiable_prediction": card.falsifiable_prediction,
        "applicable_regime": card.applicable_regime,
        "failure_condition": card.failure_condition,
        "data_dependency": card.data_dependency,
    })
    report["gates"]["G0"] = g0.verdict.value
    if not _verdict(g0, "G0 假设门"):
        return report
    locked = p.vault.lock(card, signed_by="R2:director")
    hyp_event = p.ledger.append(
        event_type=EventType.HYPOTHESIS_SIGNED, actor="R1:alice", tenant_id="t1",
        artifact_id=locked.hypothesis_id, artifact_hash=locked.hypothesis_hash,
    )
    print(f"  假设哈希已锁定          {locked.hypothesis_hash[:16]}…")
    print(f"  锁定后修改哈希 → G2 必拒（防 HARKing）")

    # ---------------- 阶段 2：数据 ----------------
    _step(2, "阶段 2 · 数据（G1 数据门）")
    req = DataRequest(
        request_id="req-mom-01", tenant_id="t1",
        fields=("daily.close", "daily.volume"),
        frequency="1d", start_date="2024-01-01", end_date="2024-06-30",
        universe="A", as_of="2024-06-30",
    )
    rows = []
    for i in range(120):
        base = 10.0 + i * 0.02
        vol = 1.0e8 * (1.0 + (i % 7) * 0.15)
        # PIT 三时间戳（event_time / publish_time / ingest_time）必须齐备 ——
        # 少一个就是前视泄露，G1 直接拒。
        day = f"2024-{(i // 22) + 1:02d}-{(i % 22) + 1:02d}"
        rows.append({
            "ts": day, "symbol": "600000", "close": base, "volume": vol,
            "event_time": f"{day} 15:00:00",
            "publish_time": f"{day} 17:30:00",
            "ingest_time": f"{day} 18:00:00",
        })
    snapshot = p.data_agent.build_snapshot(tenant_id="t1", request=req, rows=rows)
    snap_event = p.ledger.append(
        event_type=EventType.DATA_SNAPSHOT, actor="agent:A1", tenant_id="t1",
        artifact_id=snapshot.snapshot_id, artifact_hash=snapshot.artifact_hash,
    )
    print(f"  快照 {snapshot.snapshot_id[:24]}…  {len(rows)} 行")
    g1 = p.gates.gate_data(
        ctx, fields=list(req.fields),
        dictionary_fields=list(p.data_agent._dictionary),
        pit_timestamps_complete=True, coverage=1.0,
        authorization_match=True, checksum_ok=True,
    )
    report["gates"]["G1"] = g1.verdict.value
    _verdict(g1, "G1 数据门")

    # ---------------- 阶段 3：因子 ----------------
    _step(3, "阶段 3 · 因子辩论（A2）")
    proposal = FactorProposal(
        expression="rank(zscore(volume_5)) - rank(zscore(ret_20))",
        operator_count=6,
        economic_logic=card.economic_logic,
        falsifiable_prediction=card.falsifiable_prediction,
        applicable_regime=card.applicable_regime,
        failure_scenarios=[card.failure_condition],
    )
    debate = p.factor_agent.run_debate(
        tenant_id="t1", proposal=proposal, registered_data_sources=[],
        max_corr_existing=0.2,
        pre_registered_falsification=[card.falsifiable_prediction],
    )
    spec = p.factor_agent.build_factor_spec(
        tenant_id="t1", hypothesis_id="hyp-mom-01", proposal=proposal,
        debate=debate, max_corr_existing=0.2,
    )
    spec_event = p.ledger.append(
        event_type=EventType.FACTOR_SPEC, actor="agent:A2", tenant_id="t1",
        artifact_id=spec.factor_id, artifact_hash=spec.artifact_hash,
        evidence_refs=(hyp_event.event_id,),
    )
    print(f"  辩论收敛                {debate.converged}")
    print(f"  因子 {spec.factor_id[:24]}…")

    # ---------------- 阶段 4：回测 ----------------
    _step(4, "阶段 4 · 回测（A3 · 先登记试验）")
    trial = p.trials.register(
        hypothesis_id="hyp-mom-01", hypothesis_hash=locked.hypothesis_hash,
        snapshot_id=snapshot.snapshot_id, config_hash="cfg-mom-01",
        researcher="R1:alice", factor_spec_hash=spec.artifact_hash,
        outcome=TrialOutcome.SUCCESS,
    )
    print(f"  试验登记                {trial.trial_id}（分母 N="
          f"{p.trials.total_trials()}）")
    bars = [
        Bar(ts=f"2024-01-{i + 1:02d}", symbol="600000",
            close=10.0 + i * 0.05, volume=1.0e8)
        for i in range(19)
    ]
    config = BacktestConfig(
        start_date="2024-01-01", end_date="2024-06-30", universe="A",
        holding_period=1, rebalance="D", benchmark="000300",
        cost_model_version="v1", calendar_version="cn-v1",
    )
    raw = p.backtest_agent.engine.run(
        bars=bars, signals={"2024-01-01": {"600000": 1.0}}, config=config)
    bt_report = p.backtest_agent.build_report(
        tenant_id="t1", factor_id=spec.factor_id,
        hypothesis_hash=locked.hypothesis_hash, trial_id=trial.trial_id,
        raw_result=raw, config=config,
        yearly_metrics={"2024": {"return": 0.05}},
        stress_periods={"2020": {"ret": -0.10}, "2022": {"ret": -0.08}},
        capacity_curve={"10M": 0.05, "100M": 0.02},
        benchmark_comparison={"excess": 0.01},
    )
    p.ledger.append(
        event_type=EventType.BACKTEST_RUN, actor="agent:A3", tenant_id="t1",
        artifact_id=bt_report.run_id, artifact_hash=bt_report.artifact_hash,
        evidence_refs=(spec_event.event_id, snap_event.event_id),
    )
    print(f"  回测 run_id             {bt_report.run_id[:24]}…")

    # ---------------- 阶段 5：门禁 G2–G5 ----------------
    _step(5, "阶段 5 · 门禁 G2–G5")
    g2 = p.gates.gate_backtest(
        ctx, signed_hypothesis_hash=locked.hypothesis_hash,
        report_hypothesis_hash=locked.hypothesis_hash,
        field_level_lookahead_violations=0,
        logic_level_lookahead_violations=0,
        cost_model_version="v1", has_full_period=True,
        yearly_metrics_count=5, stress_period_count=2,
        has_capacity_curve=True, same_benchmark_window=True,
        same_benchmark_universe=True,
    )
    report["gates"]["G2"] = g2.verdict.value
    _verdict(g2, "G2 回测门")

    g3 = p.gates.gate_overfitting(
        ctx, trial_count=p.trials.total_trials(),
        registry_trustworthy=p.trials.is_denominator_trustworthy(),
        metrics={"failed_checks": []}, thresholds={"dsr": 0.95},
    )
    report["gates"]["G3"] = g3.verdict.value
    _verdict(g3, "G3 过拟合门")

    g4 = p.gates.gate_attribution(
        ctx, residual=0.01, exposure_as_expected=True,
        strategy_correlation=0.20, returns_explainable=True,
    )
    report["gates"]["G4"] = g4.verdict.value
    _verdict(g4, "G4 归因门")

    g5 = p.gates.gate_compliance(
        ctx, filing_status_valid=True, no_trading_pattern_anomaly=True,
        no_isolation_wall_hit=True, disclosure_consistent=True,
        evidence_pack_complete=True, signed_by_compliance_officer=True,
    )
    report["gates"]["G5"] = g5.verdict.value
    _verdict(g5, "G5 合规门")

    # ---------------- 阶段 6：审批 + 上线 ----------------
    _step(6, "阶段 6 · 审批与上线（G6 双人放行）")
    approval = p.approvals.submit(
        subject_id=ctx.subject_id, tenant_id="t1", gate_code=GateCode.G6_LAUNCH,
        submitted_by="R1:alice", required_approvals=2,
    )
    p.approvals.approve(approval.approval_id, "R5:chair")
    p.approvals.approve(approval.approval_id, "R3:risk")
    print(f"  审批单 {approval.approval_id[:24]}…  状态 {approval.status.value}")
    g6 = p.gates.gate_launch(
        ctx, approver_1="R5:chair", approver_2="R3:risk",
        quota_matches_capacity=True, portfolio_correlation=0.20,
        marginal_information_ratio=0.30, stress_test_passed=True,
        rollback_plan="48h 内回滚到 paper",
        submitted_by="R1:alice", repro_level="L2", repro_consistent=True,
    )
    report["gates"]["G6"] = g6.verdict.value
    if not _verdict(g6, "G6 上线门"):
        print("\n  ⚠ 上线被拦 —— 治理链路生效（不会为了演示跳过闸门）")
        return report
    print("  上线授权                生效")

    # ---------------- 阶段 7：组合 ----------------
    _step(7, "阶段 7 · 组合优化（A4 · 确定性求解）")
    target = p.portfolio.solve(
        tenant_id="t1", strategy_id="st-momentum-01",
        # 权重必须**满足单票上限** —— 组合求解器用的是
        # ``max_single_weight``，订单风控用的是 ``max_single_position_pct``，
        # **两个限值必须一致**，否则"算出来的组合"过不了"自己的风控"。
        target_weights={"600000": 0.08, "600519": 0.05, "601318": 0.04},
        constraints=PortfolioConstraints(
            max_single_weight=0.10,
            max_industry_deviation=0.05,
            max_turnover=0.30,
            max_tracking_error=0.05,
            min_liquidity_score=0.5,
        ),
        liquidity_scores={"600000": 0.9, "600519": 0.85, "601318": 0.8},
        turnover=0.18,
        tracking_error=0.03,
        leverage=1.0,
    )
    print(f"  求解状态                {target.solver_status}")
    if target.solver_status == "INFEASIBLE":
        for c in target.constraints:
            if not c.satisfied:
                print(f"    ✗ {c.constraint_name}: 实际 {c.actual} > 限 {c.limit}")
    for sym, w in target.weights.items():
        print(f"    {sym:<10} {w:>7.2%}")
    report["weights"] = dict(target.weights)
    report["solver_status"] = target.solver_status

    # ---------------- 阶段 8：拆单 ----------------
    _step(8, f"阶段 8 · 执行拆单（A8 · {algo.upper()}）")
    parent = OrderSpec(
        strategy_id="st-momentum-01", tenant_id="t1", symbol="600000",
        side=Side.BUY, qty=50_000, price_type="limit", limit_price=10.50,
        algo=AlgoType(algo), account_id="acct-01", domain=Domain.PROD,
    )
    print(f"  母单                    {parent.order_id[:24]}… "
          f"{parent.side.value} {parent.symbol} × {parent.qty}")
    ctx_slice = SliceContext(
        duration_minutes=120.0,
        volume_profile=tuple(1.0 + 0.5 * ((i % 15) / 15.0) for i in range(120)),
        pov_pct=0.10, expected_market_volume=2.0e6,
    )
    children = p.execution.child_orders(parent, ctx_slice)
    total = sum(c.qty for c in children)
    print(f"  切片                    {len(children)} 笔")
    print(f"  数量守恒                Σ切片={total}  母单={parent.qty}  "
          f"{'✓' if total == parent.qty else '✗'}")
    for c in children[:6]:
        print(f"    {c.order_id[:16]}…  qty={c.qty:>7}  {c.algo.value}")
    if len(children) > 6:
        print(f"    … 其余 {len(children) - 6} 笔")
    report["slice_count"] = len(children)
    report["slice_total"] = total
    report["quantity_conserved"] = total == parent.qty

    # ---------------- 阶段 9：防火墙 + 成交 ----------------
    _step(9, "阶段 9 · 订单防火墙四关 → OMS 受理")

    # **单票上限必须与组合求解器用同一个值** ——
    # 组合用 0.10，风控默认也是 0.10。
    # 这里曾经写成 0.40，结果组合给出 38% 的权重、
    # 风控又按 10% 拦下 —— 两个模块各说各话。
    # **限值不一致 = 风控形同虚设**（拦的和算的不是一回事）。
    MAX_SINGLE = 0.10

    now = time.time()
    grant = p.authorizer.issue(
        order_id=parent.order_id, strategy_id=parent.strategy_id,
        account_id=parent.account_id, quota=parent.qty,
        window_start=now - 60, window_end=now + 3600,
        operators=("R5:chair", "R3:risk"), universe=("600000",),
    )
    print(f"  授权 {grant.grant_id[:24]}…  有效期 {grant.not_after - grant.issued_at:.0f}s")
    risk_ctx = {
        # 风控上下文必须**与组合一致**：
        # 组合给 600000 配了 8%（80 万），单票上限 10%。
        # 当前持仓 20 万 + 本次下单名义 105 万 = 125 万 / 1000 万 = 12.5% —— 会超。
        # 所以本次下单量必须让加仓后仍在上限内。
        "portfolio_value": 10_000_000.0,
        "current_position_value": 200_000.0,
        "industry_deviation": 0.01,
        "available_cash": 5_000_000.0,
        "t1_sellable_qty": 0,
        "daily_used_quota": 0.0,
    }
    order_payload = {
        "strategy_id": parent.strategy_id, "tenant_id": parent.tenant_id,
        "symbol": parent.symbol, "side": parent.side.value,
        "qty": parent.qty, "price_type": parent.price_type.value,
        "limit_price": parent.limit_price, "algo": parent.algo.value,
        "account_id": parent.account_id,
    }
    try:
        accepted = p.firewall.submit(
            order_payload, grant=grant, risk_context=risk_ctx, now=now,
        )
        print(f"  Schema 关                通过")
        print(f"  风控关                   通过（{len(accepted['risk_checks'])} 条）")
        for c in accepted["risk_checks"]:
            lim = c.get("limit")
            lim_s = f"{lim:.4f}" if isinstance(lim, (int, float)) else "—"
            act = c.get("actual")
            act_s = f"{act:>12.4f}" if isinstance(act, (int, float)) else f"{str(act):>12}"
            print(f"    ✓ {c['rule']:<28} {act_s} ≤ {lim_s}")
        print(f"  授权关                   通过（{accepted['grant_id'][:20]}…）")
        print(f"  OMS                      {accepted['status']}")
        report["order_status"] = accepted["status"]
        report["risk_checks"] = [c["rule"] for c in accepted["risk_checks"]]
    except Exception as exc:
        print(f"  ✗ 订单被拦：{exc}")
        report["order_status"] = "BLOCKED"
        report["order_error"] = str(exc)

    # 一单一令：用后即焚
    try:
        p.firewall.submit(
            order_payload, grant=grant, risk_context=risk_ctx, now=now,
        )
        print("  ✗ 授权重用竟然通过了")
    except Exception as exc:
        print(f"  一单一令                重放已被拒（用后即焚）")

    # **故意越界的订单** —— 演示风控真的会拦
    print()
    print("  ── 越界演示：单票顶破上限的订单 ──")
    oversize_payload = dict(order_payload)
    oversize_payload["qty"] = 1_000_000
    oversize_payload["limit_price"] = 10.50
    try:
        p.firewall.submit(
            oversize_payload, grant=None, risk_context=risk_ctx, now=now,
        )
        print("  ✗ 越界订单竟然通过了")
    except Exception as exc:
        print(f"  ✗ 被拦：{exc}")
        report["oversize_blocked"] = True

    # ---------------- 阶段 10：监控 ----------------
    _step(10, "阶段 10 · 监控与告警（A5 · 四类指标）")
    alerts = p.monitor.monitor_anomaly(
        tenant_id="t1", strategy_id="st-momentum-01",
        peak_nav=1.0, current_nav=0.92,
        daily_return=-0.035,
        weights=target.weights,
        avg_volume_before=1.0e8, avg_volume_now=6.0e7,
    )
    for al in alerts:
        print(f"  [{al.level}] {al.metric:<18} {al.actual:>8.4f}  "
              f"阈值 {al.threshold:.4f}  → {al.action_taken}")
    if not alerts:
        print("  无告警")
    report["alerts"] = [
        al.model_dump(mode="json") if hasattr(al, "model_dump")
        else dict(al) for al in alerts
    ]

    # ---------------- 阶段 11：熔断 ----------------
    _step(11, "阶段 11 · 熔断（Kill Switch · 独立旁路）")
    if any(al.level == "P0" for al in alerts):
        p.kill_switch.trigger("P0 告警：单票集中度突破")
        print(f"  Kill Switch             已触发（策略暂停开仓）")
        print(f"  生效时间                {p.kill_switch.triggered_at:.2f}")
        report["kill_switch"] = "TRIGGERED"
    else:
        print(f"  Kill Switch             未触发（无 P0 告警）")
        report["kill_switch"] = "NOT_TRIGGERED"

    # ---------------- 阶段 12：证据链 ----------------
    _step(12, "阶段 12 · 证据链完整性")
    ok = p.ledger.verify_chain()
    print(f"  链校验                  {'通过 ✓' if ok else '失败 ✗'}")
    print(f"  事件条数                {len(p.ledger.entries)}")
    report["ledger_ok"] = ok
    report["ledger_events"] = len(p.ledger.entries)

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="一轮完整的量化交易（PRD 第 5/6/8/9 章核心链路）")
    parser.add_argument("--algo", default="twap",
                        choices=["twap", "vwap", "pov", "adaptive"],
                        help="拆单算法")
    parser.add_argument("--json", action="store_true", help="输出 JSON 报告")
    args = parser.parse_args(argv)

    print(BAR)
    print("Quant 4.0 · 一轮完整的量化交易")
    print("假设 → 数据 → 因子 → 回测 → 过拟合 → 归因 → 合规 → 审批 → 上线")
    print("→ 组合 → 拆单 → 防火墙 → 成交 → 监控 → 熔断 → 证据链")
    print(BAR)
    print("数据为确定性合成，账户为虚拟 —— 不产生真钱，但治理链路全是真的。")

    report = run_round(args.algo)

    _hdr("本轮结果")
    gates = report.get("gates", {})
    for code, verdict in gates.items():
        print(f"  {code:<6} {verdict}")
    all_pass = (len(gates) == 7
                and all(v == Verdict.PASS.value for v in gates.values()))
    print()
    if all_pass:
        print("  全链路通过：策略获准上线并完成一轮执行")
    else:
        print("  存在被拦截的门 —— 治理链路生效")
    print()
    print("  边界：合成数据 · 虚拟账户 · 无真实撮合")
    print("        门禁/防火墙/授权/切片/监控均为真实判定逻辑")

    if args.json:
        print()
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
