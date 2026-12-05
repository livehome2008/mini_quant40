"""身份派生回归测试（Identity Derivation Regression）。

这组测试锁定 5 个真实设计错误 —— 它们都属于同一类问题：
**内容派生的 ID 漏掉了某些字段，导致实质不同的对象共用同一个 ID。**

后果不是"哈希冲突"，而是更严重的语义错误：

- ``run_id`` 漏 ``hypothesis_hash`` → 两套不同假设的回测不可区分（HARKing 检测失效）
- ``snapshot_id`` 漏内容 → 快照"不可变"成为空话，后来者覆盖前者的 ID
- ``order_id`` 漏 ``urgency`` → 授权绑定与用后即焚作用于错误的订单
- ``action_id`` 漏理由 → 审计链上分不清"哪一次提案被批准了"
- ``trial_index`` 被补录挤占 → "第 N 次试验"与 DSR 分母口径不一致

每个测试都成对断言：**内容变 → ID 变**、**内容不变 → ID 不变**（幂等）。
"""

from __future__ import annotations

import pytest

from quant4.agents.backtest_agent import BacktestAgent, BacktestConfig
from quant4.agents.data_agent import DataAgent, DataRequest
from quant4.agents.execution_agent import build_order_spec
from quant4.agents.monitoring_agent import MonitoringAgent
from quant4.harness.order_firewall import PriceType, Side, Urgency
from quant4.harness.trials import TrialRegistry


def _config() -> BacktestConfig:
    return BacktestConfig(
        start_date="2020-01-01", end_date="2021-01-01", universe="A",
        holding_period=5, cost_model_version="cmv1", calendar_version="cal1",
        rebalance="M", benchmark="000300",
    )


class TestBacktestRunId:
    """VETO-1：hypothesis_hash 必须进回测结果主键链。"""

    def _run_id(self, hypothesis_hash: str) -> str:
        agent = BacktestAgent()
        return agent.build_report(
            tenant_id="t1", factor_id="f1", hypothesis_hash=hypothesis_hash,
            trial_id="tr1",
            raw_result={"daily_returns": [0.01, 0.02, -0.01], "dates": ["d1", "d2", "d3"]},
            config=_config(),
            yearly_metrics={"2020": {"return": -0.1}},
            stress_periods={"2015": {"ret": -0.3}, "2018": {"ret": -0.2}},
            capacity_curve={"1e8": 0.1, "5e8": 0.05},
            benchmark_comparison={},
        ).run_id

    def test_different_hypothesis_gives_different_run_id(self) -> None:
        assert self._run_id("HASH_A") != self._run_id("HASH_B")

    def test_same_hypothesis_is_idempotent(self) -> None:
        assert self._run_id("HASH_A") == self._run_id("HASH_A")

    def test_different_config_gives_different_run_id(self) -> None:
        agent = BacktestAgent()
        other = BacktestConfig(
            start_date="2020-01-01", end_date="2021-01-01", universe="B",
            holding_period=5, cost_model_version="cmv1", calendar_version="cal1",
            rebalance="M", benchmark="000300",
        )
        kwargs = dict(
            tenant_id="t1", factor_id="f1", hypothesis_hash="HASH_A", trial_id="tr1",
            raw_result={"daily_returns": [0.01, 0.02, -0.01], "dates": ["d1", "d2", "d3"]},
            yearly_metrics={"2020": {"return": -0.1}},
            stress_periods={"2015": {"ret": -0.3}, "2018": {"ret": -0.2}},
            capacity_curve={"1e8": 0.1, "5e8": 0.05},
            benchmark_comparison={},
        )
        a = agent.build_report(config=_config(), **kwargs).run_id
        b = agent.build_report(config=other, **kwargs).run_id
        assert a != b


class TestSnapshotId:
    """快照 ID 必须由内容派生（PRD 10.6 WORM / Q-2）。"""

    def _snapshot(self, close: float, request_id: str = "r1"):
        agent = DataAgent(data_dictionary={"daily.close": "x"})
        request = DataRequest(
            request_id=request_id, tenant_id="t", fields=("daily.close",),
            frequency="daily", start_date="2024-01-01", end_date="2024-01-02",
            universe="A", as_of="2024-01-02",
        )
        rows = [{
            "event_time": "2024-01-01", "publish_time": "2024-01-01",
            "ingest_time": "2024-01-01", "daily.close": close,
        }]
        return agent.build_snapshot(tenant_id="t", request=request, rows=rows)

    def test_content_change_gives_different_snapshot_id(self) -> None:
        """同请求取到不同数据 → 必须是不同快照，否则"不可变"是空话。"""
        assert self._snapshot(10.0).snapshot_id != self._snapshot(99.0).snapshot_id

    def test_same_content_is_idempotent(self) -> None:
        assert self._snapshot(10.0).snapshot_id == self._snapshot(10.0).snapshot_id

    def test_checksum_differs_with_content(self) -> None:
        assert self._snapshot(10.0).checksum != self._snapshot(99.0).checksum


class TestOrderId:
    """order_id 必须覆盖全部影响执行结果的字段。"""

    def _spec(self, **overrides):
        payload = dict(
            tenant_id="t1", strategy_id="s1", account_id="a1", symbol="600000",
            side=Side.BUY, qty=100, price_type=PriceType.MARKET,
        )
        payload.update(overrides)
        return build_order_spec(**payload)

    def test_urgency_change_gives_different_order_id(self) -> None:
        assert self._spec().order_id != self._spec(urgency=Urgency.HIGH).order_id

    def test_qty_change_gives_different_order_id(self) -> None:
        assert self._spec().order_id != self._spec(qty=200).order_id

    def test_account_change_gives_different_order_id(self) -> None:
        assert self._spec().order_id != self._spec(account_id="a2").order_id

    def test_same_spec_is_idempotent(self) -> None:
        assert self._spec().order_id == self._spec().order_id


class TestRiskActionId:
    def _action(self, reason: str, level: str = "L1"):
        return MonitoringAgent().propose_risk_action(
            tenant_id="t", action_type="reduce_leverage", target="s1",
            reason=reason, level=level,
        )

    def test_reason_change_gives_different_action_id(self) -> None:
        assert self._action("a").action_id != self._action("b").action_id

    def test_level_change_gives_different_action_id(self) -> None:
        assert self._action("a", "L1").action_id != self._action("a", "L2").action_id

    def test_same_action_is_idempotent(self) -> None:
        assert self._action("a").action_id == self._action("a").action_id


class TestTrialIndex:
    """trial_index 必须与真实 N 口径一致。"""

    def test_backfill_does_not_consume_index_slot(self) -> None:
        registry = TrialRegistry()
        first = registry.register(
            hypothesis_id="h", hypothesis_hash="hh", snapshot_id="s",
            config_hash="c1", researcher="r",
        )
        assert first.trial_index == 1

        # 补录不得占用序号位
        backfilled = registry.register(
            hypothesis_id="h", hypothesis_hash="hh", snapshot_id="s",
            config_hash="c2", researcher="r", backfilled=True,
        )
        assert backfilled.trial_index == 0

        # 真实 N 的下一条仍是 2
        second = registry.register(
            hypothesis_id="h", hypothesis_hash="hh", snapshot_id="s",
            config_hash="c3", researcher="r",
        )
        assert second.trial_index == 2

    def test_index_matches_denominator(self) -> None:
        """最大 trial_index 必须等于真实 N。"""
        registry = TrialRegistry()
        for i in range(3):
            registry.register(
                hypothesis_id="h", hypothesis_hash="hh", snapshot_id="s",
                config_hash=f"c{i}", researcher="r",
            )
        registry.register(
            hypothesis_id="h", hypothesis_hash="hh", snapshot_id="s",
            config_hash="backfill", researcher="r", backfilled=True,
        )
        real = [r for r in registry.records if not r.backfilled]
        assert max(r.trial_index for r in real) == registry.total_trials()

    def test_backfilled_records_excluded_from_denominator(self) -> None:
        registry = TrialRegistry()
        registry.register(
            hypothesis_id="h", hypothesis_hash="hh", snapshot_id="s",
            config_hash="c1", researcher="r",
        )
        registry.register(
            hypothesis_id="h", hypothesis_hash="hh", snapshot_id="s",
            config_hash="c2", researcher="r", backfilled=True,
        )
        assert registry.total_trials() == 1
        assert registry.total_trials(include_backfilled=True) == 2
