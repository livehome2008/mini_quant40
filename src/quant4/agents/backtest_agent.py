"""A3 · 回测 Agent（Backtest Agent）。

对应 PRD 5.3：

- 职责：事件驱动回测；成本与容量建模；输出可复现的回测报告；**自动登记试验**；
- 撮合与成本必须显式版本化：佣金、印花税、过户费、**冲击成本模型**、
  涨跌停不可成交、停牌、ST、退市、复权、T+1；
- **明令禁止**：❌ 修改成本假设不留痕 ❌ 选择性汇报（必须全区间 + 分年度 +
  至少 2 段压力区间）❌ 跳过 A0 直接执行（绕过预算与登记）
  ❌ 复用自己的缓存快照而不校验 ``snapshot_id``；
- **必须输出"不好看的部分"**：最差年度、最大回撤区间、容量拐点、换手峰值。

**为什么回测由 Agent 承担**：失败诊断需要认知能力；但**计算本身必须是确定性代码**，
Agent 只负责配置、诊断、解释，不参与数值计算（防 E2 幻觉）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from ..common.hashing import hash_obj, stable_id
from ..domain.base import Artifact
from ..errors import ReasonCode, ValidationError
from ..harness.repro import ReproBundle
from .artifacts import BacktestReport
from .base import BaseAgent, Task, TraceSpan

__all__ = [
    "CostModel",
    "BacktestConfig",
    "BacktestEngine",
    "Bar",
    "BacktestAgent",
]


@dataclass(frozen=True)
class CostModel:
    """成本模型（必须显式版本化）。"""

    version: str
    commission_rate: float = 0.00025
    stamp_duty_rate: float = 0.0005     # 卖出侧
    transfer_fee_rate: float = 0.00001
    min_commission: float = 5.0
    impact_coefficient: float = 0.1     # 冲击成本系数（按成交额占比）

    def estimate_cost(self, notional: float, *, is_sell: bool, participation: float) -> float:
        """估算交易成本（确定性算术）。"""
        commission = max(notional * self.commission_rate, self.min_commission)
        stamp = notional * self.stamp_duty_rate if is_sell else 0.0
        transfer = notional * self.transfer_fee_rate
        impact = notional * self.impact_coefficient * participation
        return commission + stamp + transfer + impact

    def fingerprint(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "commission_rate": self.commission_rate,
            "stamp_duty_rate": self.stamp_duty_rate,
            "transfer_fee_rate": self.transfer_fee_rate,
            "impact_coefficient": self.impact_coefficient,
        }


@dataclass
class BacktestConfig:
    """回测配置（config_hash 的来源）。"""

    start_date: str
    end_date: str
    universe: str
    holding_period: int
    rebalance: str
    benchmark: str
    cost_model_version: str
    calendar_version: str
    adjust_type: str = "qfq"
    neutralization: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_date": self.start_date,
            "end_date": self.end_date,
            "universe": self.universe,
            "holding_period": self.holding_period,
            "rebalance": self.rebalance,
            "benchmark": self.benchmark,
            "cost_model_version": self.cost_model_version,
            "calendar_version": self.calendar_version,
            "adjust_type": self.adjust_type,
            "neutralization": self.neutralization,
        }


@dataclass
class Bar:
    """单日行情条。"""

    ts: str
    symbol: str
    close: float
    volume: float
    tradable: bool = True
    limit_up: bool = False
    limit_down: bool = False
    suspended: bool = False
    is_st: bool = False


class BacktestEngine:
    """确定性事件驱动回测内核（数值计算部分，Agent 不参与）。

    撮合约束：涨跌停不可成交、停牌不可成交、ST 过滤、T+1 可卖量限制。
    """

    def __init__(self, cost_model: CostModel) -> None:
        self.cost_model = cost_model

    # ------------------------------------------------------------------
    def run(
        self,
        *,
        bars: Sequence[Bar],
        signals: dict[str, dict[str, float]],
        config: BacktestConfig,
        initial_cash: float = 1e8,
    ) -> dict[str, Any]:
        """运行回测，返回确定性结果字典。"""
        by_date: dict[str, list[Bar]] = {}
        for bar in bars:
            by_date.setdefault(bar.ts, []).append(bar)
        dates = sorted(by_date)

        cash = initial_cash
        holdings: dict[str, int] = {}
        daily_returns: list[float] = []
        turnover_series: list[float] = []
        fills: list[dict[str, Any]] = []
        rejected: list[dict[str, str]] = []
        prev_value = initial_cash

        for i, date in enumerate(dates):
            day_bars = {b.symbol: b for b in by_date[date]}
            if i % max(1, config.holding_period) == 0:
                target = signals.get(date, {})
                targets_qty = self._to_quantities(target, prev_value, day_bars)
                for symbol in sorted(set(holdings) | set(targets_qty)):
                    desired = targets_qty.get(symbol, 0)
                    current = holdings.get(symbol, 0)
                    delta = desired - current
                    if delta == 0:
                        continue
                    bar = day_bars.get(symbol)
                    if bar is None:
                        rejected.append({"symbol": symbol, "reason": "no_bar"})
                        continue
                    if not bar.tradable or bar.suspended:
                        rejected.append({"symbol": symbol, "reason": "suspended"})
                        continue
                    if delta > 0 and bar.limit_up:
                        rejected.append({"symbol": symbol, "reason": "limit_up"})
                        continue
                    if delta < 0 and bar.limit_down:
                        rejected.append({"symbol": symbol, "reason": "limit_down"})
                        continue
                    if bar.is_st:
                        rejected.append({"symbol": symbol, "reason": "st"})
                        continue
                    if delta < 0 and abs(delta) > holdings.get(symbol, 0):
                        # T+1：当日买入不可卖
                        rejected.append({"symbol": symbol, "reason": "t1_restriction"})
                        continue
                    price = bar.close
                    qty = abs(delta)
                    notional = qty * price
                    participation = min(1.0, notional / max(1.0, bar.volume))
                    cost = self.cost_model.estimate_cost(
                        notional, is_sell=delta < 0, participation=participation
                    )
                    if delta > 0:
                        if notional + cost > cash:
                            rejected.append({"symbol": symbol, "reason": "insufficient_cash"})
                            continue
                        cash -= notional + cost
                        holdings[symbol] = holdings.get(symbol, 0) + qty
                    else:
                        cash += notional - cost
                        holdings[symbol] = holdings.get(symbol, 0) - qty
                        if holdings[symbol] == 0:
                            del holdings[symbol]
                    fills.append(
                        {
                            "ts": date,
                            "symbol": symbol,
                            "side": "buy" if delta > 0 else "sell",
                            "price": price,
                            "qty": qty,
                            "cost": cost,
                        }
                    )
                    turnover_series.append(notional)

            cur_value = cash + sum(
                holdings.get(b.symbol, 0) * b.close for b in day_bars.values()
            )
            if prev_value > 0:
                daily_returns.append(cur_value / prev_value - 1.0)
            prev_value = cur_value

        final_value = cash + sum(
            holdings.get(b.symbol, 0) * b.close for b in by_date[dates[-1]]
        ) if dates else initial_cash

        return {
            "daily_returns": daily_returns,
            "fills": fills,
            "rejected": rejected,
            "turnover": turnover_series,
            "dates": dates,
            "final_value": final_value,
        }

    # ------------------------------------------------------------------
    def _to_quantities(
        self,
        target: dict[str, float],
        portfolio_value: float,
        day_bars: dict[str, Bar],
    ) -> dict[str, int]:
        """把目标权重转成目标股数。"""
        if not target:
            return {}
        total_w = sum(w for w in target.values() if w > 0)
        if total_w <= 0:
            return {}
        out: dict[str, int] = {}
        for symbol, weight in target.items():
            if weight <= 0:
                continue
            bar = day_bars.get(symbol)
            if bar is None or bar.close <= 0:
                continue
            notional = portfolio_value * (weight / total_w)
            out[symbol] = int(notional // bar.close)
        return out


class BacktestAgent(BaseAgent):
    """A3 回测 Agent。"""

    agent_id = "agent:A3"

    def __init__(
        self,
        *,
        cost_model: CostModel | None = None,
        budget_limit: int = 100,
    ) -> None:
        super().__init__(budget_limit=budget_limit)
        self.cost_model = cost_model or CostModel(version="v1")
        self.engine = BacktestEngine(self.cost_model)

    # ------------------------------------------------------------------
    def config_hash(self, config: BacktestConfig) -> str:
        return hash_obj({**config.to_dict(), "cost_model": self.cost_model.fingerprint()})

    # ------------------------------------------------------------------
    def build_repro_bundle(
        self,
        *,
        run_id_seed: str,
        code_sha: str,
        data_snapshot_id: str,
        config: BacktestConfig,
        env_digest: str,
        random_seed: int,
        risk_model_version: str = "rmv1",
    ) -> ReproBundle:
        """构造复现五元组 + 第六元（PRD 10.1）。

        **这是 `run_id` 的唯一输入源** ——
        五元组任一项变化，`run_id` 必须跟着变。
        否则"换了数据快照的同配置回测"会和原来共用 `run_id`，
        历史回测的复现身份就丢了（M1 一票否决第 3 项）。

        ``config_hash`` 与 ``cost_model_version`` 取自
        :class:`BacktestConfig` 与成本模型自身 ——
        它们不该由调用方另填，否则两处会不一致。
        """
        return ReproBundle(
            run_id=run_id_seed,
            code_sha=code_sha,
            data_snapshot_id=data_snapshot_id,
            config_hash=self.config_hash(config),
            env_digest=env_digest,
            random_seed=random_seed,
            cost_model_version=self.cost_model.version,
            risk_model_version=risk_model_version,
            calendar_version=config.calendar_version,
        )

    # ------------------------------------------------------------------
    def build_report(
        self,
        *,
        tenant_id: str,
        factor_id: str,
        hypothesis_hash: str,
        trial_id: str,
        raw_result: dict[str, Any],
        config: BacktestConfig,
        yearly_metrics: dict[str, dict[str, float]],
        stress_periods: dict[str, dict[str, float]],
        capacity_curve: dict[str, float],
        benchmark_comparison: dict[str, float],
        code_sha: str = "",
        data_snapshot_id: str = "",
        env_digest: str = "",
        random_seed: int = 42,
        risk_model_version: str = "rmv1",
        repro_bundle: ReproBundle | None = None,
    ) -> BacktestReport:
        """构造回测报告 —— 必须含"不好看的部分"。

        **复现五元组必须进 `run_id`**（M1 一票否决第 3 项）。

        五元组（PRD 10.1）+ 第六元：
        代码 / 数据快照 / 配置 / 环境镜像 / 种子，
        再加成本模型版本、风险模型版本、日历版本。

        可以显式传 ``repro_bundle``（推荐 —— 调用方已经算好的场景），
        也可以传五元组的各个分量让本方法构造。
        """
        from ..common.utils import mean, stdev

        daily = raw_result.get("daily_returns", [])
        if len(daily) < 2:
            raise ValidationError(
                "回测样本不足以产出指标", reason_code=ReasonCode.INVALID_ARGUMENT
            )
        sd = stdev(daily)
        sharpe = mean(daily) / sd * (252 ** 0.5) if sd else 0.0
        annual = mean(daily) * 252

        equity = 1.0
        peak = 1.0
        max_dd = 0.0
        dd_window: tuple[str, str] | None = None
        dd_start = 0
        dates = raw_result.get("dates", [])
        for idx, r in enumerate(daily):
            equity *= (1 + r)
            if equity > peak:
                peak = equity
                dd_start = idx
            dd = equity / peak - 1
            if dd < max_dd:
                max_dd = dd
                if idx < len(dates):
                    dd_window = (
                        dates[dd_start] if dd_start < len(dates) else "",
                        dates[idx],
                    )
        if dd_window is None:
            # 无回撤也必须给出区间（全区间，峰值=谷值），不允许留空
            dd_window = (dates[0], dates[-1]) if dates else ("", "")
        turnover = raw_result.get("turnover", [])
        worst_year = (
            min(yearly_metrics, key=lambda y: yearly_metrics[y].get("return", 0.0))
            if yearly_metrics
            else None
        )
        capacity_inflection: float | None = None
        if capacity_curve:
            worst_cap_key = min(capacity_curve, key=lambda k: capacity_curve[k])
            capacity_inflection = capacity_curve[worst_cap_key]
        turnover_peak = max(turnover) if turnover else 0.0

        # --- 复现五元组（M1 一票否决第 3 项） ---
        #
        # 五元组是 run_id 的**唯一**复现输入源。
        # 原来这里只有 因子 + 假设 + 配置 —— 缺了数据快照和镜像，
        # 于是"换了数据快照的同配置回测"会和原来共用同一个 run_id，
        # 历史回测的复现身份丢失（PRD 15.2 第 3 项）。
        bundle = repro_bundle or self.build_repro_bundle(
            run_id_seed=f"{factor_id}:{trial_id}",
            code_sha=code_sha,
            data_snapshot_id=data_snapshot_id,
            config=config,
            env_digest=env_digest,
            random_seed=random_seed,
            risk_model_version=risk_model_version,
        )

        return BacktestReport(
            tenant_id=tenant_id,
            # run_id 必须覆盖假设哈希 —— M1 一票否决第 1 项：
            # "hypothesis_hash 进回测结果主键链"，否则两套不同假设下的
            # 同因子同配置回测会共用同一个 run_id，"当时那份假设是哪份"
            # 就再也追不回来了（HARKing 检测永久失效）。
            #
            # 同时必须覆盖**复现五元组** —— M1 一票否决第 3 项。
            run_id=stable_id(
                "run",
                {
                    "factor": factor_id,
                    "hyp": hypothesis_hash,
                    "repro": bundle.fingerprint_hash,
                },
            ),
            repro_bundle=bundle,
            factor_id=factor_id,
            hypothesis_hash=hypothesis_hash,
            trial_id=trial_id,
            sharpe=sharpe,
            annual_return=annual,
            max_drawdown=abs(max_dd),
            turnover=len(turnover),
            yearly_metrics=yearly_metrics,
            stress_periods=stress_periods,
            capacity_curve=capacity_curve,
            worst_year=worst_year,
            max_drawdown_window=dd_window,
            capacity_inflection_aum=capacity_inflection,
            turnover_peak=turnover_peak,
            benchmark_comparison=benchmark_comparison,
            daily_returns=list(daily),
        )

    # ------------------------------------------------------------------
    def _run(self, task: Task, spans: list[TraceSpan]) -> Artifact:
        config = task.payload.get("config")
        if not isinstance(config, BacktestConfig):
            raise ValidationError(
                "payload 必须包含 BacktestConfig", reason_code=ReasonCode.INVALID_ARGUMENT
            )
        raw = self.engine.run(
            bars=task.payload.get("bars", []),
            signals=task.payload.get("signals", {}),
            config=config,
        )
        report = self.build_report(
            tenant_id=task.tenant_id,
            factor_id=task.payload.get("factor_id", "unknown"),
            hypothesis_hash=task.payload.get("hypothesis_hash", ""),
            trial_id=task.payload.get("trial_id", ""),
            raw_result=raw,
            config=config,
            yearly_metrics=task.payload.get("yearly_metrics", {}),
            stress_periods=task.payload.get("stress_periods", {}),
            capacity_curve=task.payload.get("capacity_curve", {}),
            benchmark_comparison=task.payload.get("benchmark_comparison", {}),
            # 复现五元组（M1 一票否决第 3 项）——
            # 这些值必须来自**执行上下文**，而不是留空默认值：
            # 留空的话，"没接快照"和"用了快照 s1"会得到同一个 run_id，
            # 那正是这一项要防的事。
            code_sha=task.payload.get("code_sha", ""),
            data_snapshot_id=task.payload.get("data_snapshot_id", ""),
            env_digest=task.payload.get("env_digest", ""),
            random_seed=int(task.payload.get("random_seed", 42)),
            risk_model_version=task.payload.get("risk_model_version", "rmv1"),
        )
        self._record_span(spans, self._span("backtest", runs=1, ok=True))
        return report
