"""A5 衰减 / 执行 / 异常类监控指标的计算（PRD 5.5 ②③④）。

PRD 5.5 把监控指标分成四类：

    ① 偏离（持仓 vs 目标、行业偏离）      → :mod:`quant4.agents.deviation_metrics`
    ② 衰减（滚动 IC、胜率、换手、拥挤度）  ← 本模块
    ③ 执行（滑点 vs 假设、成交率、冲击成本） ← 本模块
    ④ 异常（净值跳变、单票集中度、流动性骤降） ← 本模块

## 为什么要单独建这个模块

原来 A5 只有 `MONITORED_METRICS`（阈值表）和 `classify()`（定级），
**没有任何地方把这些指标算出来**。

也就是说：阈值定义了"胜率跌 15% 算 P1"，
但**没有人去算胜率**。调用方只能自己算好再塞进来 ——
而这正是本项目要消灭的「自证」模式：
指标值由调用方提供，A5 只做定级，A5 对"这个值对不对"毫无发言权。

本模块把 ②③④ 的**计算**补齐，让 A5 能从原始数据算出指标值。

## 关键设计

### 1. 方向必须显式，不能靠阈值表的键名猜

②③④ 里的指标**方向不一致**：

| 指标 | 方向 | 越大越糟？ |
|---|---|---|
| `ic_decay` | 衰减幅度 | 是 |
| `turnover_spike` | 换手倍数 | 是 |
| `win_rate_drop` | 胜率跌幅 | 是 |
| `crowding` | 拥挤分位 | 是 |
| `slippage_ratio` | 实际/假设滑点 | 是 |
| `fill_rate_drop` | 成交率跌幅 | 是 |
| `impact_cost` | 冲击成本 | 是 |
| `drawdown` | 回撤幅度 | 是 |
| `daily_loss` | 单日亏损 | 是（只看亏损方向） |
| `concentration` | 单票集中度 | 是 |
| `liquidity_drop` | 流动性跌幅 | 是 |

但 `daily_loss` 有个陷阱：亏损是**单边**的 ——
涨 5% 不是"单日亏损"，是单日**盈利**。

所以本模块对 `daily_loss` 做**单边钳制**：
`max(0, -daily_return)`。涨的时候是 0，不是负数。
如果不做钳制，涨幅会被当成"负的亏损"从而误报 P1。

（对比 `deviation_metrics` 里的偏离类 ——
那些是"绝对值越大越糟"，所以用 `abs`。两类不要混。）

### 2. 分母为零必须显式失败

- `turnover_spike` = 实际换手 / 基准换手 —— 基准为 0 时**没有意义**；
- `ic_decay` = 早期 IC - 近期 IC —— 早期 IC 为 0 时比值无意义。

用 `max(x, epsilon)` 保护会把"无法计算"变成一个**很小的数**，
从而**静默地把最严重的情况降级**（这正是 `deviation_metrics`
里已经踩过并明确禁止的做法）。所以本模块**显式抛错**。

### 3. 拥挤度必须有**参照系**

PRD 8.4：「拥挤度 = 多少人在挖同一个东西」。

孤立的拥挤度数字没有意义 —— 必须相对于**同类策略/因子**的分位。
所以 `crowding` 的输入是**分位数**（0–1），不是绝对资金量。

没有参照系时，调用方会把"我自己的资金量"当成拥挤度 ——
那衡量的是自己的规模，不是拥挤。

### 4. 冲击成本必须走**成本模型**，不能拍脑袋

PRD 6.x 要求冲击成本模型**显式版本化**。
本模块接受**外部传入的每笔冲击成本**（来自成交回报），
**不自己编一个模型** —— 私有的冲击成本模型是本项目的核心资产，
编一个假的会污染所有下游结论。

同样地，`slippage_ratio` 用**实际滑点 / 假设滑点**，
假设滑点来自回测的成本假设（版本化），不是当前值。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

from ..common.hashing import stable_id
from ..errors import ReasonCode, ValidationError

__all__ = [
    "MetricCategory",
    "MetricObservation",
    "HealthCalculator",
    "DECAY_METRICS",
    "EXECUTION_METRICS",
    "ANOMALY_METRICS",
    "HEALTH_METRICS",
]


class MetricCategory(str, Enum):
    """PRD 5.5 的指标类别。"""

    DECAY = "decay"          # ② 衰减
    EXECUTION = "execution"  # ③ 执行
    ANOMALY = "anomaly"      # ④ 异常


#: ② 衰减类指标阈值
DECAY_METRICS: dict[str, dict[str, float]] = {
    "ic_decay": {"warn": 0.30, "critical": 0.50},
    "turnover_spike": {"warn": 2.0, "critical": 3.0},
    "win_rate_drop": {"warn": 0.15, "critical": 0.25},
    "crowding": {"warn": 0.70, "critical": 0.85},
}

#: ③ 执行类指标阈值
EXECUTION_METRICS: dict[str, dict[str, float]] = {
    "slippage_ratio": {"warn": 1.5, "critical": 2.0},
    "fill_rate_drop": {"warn": 0.20, "critical": 0.35},
    "impact_cost": {"warn": 0.003, "critical": 0.006},
}

#: ④ 异常类指标阈值
ANOMALY_METRICS: dict[str, dict[str, float]] = {
    "drawdown": {"warn": 0.05, "critical": 0.10},
    "daily_loss": {"warn": 0.02, "critical": 0.05},
    "concentration": {"warn": 0.15, "critical": 0.25},
    "liquidity_drop": {"warn": 0.30, "critical": 0.50},
}

#: 全部 ②③④ 指标
HEALTH_METRICS: dict[str, dict[str, float]] = {
    **DECAY_METRICS,
    **EXECUTION_METRICS,
    **ANOMALY_METRICS,
}

#: 指标 → 类别
METRIC_CATEGORIES: dict[str, MetricCategory] = {
    **{k: MetricCategory.DECAY for k in DECAY_METRICS},
    **{k: MetricCategory.EXECUTION for k in EXECUTION_METRICS},
    **{k: MetricCategory.ANOMALY for k in ANOMALY_METRICS},
}


@dataclass(frozen=True)
class MetricObservation:
    """一次健康度观测。"""

    metric: str
    category: str
    value: float
    #: 严重级（P0–P3）
    level: str = "P3"
    #: 建议的风控动作类型（**只能刹车**）
    suggested_action: str = "record_only"
    #: 计算依据（供审计复核 —— 不接受黑箱数字）
    detail: dict[str, Any] = field(default_factory=dict)
    observation_id: str = ""

    def __post_init__(self) -> None:
        if not self.observation_id:
            object.__setattr__(self, "observation_id", stable_id("hm", {
                "metric": self.metric,
                "value": self.value,
            }))

    @property
    def is_breach(self) -> bool:
        """是否达到 critical 阈值。"""
        return self.level == "P0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "metric": self.metric,
            "category": self.category,
            "value": self.value,
            "level": self.level,
            "suggested_action": self.suggested_action,
            "detail": dict(self.detail),
        }


class HealthCalculator:
    """②③④ 三类健康度指标的计算（PRD 5.5）。

    **纯计算，不产生动作** —— 与 :class:`DeviationCalculator` 同一约定。
    动作由 :class:`~quant4.agents.monitoring_agent.MonitoringAgent`
    的 ``propose_risk_action`` 走单向权限检查后提出。
    """

    # ------------------------------------------------------------------
    # ② 衰减
    # ------------------------------------------------------------------
    @staticmethod
    def ic_decay(early_ic: float, recent_ic: float) -> float:
        """滚动 IC 衰减幅度。

        ``early_ic - recent_ic`` —— 早期比近期高多少。

        **分母不用早期 IC** —— 因为"IC 从 0.5 掉到 0.3"和
        "IC 从 0.05 掉到 0"是两回事，用比值会让后者的相对衰减
        看起来更严重。PRD 说的是"滚动 IC **衰减**"，
        没说"衰减比例"，所以用**绝对差值**。

        早期 IC 为负时（负因子）用绝对值比较方向。
        """
        if early_ic <= 0:
            raise ValidationError(
                f"早期 IC {early_ic} 非正，无法计算衰减（基准必须为正）",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        return early_ic - recent_ic

    @staticmethod
    def turnover_spike(actual_turnover: float, baseline_turnover: float) -> float:
        """换手异常倍数。

        ``实际换手 / 基准换手``。
        基准为 0 → **显式失败**（没有基准就没有"倍数"）。
        """
        if baseline_turnover <= 0:
            raise ValidationError(
                f"基准换手 {baseline_turnover} 非正，无法计算换手倍数",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        return actual_turnover / baseline_turnover

    @staticmethod
    def win_rate_drop(early_win_rate: float, recent_win_rate: float) -> float:
        """胜率跌幅。

        ``max(0, 早期胜率 - 近期胜率)``。

        **单边钳制** —— 胜率**上升**不是问题，
        负的跌幅会被当成"很大的跌幅"从而误报。
        """
        return max(0.0, early_win_rate - recent_win_rate)

    @staticmethod
    def crowding(crowding_percentile: float) -> float:
        """因子拥挤度分位（0–1）。

        **输入必须是分位数**，不是绝对资金量 ——
        拥挤度衡量的是"多少人在挖同一个东西"，
        必须相对于同类策略/因子才有意义（PRD 8.4）。

        缺参照系时用绝对资金量衡量的是**自己的规模**，不是拥挤。
        """
        if not 0.0 <= crowding_percentile <= 1.0:
            raise ValidationError(
                f"拥挤度分位 {crowding_percentile} 必须在 [0, 1] 之间",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        return crowding_percentile

    # ------------------------------------------------------------------
    # ③ 执行
    # ------------------------------------------------------------------
    @staticmethod
    def slippage_ratio(actual_slippage: float, assumed_slippage: float) -> float:
        """实际滑点 / 假设滑点。

        假设滑点为 0 → **显式失败**（比值无意义）。
        """
        if assumed_slippage <= 0:
            raise ValidationError(
                f"假设滑点 {assumed_slippage} 非正，无法计算滑点倍数",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        return actual_slippage / assumed_slippage

    @staticmethod
    def fill_rate_drop(expected_fill_rate: float, actual_fill_rate: float) -> float:
        """成交率跌幅。

        ``max(0, 预期成交率 - 实际成交率)``。
        同样单边钳制 —— 成交率高于预期不是问题。
        """
        return max(0.0, expected_fill_rate - actual_fill_rate)

    @staticmethod
    def impact_cost(fills: Sequence[Any]) -> float:
        """冲击成本（按成交额加权平均）。

        ``fills`` 的每一项需有 ``qty`` / ``price`` / ``impact_cost``。
        冲击成本**来自成交回报**，本模块**不自己建模** ——
        冲击成本模型是本项目的私有资产且必须显式版本化（PRD 6.x）。

        加权方式用**成交额**（qty × price）而不是简单平均 ——
        大单的成本才是真正拖累组合的成本。
        """
        if not fills:
            raise ValidationError(
                "冲击成本需要成交明细，不能为空",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        total_notional = 0.0
        weighted = 0.0
        for f in fills:
            qty = float(getattr(f, "qty", 0.0))
            price = float(getattr(f, "price", 0.0))
            impact = float(getattr(f, "impact_cost", 0.0))
            notional = qty * price
            if notional <= 0:
                continue
            total_notional += notional
            weighted += impact * notional
        if total_notional <= 0:
            raise ValidationError(
                "成交明细的有效成交额为 0，无法计算冲击成本",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        return weighted / total_notional

    # ------------------------------------------------------------------
    # ④ 异常
    # ------------------------------------------------------------------
    @staticmethod
    def drawdown(peak_nav: float, current_nav: float) -> float:
        """回撤幅度。

        ``(峰值 - 当前) / 峰值``。
        **当前净值高于峰值时返回 0** —— 没有回撤，
        不是负回撤。
        """
        if peak_nav <= 0:
            raise ValidationError(
                f"峰值净值 {peak_nav} 非正，无法计算回撤",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        return max(0.0, (peak_nav - current_nav) / peak_nav)

    @staticmethod
    def daily_loss(daily_return: float) -> float:
        """单日亏损幅度。

        ``max(0, -日收益)`` —— **单边钳制**。
        涨 5% 不是"单日亏损"，是单日盈利；
        不钳制的话涨幅会变成负的亏损从而误报 P1。
        """
        return max(0.0, -daily_return)

    @staticmethod
    def concentration(weights: Mapping[str, float], symbol: str | None = None) -> float:
        """单票集中度。

        给了 ``symbol`` → 该标的的权重；
        没给 → **组合内的最大单票权重**。

        权重为负（做空）时按**绝对值**计 ——
        空头的集中度同样是集中度。
        """
        if not weights:
            raise ValidationError(
                "集中度需要权重字典，不能为空",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        if symbol is not None:
            if symbol not in weights:
                raise ValidationError(
                    f"标的 {symbol} 不在权重字典中",
                    reason_code=ReasonCode.NOT_FOUND,
                )
            return abs(weights[symbol])
        return max(abs(w) for w in weights.values())

    @staticmethod
    def liquidity_drop(avg_volume_before: float, avg_volume_now: float) -> float:
        """流动性跌幅。

        ``max(0, (之前 - 现在) / 之前)``。
        之前为 0 → 显式失败。
        """
        if avg_volume_before <= 0:
            raise ValidationError(
                f"前期平均成交量 {avg_volume_before} 非正，无法计算流动性跌幅",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        return max(0.0, (avg_volume_before - avg_volume_now) / avg_volume_before)

    # ------------------------------------------------------------------
    # 定级
    # ------------------------------------------------------------------
    @staticmethod
    def classify(metric: str, value: float) -> tuple[str, str]:
        """按指标与阈值定级 → ``(level, action)``。

        ②③④ 的阈值语义与偏离类**一致**（越大越糟），
        所以这里和 :class:`DeviationCalculator._classify` 同一套逻辑。
        """
        thresholds = HEALTH_METRICS.get(metric)
        if thresholds is None:
            raise ValidationError(
                f"未登记的健康度指标: {metric}",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        if value >= thresholds["critical"]:
            return "P0", "escalate_to_risk_manager"
        if value >= thresholds["warn"]:
            return "P1", "notify_requester"
        return "P3", "record_only"

    # ------------------------------------------------------------------
    def observe(
        self,
        metric: str,
        value: float,
        *,
        detail: Mapping[str, Any] | None = None,
    ) -> MetricObservation:
        """把算好的指标值定级成观测。

        **注意**：这个方法不计算指标值，只定级 ——
        计算走上面的静态方法，这样调用方必须**明确**用哪个公式。
        """
        if metric not in HEALTH_METRICS:
            raise ValidationError(
                f"未登记的健康度指标: {metric}",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        level, action = self.classify(metric, value)
        return MetricObservation(
            metric=metric,
            category=METRIC_CATEGORIES[metric].value,
            value=value,
            level=level,
            suggested_action=action,
            detail=dict(detail or {}),
        )
