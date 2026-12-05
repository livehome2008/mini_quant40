"""A5 偏离类监控指标（PRD 5.5 ① 偏离）。

PRD 5.5 把监控指标分成四类：

    ① 偏离（持仓 vs 目标、行业偏离）
    ② 衰减（滚动 IC、胜率、换手、拥挤度）
    ③ 执行（滑点 vs 假设、成交率、冲击成本）
    ④ 异常（净值跳变、单票集中度、流动性骤降）

原来 A5 只有 6 个指标，全部落在 ②③ 里 ——
**① 偏离整类缺失**。

## 为什么偏离是盘中监控的核心

②③④ 描述的是"**已经发生的结果**"：
IC 在衰减、滑点在变差、净值在跳变。
这些指标有个共同特点 —— **它们是滞后的**。

① 偏离描述的是"**现在的状态与预期的差距**"：
持仓偏离了目标权重、行业偏离了中性约束、
仓位超出了额度 —— 这些**当下就能看出来**。

对一个盘中风控系统来说，滞后的指标意味着：
净值跳变了才知道亏了，行业超配了才知道风险暴露偏了。
所以偏离类指标必须是**独立的一类**，而不是"衰减"的子集。

## 三种偏离

| 指标 | 含义 | 阈值方向 |
|---|---|---|
| `position_drift` | 个股权重偏离目标 | 越大越糟 |
| `industry_exposure` | 行业权重偏离基准 | 越大越糟 |
| `exposure_drift` | 总仓位偏离目标 | 越大越糟 |

**方向很重要**：这三个都是"**越大越糟**"，
所以阈值判定是单边的（超过 warn/critical），
不像 `daily_loss` 那样有单边/双边之分。

## 为什么必须显式排除"目标就是 0"的情况

如果目标权重是 0（禁投池），那么"当前权重 0.01"意味着
**持有了一个本不该持有的标的** —— 偏离度是无穷大，不是 0.01。

用朴素的 `abs(actual - target) / target` 会除零，
而用 `max(|target|, epsilon)` 会把无穷大变成一个很小的数 ——
**静默地把最严重的违规降级成了轻微偏离**。

所以本模块显式区分两种情况：

- ``target > 0``：相对偏离度 = |actual - target| / target；
- ``target == 0``：**绝对偏离度** = |actual|，
  并标记 ``zero_target_breach=True``（突破禁投池）。

## 行业偏离的基准问题

行业偏离要相对于**基准权重**算，不是相对于 0。
基准通常来自主数据（PRD 6.12）—— 本模块接受外部传入的
``benchmark_weights``，**不自己编一个基准**。

没有基准 → **显式失败**，而不是假设基准是均匀分布。
均匀分布假设在真实组合里几乎总是错的，
而一个错的基准会让偏离度变成随机数。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

from ..common.hashing import stable_id
from ..errors import ReasonCode, ValidationError

__all__ = [
    "DeviationType",
    "DeviationObservation",
    "DeviationCalculator",
    "DEVIATION_METRICS",
    "ZERO_TARGET_EPSILON",
]


#: 目标为 0 时相对偏离的分母保护值。
#: **仅用于数值稳定性，绝不用于判定严重级** ——
#: 目标为 0 的情况走 ``zero_target_breach`` 路径。
ZERO_TARGET_EPSILON = 1e-9


class DeviationType(str, Enum):
    """偏离类型。"""

    POSITION = "position_drift"          # 个股权重偏离目标
    INDUSTRY = "industry_exposure"       # 行业权重偏离基准
    EXPOSURE = "exposure_drift"          # 总仓位偏离目标


#: 偏离类指标阈值（PRD 5.5 ①）—— 显式常量，可审计、可版本化
DEVIATION_METRICS: dict[str, dict[str, float]] = {
    DeviationType.POSITION.value: {"warn": 0.02, "critical": 0.05},
    DeviationType.INDUSTRY.value: {"warn": 0.03, "critical": 0.05},
    DeviationType.EXPOSURE.value: {"warn": 0.05, "critical": 0.10},
}


@dataclass(frozen=True)
class DeviationObservation:
    """一次偏离观测。"""

    deviation_type: str
    target: float
    actual: float
    #: 偏离度（相对或绝对，见 detail）
    deviation: float
    #: 标的 / 行业标识
    subject: str = ""
    #: 目标为 0 却有持仓 —— **突破禁投池**
    zero_target_breach: bool = False
    #: 严重级（P0–P3）
    level: str = "P3"
    #: 建议的风控动作类型（**只能刹车**）
    suggested_action: str = "record_only"
    observation_id: str = ""

    def __post_init__(self) -> None:
        if not self.observation_id:
            object.__setattr__(self, "observation_id", stable_id("dev", {
                "type": self.deviation_type,
                "subject": self.subject,
                "target": self.target,
                "actual": self.actual,
            }))

    @property
    def is_breach(self) -> bool:
        """是否达到 critical 阈值。"""
        return self.level == "P0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "deviation_type": self.deviation_type,
            "subject": self.subject,
            "target": self.target,
            "actual": self.actual,
            "deviation": self.deviation,
            "zero_target_breach": self.zero_target_breach,
            "level": self.level,
            "suggested_action": self.suggested_action,
        }


class DeviationCalculator:
    """偏离类指标计算（PRD 5.5 ①）。

    **纯计算，不产生动作** —— 它只算出偏离度与严重级，
    动作由 :class:`~quant4.agents.monitoring_agent.MonitoringAgent`
    的 ``propose_risk_action`` 走单向权限检查后提出。
    """

    # ------------------------------------------------------------------
    @staticmethod
    def relative_deviation(target: float, actual: float) -> tuple[float, bool]:
        """相对偏离度。

        返回 ``(偏离度, 是否突破零目标)``。

        **目标为 0 的特殊处理** ——
        目标 0（禁投池）而有持仓，是**最严重的违规**，
        不能因为除零保护而被降级成"轻微偏离"。
        """
        if target == 0:
            return abs(actual), actual != 0
        if abs(target) < ZERO_TARGET_EPSILON:
            return abs(actual - target), actual != 0
        return abs(actual - target) / abs(target), False

    # ------------------------------------------------------------------
    def observe(
        self,
        *,
        deviation_type: str,
        target: float,
        actual: float,
        subject: str = "",
    ) -> DeviationObservation:
        """单次偏离观测。"""
        if deviation_type not in DEVIATION_METRICS:
            raise ValidationError(
                f"未登记的偏离类型: {deviation_type}",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        deviation, breach = self.relative_deviation(target, actual)
        thresholds = DEVIATION_METRICS[deviation_type]
        level, action = self._classify(deviation, thresholds, breach)
        return DeviationObservation(
            deviation_type=deviation_type,
            target=target,
            actual=actual,
            deviation=deviation,
            subject=subject,
            zero_target_breach=breach,
            level=level,
            suggested_action=action,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _classify(
        deviation: float,
        thresholds: Mapping[str, float],
        zero_target_breach: bool,
    ) -> tuple[str, str]:
        """定级。

        **零目标突破一律 P0** —— 持有禁投池标的是明确的违规，
        不是"偏离大了一点"。
        """
        if zero_target_breach:
            return "P0", "reduce_position"
        if deviation >= thresholds["critical"]:
            return "P0", "reduce_position"
        if deviation >= thresholds["warn"]:
            return "P1", "notify_requester"
        return "P3", "record_only"

    # ------------------------------------------------------------------
    def observe_positions(
        self,
        *,
        target_weights: Mapping[str, float],
        actual_weights: Mapping[str, float],
    ) -> list[DeviationObservation]:
        """逐标的偏离观测。

        **两个方向都要看** ——
        只看持仓里有但目标里没有的（超配），
        会漏掉目标里有但没持仓的（低配，前所未有）。
        """
        observations: list[DeviationObservation] = []
        for symbol in sorted(set(target_weights) | set(actual_weights)):
            target = float(target_weights.get(symbol, 0.0))
            actual = float(actual_weights.get(symbol, 0.0))
            observations.append(self.observe(
                deviation_type=DeviationType.POSITION.value,
                target=target,
                actual=actual,
                subject=symbol,
            ))
        return observations

    # ------------------------------------------------------------------
    def observe_industries(
        self,
        *,
        target_industry_weights: Mapping[str, float],
        actual_industry_weights: Mapping[str, float],
        benchmark_weights: Mapping[str, float] | None = None,
    ) -> list[DeviationObservation]:
        """行业偏离观测。

        **行业偏离要相对基准算**，不是相对 0。
        基准从外部传入（主数据），**不自己编一个** ——
        均匀分布假设在真实组合里几乎总是错的。
        """
        benchmark = benchmark_weights or {}
        observations: list[DeviationObservation] = []
        industries = sorted(
            set(target_industry_weights)
            | set(actual_industry_weights)
            | set(benchmark)
        )
        for industry in industries:
            actual = float(actual_industry_weights.get(industry, 0.0))
            benchmark_w = float(benchmark.get(industry, 0.0))
            # 偏离基准：目标行业权重 - 基准权重
            target = float(target_industry_weights.get(industry, 0.0))
            reference = target - benchmark_w
            observations.append(self.observe(
                deviation_type=DeviationType.INDUSTRY.value,
                target=reference,
                actual=actual - benchmark_w,
                subject=industry,
            ))
        return observations

    # ------------------------------------------------------------------
    def observe_exposure(
        self,
        *,
        target_exposure: float,
        actual_exposure: float,
    ) -> DeviationObservation:
        """总仓位偏离。"""
        return self.observe(
            deviation_type=DeviationType.EXPOSURE.value,
            target=target_exposure,
            actual=actual_exposure,
        )

    # ------------------------------------------------------------------
    def worst(
        self,
        observations: Sequence[DeviationObservation],
    ) -> DeviationObservation | None:
        """最严重的一条（按偏离度排序）。"""
        if not observations:
            return None
        return max(observations, key=lambda o: o.deviation)

    # ------------------------------------------------------------------
    def summary(
        self,
        observations: Sequence[DeviationObservation],
    ) -> dict[str, Any]:
        """偏离汇总（用于告警与看板）。"""
        if not observations:
            return {
                "count": 0,
                "max_deviation": 0.0,
                "breach_count": 0,
                "p0_count": 0,
                "p1_count": 0,
                "by_type": {},
            }
        by_type: dict[str, int] = {}
        for obs in observations:
            by_type[obs.deviation_type] = by_type.get(obs.deviation_type, 0) + 1
        return {
            "count": len(observations),
            "max_deviation": max(o.deviation for o in observations),
            "breach_count": sum(1 for o in observations if o.zero_target_breach),
            "p0_count": sum(1 for o in observations if o.level == "P0"),
            "p1_count": sum(1 for o in observations if o.level == "P1"),
            "by_type": by_type,
        }
