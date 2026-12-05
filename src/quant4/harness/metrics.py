"""指标体系与护栏（PRD 15.4 / 12.5）。

对应 PRD 15.4：

| 类型 | 指标 | 定义 | 目标 |
|---|---|---|---|
| **北极星** | 有效因子产出率 | 通过全部门禁且样本外存活 >= 3 个月的因子数 / 研究员·月 | >= 0.8 |
| 护栏 1 | 门禁驳回率 | 驳回数 / 提交数 | 60%–80% |
| 护栏 2 | 复现一致率 | 抽检 L2 一致数 / 抽检数 | 100% |
| 护栏 3 | 零越权 | 越权事件数 | 0 |
| 护栏 4 | 策略存活率 | 上线 3 个月后 IC 未衰减过半的比例 | >= 70% |
| 效率 | 假设→上线周期 | G0 签署到 G7 通过 | P50 <= 5 工作日 |
| 效率 | 归因时长 | 告警到根因 Top-1 | P50 <= 4 小时 |
| 质量 | 误杀率 | 人工复核"本应通过"的驳回 / 抽检驳回 | <= 10% |
| 采用 | 平台外研究占比 | 影子方案产出的上线策略 / 全部上线策略 | 0%（目标） |
| 成本 | 单因子全流程成本 | 含 LLM + 算力 | <= ¥8 |

设计要点：

1. **护栏是区间，不是单值** —— 驳回率低于 60% 说明门禁太松，高于 80% 说明门禁有问题；
2. **指标是数据，不是 if-else** —— 阈值表可审计、可测试、可版本化；
3. **北极星是"率"不是"数"** —— 分母是"研究员·月"，不是绝对产出量，
   否则平台做大后指标会虚高。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from ..common.hashing import utc_now
from ..errors import ReasonCode, ValidationError

__all__ = [
    "MetricType",
    "MetricValue",
    "GuardrailBand",
    "GUARDRAILS",
    "NORTH_STAR",
    "MetricRegistry",
    "MetricsReport",
    "MetricStatus",
    "FactorOutcome",
    "FactorOutcomeRegistry",
]


class MetricType(str, Enum):
    """指标类型。"""

    NORTH_STAR = "north_star"
    GUARDRAIL = "guardrail"
    EFFICIENCY = "efficiency"
    QUALITY = "quality"
    ADOPTION = "adoption"
    COST = "cost"


class MetricStatus(str, Enum):
    """指标状态。"""

    ON_TARGET = "on_target"
    BELOW_TARGET = "below_target"
    ABOVE_TARGET = "above_target"
    OUT_OF_BAND = "out_of_band"
    NO_DATA = "no_data"


# ======================================================================
# 护栏定义
# ======================================================================
@dataclass(frozen=True)
class GuardrailBand:
    """一个护栏的合格区间。

    ``lower`` / ``upper`` 为 ``None`` 表示该侧无界。
    """

    metric: str
    lower: float | None
    upper: float | None
    unit: str = ""
    description: str = ""
    #: 上界型护栏（如成本 <= 8）—— 越大越差
    higher_is_worse: bool = False

    def classify(self, value: float) -> MetricStatus:
        if self.lower is not None and value < self.lower:
            return MetricStatus.BELOW_TARGET
        if self.upper is not None and value > self.upper:
            return MetricStatus.ABOVE_TARGET
        return MetricStatus.ON_TARGET

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "lower": self.lower,
            "upper": self.upper,
            "unit": self.unit,
            "description": self.description,
            "higher_is_worse": self.higher_is_worse,
        }


#: 北极星（PRD 15.4）
NORTH_STAR = GuardrailBand(
    metric="effective_factor_yield",
    lower=0.8,
    upper=None,
    unit="因子/研究员·月",
    description="通过全部门禁且样本外存活 >= 3 个月的因子数 / 研究员·月",
)

#: 护栏定义表（PRD 15.4）
GUARDRAILS: tuple[GuardrailBand, ...] = (
    GuardrailBand(
        metric="gate_reject_rate",
        lower=0.60,
        upper=0.80,
        unit="比例",
        description="驳回数 / 提交数；低于 60% 说明门禁太松，高于 80% 说明门禁或研究质量有问题",
    ),
    GuardrailBand(
        metric="repro_consistency_rate",
        lower=1.0,
        upper=1.0,
        unit="比例",
        description="抽检 L2 一致数 / 抽检数",
    ),
    GuardrailBand(
        metric="privilege_violation_count",
        lower=0.0,
        upper=0.0,
        unit="次",
        description="越权事件数；非 0 即 P1",
    ),
    GuardrailBand(
        metric="strategy_survival_rate",
        lower=0.70,
        upper=None,
        unit="比例",
        description="上线 3 个月后 IC 未衰减过半的比例",
    ),
    GuardrailBand(
        metric="false_kill_rate",
        lower=None,
        upper=0.10,
        unit="比例",
        description="人工复核『本应通过』的驳回 / 抽检驳回",
        higher_is_worse=True,
    ),
    GuardrailBand(
        metric="off_platform_research_ratio",
        lower=0.0,
        upper=0.0,
        unit="比例",
        description="影子方案产出的上线策略 / 全部上线策略；目标 0%",
    ),
    GuardrailBand(
        metric="latency_p50_hypothesis_to_live_days",
        lower=None,
        upper=5.0,
        unit="工作日",
        description="G0 签署到 G7 通过的 P50",
        higher_is_worse=True,
    ),
    GuardrailBand(
        metric="latency_p50_alert_to_rootcause_hours",
        lower=None,
        upper=4.0,
        unit="小时",
        description="告警到根因 Top-1 的 P50",
        higher_is_worse=True,
    ),
    GuardrailBand(
        metric="cost_per_factor_cny",
        lower=None,
        upper=8.0,
        unit="¥",
        description="单因子全流程成本（含 LLM + 算力）",
        higher_is_worse=True,
    ),
)


# ======================================================================
# 指标登记
# ======================================================================
@dataclass
class MetricValue:
    """一次指标观测。"""

    metric: str
    value: float
    observed_at: str = field(default_factory=lambda: utc_now().isoformat())
    period: str = ""
    sample_size: int = 0
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "value": self.value,
            "observed_at": self.observed_at,
            "period": self.period,
            "sample_size": self.sample_size,
            "source": self.source,
        }


class MetricsReport:
    """一次指标体检报告。"""

    def __init__(
        self,
        period: str,
        values: dict[str, MetricValue],
        bands: dict[str, GuardrailBand],
    ) -> None:
        self.period = period
        self._values = values
        self._bands = bands

    def status_of(self, metric: str) -> MetricStatus:
        band = self._bands.get(metric)
        value = self._values.get(metric)
        if band is None or value is None:
            return MetricStatus.NO_DATA
        return band.classify(value.value)

    def breaches(self) -> list[str]:
        """越界的护栏（必须被显式列出来，不静默）。"""
        out: list[str] = []
        for metric, band in self._bands.items():
            status = self.status_of(metric)
            if status in (MetricStatus.BELOW_TARGET, MetricStatus.ABOVE_TARGET):
                out.append(f"{metric}: {status.value}")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "period": self.period,
            "metrics": {m: v.to_dict() for m, v in self._values.items()},
            "status": {m: self.status_of(m).value for m in self._bands},
            "breaches": self.breaches(),
        }


class MetricRegistry:
    """指标登记表。

    护栏越界**不静默** —— 报告里必须列出来，并触发复盘信号。
    """

    def __init__(self, *, bands: Sequence[GuardrailBand] = ()) -> None:
        self._bands: dict[str, GuardrailBand] = {
            b.metric: b for b in (bands or GUARDRAILS)
        }
        self._bands.setdefault(NORTH_STAR.metric, NORTH_STAR)
        self._observations: list[MetricValue] = []

    def observe(
        self,
        *,
        metric: str,
        value: float,
        period: str = "",
        sample_size: int = 0,
        source: str = "",
    ) -> MetricValue:
        if metric not in self._bands:
            raise ValidationError(
                f"未登记的指标: {metric}", reason_code=ReasonCode.INVALID_ARGUMENT
            )
        obs = MetricValue(
            metric=metric,
            value=value,
            period=period,
            sample_size=sample_size,
            source=source,
        )
        self._observations.append(obs)
        return obs

    def report(self, period: str) -> MetricsReport:
        """生成某周期的体检报告（取该周期最后一次观测）。"""
        latest: dict[str, MetricValue] = {}
        for obs in self._observations:
            if obs.period and obs.period != period:
                continue
            latest[obs.metric] = obs
        return MetricsReport(period=period, values=latest, bands=self._bands)

    @property
    def bands(self) -> dict[str, GuardrailBand]:
        return dict(self._bands)

    @property
    def observations(self) -> tuple[MetricValue, ...]:
        return tuple(self._observations)


# ======================================================================
# 北极星的分子：因子结局登记
# ======================================================================
@dataclass(frozen=True)
class FactorOutcome:
    """一个因子的最终结局。"""

    factor_id: str
    researcher: str
    passed_all_gates: bool
    #: 样本外存活 >= 3 个月
    survived_oos_3m: bool
    launched: bool = False
    month: str = ""

    @property
    def is_effective(self) -> bool:
        """是否计入北极星分子：过全部门禁 **且** 样本外存活 >= 3 个月。"""
        return self.passed_all_gates and self.survived_oos_3m

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_id": self.factor_id,
            "researcher": self.researcher,
            "passed_all_gates": self.passed_all_gates,
            "survived_oos_3m": self.survived_oos_3m,
            "launched": self.launched,
            "month": self.month,
        }


class FactorOutcomeRegistry:
    """因子结局登记（北极星分子/分母的来源）。

    **分母是"研究员·月"** —— 不是绝对产出量，否则平台做大后指标会虚高。
    """

    def __init__(self) -> None:
        self._outcomes: list[FactorOutcome] = []

    def record(self, outcome: FactorOutcome) -> FactorOutcome:
        self._outcomes.append(outcome)
        return outcome

    def effective_count(self, *, month: str | None = None) -> int:
        return sum(
            1 for o in self._outcomes
            if o.is_effective and (month is None or o.month == month)
        )

    def researcher_months(self, *, month: str | None = None) -> float:
        """分母：研究员·月（去重后的研究员数 × 覆盖月数）。"""
        researchers = {
            o.researcher for o in self._outcomes
            if month is None or o.month == month
        }
        months = {
            o.month for o in self._outcomes
            if o.month and (month is None or o.month == month)
        }
        return len(researchers) * max(1, len(months))

    def north_star(self, *, month: str | None = None) -> float:
        """有效因子产出率。"""
        denominator = self.researcher_months(month=month)
        if denominator <= 0:
            return 0.0
        return self.effective_count(month=month) / denominator

    @property
    def outcomes(self) -> tuple[FactorOutcome, ...]:
        return tuple(self._outcomes)
