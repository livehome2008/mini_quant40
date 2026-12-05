"""性能延迟预算（PRD 12.1 / 18.3）。

方法论硬要求：**不能只给总延迟，必须分解到每个阶段**，
否则上线后无法定位瓶颈。

对应 PRD 12.1 的四组预算：

| 编号 | 场景 | 目标 | 分解 |
|---|---|---|---|
| **N1** | 单策略回测（10 年日频，全 A 5000 股） | P95 <= 75 s | 快照加载 8s / 因子计算 30s / 中性化打分 10s / 组合构建 12s / 撮合 18s / 归因报告 7s |
| **N2** | 因子辩论（单因子，6 轮） | P95 <= 180 s | 提案 25s / 批判 20s / 修正 35s / 裁判 8s（每轮） |
| **N3** | 归因日报（T+0 22:00 前） | P95 <= 25 min | 全组合 |
| **N4** | 盘中监控 | 异常→告警 <= 60 s；熔断指令 <= 5 s | 行情摄入 3s / 偏离暴露 5s / 阈值判定 1s / 告警投递 10s |

两个设计要点：

1. **预算分解优先于总预算** —— 超总预算但每阶段都在预算内，是并行化的问题；
   单阶段超预算才是实现的问题。两种问题的处置完全不同。
2. **余量是显式的** —— N1 明确"留出余量"，余量不足意味着高峰期必然违约。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from ..errors import ReasonCode, ValidationError

__all__ = [
    "BudgetStage",
    "StageBudget",
    "LatencyBudget",
    "LATENCY_BUDGETS",
    "N1_BACKTEST",
    "N2_DEBATE",
    "N3_ATTRIBUTION_DAILY",
    "N4_INTRADAY_MONITOR",
    "get_budget",
    "check_stages",
    "PerfClass",
]


class PerfClass(str, Enum):
    """性能超支的归因分类 —— 两种问题处置完全不同。"""

    #: 单阶段超预算 → 实现问题（优化该阶段）
    STAGE_OVERRUN = "stage_overrun"
    #: 总超但各阶段都正常 → 并行化/排队问题
    AGGREGATE_OVERRUN = "aggregate_overrun"
    #: 都在预算内 → 通过
    WITHIN_BUDGET = "within_budget"


@dataclass(frozen=True)
class BudgetStage:
    """一个阶段的延迟预算。"""

    name: str
    budget_seconds: float
    optimization: str = ""
    #: 缓存命中时的预算（如因子计算 30s → 6s）
    cached_budget_seconds: float | None = None

    @property
    def effective_budget(self) -> float:
        return self.budget_seconds

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "budget_seconds": self.budget_seconds,
            "cached_budget_seconds": self.cached_budget_seconds,
            "optimization": self.optimization,
        }


@dataclass(frozen=True)
class LatencyBudget:
    """一组延迟预算。"""

    code: str
    scenario: str
    p95_target_seconds: float
    stages: tuple[BudgetStage, ...]
    #: 显式余量（秒）—— 余量不足意味着高峰期必然违约
    headroom_seconds: float = 0.0
    notes: str = ""

    @property
    def total_budget_seconds(self) -> float:
        """各阶段预算之和（未做并行折算）。"""
        return sum(s.budget_seconds for s in self.stages)

    @property
    def cached_total_seconds(self) -> float:
        return sum(
            s.cached_budget_seconds if s.cached_budget_seconds is not None
            else s.budget_seconds
            for s in self.stages
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "scenario": self.scenario,
            "p95_target_seconds": self.p95_target_seconds,
            "total_budget_seconds": self.total_budget_seconds,
            "cached_total_seconds": self.cached_total_seconds,
            "headroom_seconds": self.headroom_seconds,
            "stages": [s.to_dict() for s in self.stages],
            "notes": self.notes,
        }


# ======================================================================
# N1 · 单策略回测
# ======================================================================
N1_BACKTEST = LatencyBudget(
    code="N1",
    scenario="单策略回测（10 年日频，全 A 5000 股）",
    p95_target_seconds=75.0,
    stages=(
        BudgetStage("快照加载", 8.0, "Parquet + 谓词下推；常用域预加载"),
        BudgetStage("因子计算", 30.0, "算子融合；同因子第二次计算走结果缓存", 6.0),
        BudgetStage("中性化 + 打分", 10.0, "矩阵化；协方差复用"),
        BudgetStage("组合构建", 12.0, "热启动；约束预编译"),
        BudgetStage("撮合", 18.0, "向量化撮合；涨跌停/停牌预标记"),
        BudgetStage("归因 + 报告生成", 7.0, "归因与撮合并行"),
    ),
    notes="合计 85 s → 目标 75 s；缓存命中时 51 s",
)


# ======================================================================
# N2 · 因子辩论
# ======================================================================
N2_DEBATE = LatencyBudget(
    code="N2",
    scenario="因子辩论（单因子，6 轮）",
    p95_target_seconds=180.0,
    stages=(
        BudgetStage("提案", 25.0, "LLM，含检索"),
        BudgetStage("批判", 20.0, "LLM + 前视扫描工具"),
        BudgetStage("修正", 35.0, "LLM + 代码生成 + 沙箱执行"),
        BudgetStage("裁判", 8.0, "规则 + LLM 简要判定"),
    ),
    notes="3 轮合计 264 s → 目标 180 s（靠并行批判 + 小模型裁判）",
)


# ======================================================================
# N3 · 归因日报
# ======================================================================
N3_ATTRIBUTION_DAILY = LatencyBudget(
    code="N3",
    scenario="归因日报（T+0 22:00 前，全组合）",
    p95_target_seconds=25 * 60.0,
    stages=(
        BudgetStage("归因计算", 15 * 60.0, "因子暴露分解 + Brinson"),
        BudgetStage("残差核对", 5 * 60.0, "残差 > 5% 标记 UNEXPLAINED"),
        BudgetStage("报告生成与投递", 5 * 60.0, "模板化生成"),
    ),
    notes="P95 <= 25 min / 全组合",
)


# ======================================================================
# N4 · 盘中监控
# ======================================================================
N4_INTRADAY_MONITOR = LatencyBudget(
    code="N4",
    scenario="盘中监控（异常 → 告警）",
    p95_target_seconds=60.0,
    stages=(
        BudgetStage("行情摄入 + 持仓快照", 3.0, "流式摄入"),
        BudgetStage("偏离/暴露计算", 5.0, "增量计算"),
        BudgetStage("阈值判定 + 分级", 1.0, "分级告警"),
        BudgetStage("告警投递", 10.0, "短信/电话/IM"),
    ),
    headroom_seconds=41.0,
    notes="合计 19 s，P99 <= 45 s；熔断指令 <= 5 s",
)


#: 全部预算（PRD 12.1）
LATENCY_BUDGETS: dict[str, LatencyBudget] = {
    b.code: b for b in (
        N1_BACKTEST, N2_DEBATE, N3_ATTRIBUTION_DAILY, N4_INTRADAY_MONITOR,
    )
}


def get_budget(code: str) -> LatencyBudget:
    budget = LATENCY_BUDGETS.get(code)
    if budget is None:
        raise ValidationError(
            f"未登记的延迟预算: {code}", reason_code=ReasonCode.INVALID_ARGUMENT
        )
    return budget


# ======================================================================
# 核查
# ======================================================================
def check_stages(
    code: str,
    actual_seconds: dict[str, float],
    *,
    cached: bool = False,
) -> dict[str, Any]:
    """按阶段核查耗时。

    返回三个层面的结论：

    - **单阶段超支** → ``STAGE_OVERRUN``（实现问题，优化该阶段）
    - **总超但各阶段正常** → ``AGGREGATE_OVERRUN``（并行化/排队问题）
    - **都在预算内** → ``WITHIN_BUDGET``

    **区分这两者是本模块存在的理由** —— 二者的处置完全不同。
    """
    budget = get_budget(code)

    stage_results: list[dict[str, Any]] = []
    overruns: list[str] = []
    missing: list[str] = []
    total = 0.0
    for stage in budget.stages:
        actual = actual_seconds.get(stage.name)
        limit = (
            stage.cached_budget_seconds
            if cached and stage.cached_budget_seconds is not None
            else stage.budget_seconds
        )
        if actual is None:
            missing.append(stage.name)
            continue
        total += actual
        over = actual > limit
        if over:
            overruns.append(stage.name)
        stage_results.append({
            "stage": stage.name,
            "actual": actual,
            "budget": limit,
            "over": over,
            "overrun_seconds": max(0.0, actual - limit),
            "optimization_hint": stage.optimization,
        })

    if missing:
        perf_class = PerfClass.STAGE_OVERRUN
    elif overruns:
        perf_class = PerfClass.STAGE_OVERRUN
    elif total > budget.p95_target_seconds:
        perf_class = PerfClass.AGGREGATE_OVERRUN
    else:
        perf_class = PerfClass.WITHIN_BUDGET

    # 最慢的阶段 —— 定位瓶颈的第一嫌疑
    slowest = max(stage_results, key=lambda s: s["actual"], default=None)

    return {
        "code": code,
        "perf_class": perf_class.value,
        "total_seconds": total,
        "target_seconds": budget.p95_target_seconds,
        # 达标 = 各阶段都不超 **且** 合计在目标内
        "within_target": perf_class is PerfClass.WITHIN_BUDGET,
        "overrunning_stages": overruns,
        "missing_stages": missing,
        "slowest_stage": slowest["stage"] if slowest else "",
        "stages": stage_results,
        "diagnosis": _diagnose(perf_class, overruns, slowest, budget),
    }


def _diagnose(
    perf_class: PerfClass,
    overruns: Sequence[str],
    slowest: dict[str, Any] | None,
    budget: LatencyBudget,
) -> str:
    if perf_class is PerfClass.WITHIN_BUDGET:
        return f"{budget.code} 在预算内（合计 {budget.total_budget_seconds:.0f}s）"
    if perf_class is PerfClass.STAGE_OVERRUN:
        hint = slowest["optimization_hint"] if slowest else ""
        return (
            f"{budget.code} 阶段超支：{', '.join(overruns)} —— "
            f"优先优化最慢阶段「{slowest['stage'] if slowest else ''}」"
            f"{'（' + hint + '）' if hint else ''}"
        )
    return (
        f"{budget.code} 各阶段均在预算内但合计超总预算 —— "
        "这是并行化/排队问题，不是实现问题"
    )
