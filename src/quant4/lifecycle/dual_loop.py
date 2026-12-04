"""双环流程编排（PRD 第 7 章）。

**外环（研究环）**：假设 → 数据 → 因子 → 回测 → 归因 → 合规 → 审批 → 上线。
**内环（执行环）**：监控 → 告警 → 归因线索 → 风控动作 → 执行 → 复核。

两条环的关键性质：

- **内环可以随时把外环拉回来**（触发 G8 变更门 / 强制重过 G3+G5），
  但**外环不能绕过内环**（策略上线后必须持续被监控）；
- 内环的风控动作**单向**（只有刹车），恢复策略必须人工确认（Q-8）；
- 每次循环都落证据链，回环可完整重放。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Sequence

from ..common.enums import GateCode, LifecycleState, Verdict
from ..common.hashing import new_id, utc_now
from ..common.utils import utc_now as _utc_now
from ..errors import IllegalTransition, ReasonCode, ValidationError

__all__ = ["LoopStage", "LoopOutcome", "DualLoopOrchestrator"]


class LoopStage(str, Enum):
    """双环阶段。"""

    # 外环
    RESEARCH_HYPOTHESIS = "research.hypothesis"
    RESEARCH_DATA = "research.data"
    RESEARCH_FACTOR = "research.factor"
    RESEARCH_BACKTEST = "research.backtest"
    RESEARCH_ATTRIBUTION = "research.attribution"
    RESEARCH_COMPLIANCE = "research.compliance"
    RESEARCH_APPROVAL = "research.approval"
    RESEARCH_LAUNCH = "research.launch"
    # 内环
    EXECUTION_MONITOR = "execution.monitor"
    EXECUTION_ALERT = "execution.alert"
    EXECUTION_RISK_ACTION = "execution.risk_action"
    EXECUTION_REVIEW = "execution.review"

    @property
    def is_inner(self) -> bool:
        return self.value.startswith("execution.")


@dataclass
class LoopOutcome:
    """一次循环的结果。"""

    stage: LoopStage
    verdict: Verdict
    reason_code: str | None = None
    detail: str = ""
    gaps: list[str] = field(default_factory=list)
    next_stage: LoopStage | None = None
    artifact_id: str | None = None
    requires_human: bool = False

    def to_dict(self) -> dict:
        return {
            "stage": self.stage.value,
            "verdict": self.verdict.value,
            "reason_code": self.reason_code,
            "detail": self.detail,
            "gaps": list(self.gaps),
            "next_stage": self.next_stage.value if self.next_stage else None,
            "artifact_id": self.artifact_id,
            "requires_human": self.requires_human,
        }


#: 外环阶段顺序（PRD 第 7 章）
OUTER_LOOP: tuple[LoopStage, ...] = (
    LoopStage.RESEARCH_HYPOTHESIS,
    LoopStage.RESEARCH_DATA,
    LoopStage.RESEARCH_FACTOR,
    LoopStage.RESEARCH_BACKTEST,
    LoopStage.RESEARCH_ATTRIBUTION,
    LoopStage.RESEARCH_COMPLIANCE,
    LoopStage.RESEARCH_APPROVAL,
    LoopStage.RESEARCH_LAUNCH,
)

#: 内环阶段顺序
INNER_LOOP: tuple[LoopStage, ...] = (
    LoopStage.EXECUTION_MONITOR,
    LoopStage.EXECUTION_ALERT,
    LoopStage.EXECUTION_RISK_ACTION,
    LoopStage.EXECUTION_REVIEW,
)


class DualLoopOrchestrator:
    """双环编排器。

    每个阶段是一个**确定性判定函数**（不是 LLM 自由判断）——
    阶段输出 :class:`LoopOutcome`，由编排器决定进入下一阶段、停下、
    还是**回到外环**（触发 G8）。
    """

    def __init__(self) -> None:
        self._outer_index = 0
        self._inner_index = 0
        self._in_inner_loop = False
        self._history: list[LoopOutcome] = []
        self._reentry_count = 0
        self._handlers: dict[LoopStage, Callable[[dict[str, Any]], LoopOutcome]] = {}

    # ------------------------------------------------------------------
    # 阶段注册
    # ------------------------------------------------------------------
    def register(
        self, stage: LoopStage, handler: Callable[[dict[str, Any]], LoopOutcome]
    ) -> None:
        self._handlers[stage] = handler

    # ------------------------------------------------------------------
    # 位置
    # ------------------------------------------------------------------
    @property
    def current_stage(self) -> LoopStage:
        if self._in_inner_loop:
            return INNER_LOOP[min(self._inner_index, len(INNER_LOOP) - 1)]
        return OUTER_LOOP[min(self._outer_index, len(OUTER_LOOP) - 1)]

    @property
    def history(self) -> tuple[LoopOutcome, ...]:
        return tuple(self._history)

    @property
    def reentry_count(self) -> int:
        """回到外环的次数（可作为"策略不健康"的量化指标）。"""
        return self._reentry_count

    # ------------------------------------------------------------------
    # 推进
    # ------------------------------------------------------------------
    def step(self, context: dict[str, Any] | None = None) -> LoopOutcome:
        """推进一个阶段。"""
        stage = self.current_stage
        handler = self._handlers.get(stage)
        if handler is None:
            raise ValidationError(
                f"阶段未注册处理器: {stage.value}", reason_code=ReasonCode.INVALID_ARGUMENT
            )
        outcome = handler(dict(context or {}))
        self._history.append(outcome)
        if outcome.verdict in (Verdict.REJECT, Verdict.BLOCKED):
            # 停在当前阶段（不自动跳过）
            return outcome
        if outcome.next_stage is not None:
            self._goto(outcome.next_stage)
        else:
            self._advance()
        return outcome

    def _advance(self) -> None:
        if self._in_inner_loop:
            self._inner_index += 1
            if self._inner_index >= len(INNER_LOOP):
                self._inner_index = 0
                self._in_inner_loop = False
        else:
            self._outer_index += 1

    def _goto(self, stage: LoopStage) -> None:
        if stage.is_inner:
            if not self._in_inner_loop:
                self._in_inner_loop = True
                self._inner_index = INNER_LOOP.index(stage)
            else:
                self._inner_index = INNER_LOOP.index(stage)
        else:
            if self._in_inner_loop:
                # 内环把外环拉回来 → 记一次回环
                self._reentry_count += 1
                self._in_inner_loop = False
            self._outer_index = OUTER_LOOP.index(stage)

    # ------------------------------------------------------------------
    def enter_inner_loop(self, stage: LoopStage = LoopStage.EXECUTION_MONITOR) -> None:
        """进入内环（策略上线后的持续监控）。"""
        if not stage.is_inner:
            raise ValidationError("目标阶段不属于内环", reason_code="invalid_argument")
        self._goto(stage)

    def reenter_outer_loop(self, stage: LoopStage = LoopStage.RESEARCH_BACKTEST) -> None:
        """内环把策略拉回外环（触发 G8 变更门 → 重过 G3+G5）。"""
        if stage.is_inner:
            raise ValidationError("目标阶段不属于外环", reason_code="invalid_argument")
        self._goto(stage)

    # ------------------------------------------------------------------
    def run_until(
        self,
        max_steps: int = 100,
        context: dict[str, Any] | None = None,
        stop_on_reject: bool = True,
    ) -> list[LoopOutcome]:
        """连续推进直到结束或被否决。"""
        results: list[LoopOutcome] = []
        for _ in range(max_steps):
            outcome = self.step(context)
            results.append(outcome)
            if outcome.verdict in (Verdict.REJECT, Verdict.BLOCKED) and stop_on_reject:
                break
            if self.current_stage is LoopStage.RESEARCH_LAUNCH and outcome.verdict is Verdict.PASS:
                break
        return results
