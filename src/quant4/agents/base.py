"""Agent 通用契约（PRD 5.0 —— 所有 Agent 强制）。

| 契约 | 内容 |
|---|---|
| 身份 | 每个 Agent 独立 service identity + 能力令牌（TTL ≤ 15min，按任务签发） |
| 输入 | 只接受 ``Task`` 结构体（task_id / tenant_id / budget / deadline / autonomy_level） |
| 输出 | 只输出 ``Artifact``（JSON Schema 强校验 + 落证据链），**自然语言自由文本不计为产出** |
| 工具 | 只可调用 Harness 注册的工具；未注册工具 = 不存在 |
| 记忆 | 会话记忆按 tenant_id 隔离；不得跨策略携带 |
| 失败 | 失败必须显式 ``FAILED(reason_code)``，禁止"编一个看起来合理的结果" |
| 幂等 | 同一 task_id 重复执行返回同一 artifact_id，不重复计数试验 |
| 预算 | 超预算 → 降级或排队，不得静默放行 |
| 可观测 | 每步 span 落 trace |

本模块把这些契约落成**可执行**的形式：
:class:`BaseAgent` 提供统一的 ``execute`` 生命周期（幂等 + 预算 + trace + 失败显式化），
子类只需实现 ``_run``。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from pydantic import BaseModel, ConfigDict, Field

from ..common.enums import AutonomyLevel
from ..common.hashing import stable_id
from ..common.utils import utc_now
from ..domain.base import Artifact
from ..errors import (
    BudgetExceeded,
    PrivilegeEscalation,
    QuantError,
    ReasonCode,
    ValidationError,
)
from ..harness.injection import ToolCall, ToolRegistry, ToolSpec
from ..harness.memory import MemoryEntry, MemoryScope, MemoryStore
from ..harness.observability import ObservabilityCollector

__all__ = [
    "Task",
    "AgentResult",
    "TraceSpan",
    "BaseAgent",
    "LLMBackend",
    "DeterministicLLM",
    "EgressViolation",
]


# ======================================================================
# Task
# ======================================================================
class Task(BaseModel):
    """Agent 任务的唯一输入结构。"""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    budget: int = Field(default=100, ge=0)
    deadline: str | None = None
    autonomy_level: AutonomyLevel = AutonomyLevel.L1_DRAFT
    payload: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = None


# ======================================================================
# Result
# ======================================================================
class EgressViolation(ValueError):
    """span 明细含策略内容（PRD 12.4 零出网 / TA-12）。

    单独一个异常类型，而不是普通 ``ValueError`` ——
    因为它必须以 ``wall_crossing_attempt`` 这个原因码失败，
    而不是退化成笼统的 ``internal_error``（PRD 5.0 失败显式化）。
    """


@dataclass
class TraceSpan:
    """可观测 span（PRD 5.0 可观测契约）。"""

    span_id: str
    agent_id: str
    tool: str
    tokens: int
    latency_ms: float
    cost: float
    ok: bool
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "agent_id": self.agent_id,
            "tool": self.tool,
            "tokens": self.tokens,
            "latency_ms": self.latency_ms,
            "cost": self.cost,
            "ok": self.ok,
            "detail": dict(self.detail),
        }


@dataclass
class AgentResult:
    """Agent 执行结果。

    失败时 ``artifact`` 为 ``None`` 且 ``reason_code`` 非空 ——
    **绝不返回"看起来合理"的假结果**（PRD 5.0 失败契约）。
    """

    task_id: str
    agent_id: str
    artifact: Artifact | None
    ok: bool
    reason_code: str | None = None
    error: str | None = None
    spans: list[TraceSpan] = field(default_factory=list)
    degraded: bool = False
    degradation_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "artifact": self.artifact.payload() if self.artifact else None,
            "artifact_id": self.artifact.artifact_id if self.artifact else None,
            "ok": self.ok,
            "reason_code": self.reason_code,
            "error": self.error,
            "spans": [s.to_dict() for s in self.spans],
            "degraded": self.degraded,
            "degradation_note": self.degradation_note,
        }

    @classmethod
    def failed(
        cls,
        task: Task,
        reason_code: ReasonCode,
        error: str,
        spans: list[TraceSpan] | None = None,
    ) -> "AgentResult":
        return cls(
            task_id=task.task_id,
            agent_id=task.agent_id,
            artifact=None,
            ok=False,
            reason_code=reason_code.value,
            error=error,
            spans=spans or [],
        )


# ======================================================================
# LLM 后端（可替换 —— PRD 3.1 原则 1）
# ======================================================================
class LLMBackend(Protocol):
    """LLM 后端协议。

    Agent 层可以替换模型，但**输出必须落成确定性工件**（PRD 1.4 T3）。
    """

    def complete(self, prompt: str, *, max_tokens: int = 1024) -> str: ...


class DeterministicLLM:
    """确定性"回声"后端 —— 用于测试与离线复现。

    它**不假装**能产生经济逻辑，而是按调用方给定的模板返回。
    真实系统应接入本地推理（PRD TA-7）。
    """

    def __init__(self, responses: dict[str, str] | None = None) -> None:
        self._responses = dict(responses or {})
        self.calls: list[str] = []

    def complete(self, prompt: str, *, max_tokens: int = 1024) -> str:
        self.calls.append(prompt)
        for key, value in self._responses.items():
            if key in prompt:
                return value
        return ""


# ======================================================================
# BaseAgent
# ======================================================================
class BaseAgent:
    """Agent 基类：统一生命周期。

    生命周期：``execute`` → 幂等检查 → 预算检查 → ``_run`` → 产出工件。

    **运行时强制的契约**（不只是文档里的条款）：

    | 契约 | 强制点 |
    |---|---|
    | 工具白名单 | :meth:`call_tool` —— 未注册工具不存在，参数白名单校验 |
    | 记忆隔离 | :meth:`remember` / :meth:`recall` —— 三维定位，不得跨策略携带 |
    | 幂等 | 同 task_id 返回同 artifact_id |
    | 预算 | 超限 → 显式失败，不静默放行 |
    | 失败显式化 | 绝不返回"看起来合理"的假结果 |
    """

    agent_id: str = "agent:base"

    def __init__(
        self,
        *,
        budget_limit: int = 100,
        memory: "MemoryStore | None" = None,
        tools: "ToolRegistry | None" = None,
    ) -> None:
        self._budget_limit = budget_limit
        self._results: dict[str, AgentResult] = {}
        #: 记忆存储（PRD 5.0：会话记忆按 tenant_id 隔离，不得跨策略携带）
        self._memory = memory
        #: 工具白名单（PRD 5.0：未注册工具 = 不存在）
        self._tools = tools
        #: 本次执行产生的工具调用记录（审计用）
        self._tool_calls: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    @property
    def budget_limit(self) -> int:
        return self._budget_limit

    @property
    def memory(self) -> "MemoryStore | None":
        return self._memory

    @property
    def tools(self) -> "ToolRegistry | None":
        return self._tools

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        """已发生的工具调用（审计对账）。"""
        return list(self._tool_calls)

    # ------------------------------------------------------------------
    # 工具白名单（PRD 5.0 / 12.4）
    # ------------------------------------------------------------------
    def call_tool(
        self,
        tool_id: str,
        params: dict[str, Any] | None = None,
    ) -> "ToolSpec":
        """通过白名单调用一个工具。

        **这是 Agent 触达外部能力的唯一入口** ——
        未注册的工具在结构上不可达，参数只能来自白名单。

        没有配置 ``ToolRegistry`` 时调用本方法 → 拒绝。
        理由：没接白名单的 Agent 看起来"能干活"，
        但实际上它的工具能力是**不受约束**的 ——
        那比显式报错危险得多。
        """
        if self._tools is None:
            raise PrivilegeEscalation(
                f"Agent {self.agent_id} 未接入工具白名单，"
                f"无权调用工具 {tool_id}",
                reason_code=ReasonCode.PRIVILEGE_ESCALATION,
                agent_id=self.agent_id,
                tool_id=tool_id,
            )
        call = ToolCall(
            tool_id=tool_id,
            params=dict(params or {}),
            agent_id=self.agent_id,
        )
        spec = self._tools.validate_call(call)
        self._tool_calls.append({
            "tool_id": tool_id,
            "agent_id": self.agent_id,
            "params": sorted(params or {}),
            "validated": True,
        })
        return spec

    # ------------------------------------------------------------------
    # 记忆（PRD 5.0）
    # ------------------------------------------------------------------
    def _memory_scope(self, task: "Task") -> "MemoryScope":
        """从任务构造记忆作用域。

        **三维缺一不可**：
        - ``tenant_id`` 取自任务（安全边界）；
        - ``strategy_id`` 取自 payload（治理边界，缺省 ``"__none__"``）；
        - ``session_id`` 取自 payload 或 task_id（会话边界）。
        """
        if self._memory is None:
            raise ValidationError(
                f"Agent {self.agent_id} 未接入记忆存储",
                reason_code=ReasonCode.INVALID_ARGUMENT,
                agent_id=self.agent_id,
            )
        return MemoryScope(
            tenant_id=task.tenant_id,
            strategy_id=str(
                task.payload.get("strategy_id") or "__none__"
            ),
            session_id=str(
                task.payload.get("session_id") or task.task_id
            ),
        )

    def remember(
        self,
        task: "Task",
        *,
        kind: str,
        content: str,
    ) -> "MemoryEntry | None":
        """写入一条会话记忆。

        未接入记忆存储时**静默跳过**而不是报错 ——
        因为记忆是可选能力（不是每个 Agent 都需要），
        但**写入必须走白名单作用域**，否则隔离失效。
        """
        if self._memory is None:
            return None
        return self._memory.remember(
            scope=self._memory_scope(task),
            task_id=task.task_id,
            kind=kind,
            content=content,
            actor=self.agent_id,
        )

    def recall(
        self,
        task: "Task",
        *,
        kinds: Sequence[str] = (),
        limit: int = 50,
    ) -> list["MemoryEntry"]:
        """读取会话记忆（**不得跨策略携带**）。"""
        if self._memory is None:
            return []
        return self._memory.recall(
            scope=self._memory_scope(task),
            task_id=task.task_id,
            kinds=kinds,
            limit=limit,
            actor=self.agent_id,
        )

    def execute(self, task: Task) -> AgentResult:
        """执行任务（幂等）。"""
        if task.task_id in self._results:
            # 幂等：同一 task_id 返回同一 artifact_id，不重复计数
            return self._results[task.task_id]

        if task.budget > self._budget_limit:
            return AgentResult.failed(
                task,
                ReasonCode.BUDGET_EXCEEDED,
                f"预算 {task.budget} 超出上限 {self._budget_limit}",
            )

        spans: list[TraceSpan] = []
        try:
            artifact = self._run(task, spans)
        except QuantError as exc:
            result = AgentResult.failed(task, exc.reason_code, str(exc), spans)
            self._results[task.task_id] = result
            return result
        except EgressViolation as exc:
            # span 含策略内容 —— 必须显式化，不能退化成 internal_error
            result = AgentResult.failed(
                task, ReasonCode.WALLCROSSING_ATTEMPT, str(exc), spans
            )
            self._results[task.task_id] = result
            return result
        except Exception as exc:  # noqa: BLE001 —— 失败必须显式化
            result = AgentResult.failed(task, ReasonCode.INTERNAL_ERROR, str(exc), spans)
            self._results[task.task_id] = result
            return result

        result = AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            artifact=artifact,
            ok=True,
            spans=spans,
            degraded=bool(task.payload.get("degraded")),
            degradation_note=task.payload.get("degradation_note"),
        )
        self._results[task.task_id] = result
        return result

    # ------------------------------------------------------------------
    def _run(self, task: Task, spans: list[TraceSpan]) -> Artifact:
        """子类实现：真正的业务逻辑。"""
        raise NotImplementedError

    # ------------------------------------------------------------------
    def _span(
        self,
        tool: str,
        *,
        tokens: int = 0,
        latency_ms: float = 0.0,
        cost: float = 0.0,
        ok: bool = True,
        **detail: Any,
    ) -> TraceSpan:
        # span 明细不得含策略内容 —— trace 里含持仓片段等于主动出网
        # （PRD 12.4 零出网 / TA-12 选自托管的核心理由）。
        try:
            ObservabilityCollector.assert_span_detail_safe(detail)
        except ValueError as exc:
            raise EgressViolation(str(exc)) from exc
        span = TraceSpan(
            span_id=stable_id("span", {"tool": tool, "ts": time.time_ns()}, length=12),
            agent_id=self.agent_id,
            tool=tool,
            tokens=tokens,
            latency_ms=latency_ms,
            cost=cost,
            ok=ok,
            detail=detail,
        )
        return span

    def _record_span(self, spans: list[TraceSpan], span: TraceSpan) -> TraceSpan:
        spans.append(span)
        return span
