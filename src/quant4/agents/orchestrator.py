"""A0 · 编排 Agent（Orchestrator）。

对应 PRD 5.10：

- 职责：任务分解、依赖编排、预算分配、并发控制、**冲突裁决**；
- **关键约束**：编排层**不持有任何数据或交易凭证**；它只发任务，不放行动作。
  这是"权力分割"：**能调度的不能执行，能执行的不能调度**。

本模块以纯数据形式实现编排（把状态图作为一等数据结构暴露出来），
不引入外部编排框架依赖，便于审计与重放。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from ..common.hashing import stable_id
from ..domain.base import Artifact
from ..errors import ReasonCode, ValidationError
from .artifacts import (
    AttributionReport,
    BacktestReport,
    BudgetAllocation,
    ConflictResolution,
    TaskGraph,
)
from .base import BaseAgent, Task, TraceSpan
from .conflict_detection import (
    RESIDUAL_CONTRADICTION_THRESHOLD,
    build_contradiction_positions,
    detect_factor_contradiction,
)
from .conflict_resolution import (
    ConflictAdjudication,
    ConflictCase,
    ConflictPosition,
    ConflictRegistry,
    ResolutionOutcome,
    suggest_outcome,
)

__all__ = ["TaskNode", "Orchestrator"]


@dataclass
class TaskNode:
    """任务图节点。"""

    task_id: str
    agent_id: str
    payload: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    status: str = "pending"
    result_artifact_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "payload": dict(self.payload),
            "depends_on": list(self.depends_on),
            "status": self.status,
            "result_artifact_id": self.result_artifact_id,
        }


class Orchestrator(BaseAgent):
    """A0 编排 Agent。

    **不持有凭证**：构造参数里没有任何 token / secret；
    ``issue_action`` 只产生**动作请求**，交由 Harness 放行。
    """

    agent_id = "agent:A0"

    def __init__(
        self,
        *,
        budget_limit: int = 1000,
        agent_budgets: dict[str, int] | None = None,
        conflict_registry: ConflictRegistry | None = None,
    ) -> None:
        super().__init__(budget_limit=budget_limit)
        self._agent_budgets = dict(agent_budgets or {})
        self._nodes: dict[str, TaskNode] = {}
        self._conflicts: list[ConflictResolution] = []
        self._conflict_registry = conflict_registry or ConflictRegistry()

    # ------------------------------------------------------------------
    # 任务分解
    # ------------------------------------------------------------------
    def decompose(
        self,
        root_task_id: str,
        steps: Sequence[dict[str, Any]],
    ) -> TaskGraph:
        """把一个研究意图分解为任务图。"""
        nodes: list[TaskNode] = []
        for step in steps:
            node = TaskNode(
                task_id=step["task_id"],
                agent_id=step["agent_id"],
                payload=dict(step.get("payload", {})),
                depends_on=list(step.get("depends_on", [])),
            )
            self._nodes[node.task_id] = node
            nodes.append(node)
        return TaskGraph(
            tenant_id="system",
            root_task_id=root_task_id,
            nodes=[n.to_dict() for n in nodes],
            edges=[
                {"from": dep, "to": node.task_id}
                for node in nodes
                for dep in node.depends_on
            ],
        )

    @property
    def nodes(self) -> tuple[TaskNode, ...]:
        return tuple(self._nodes.values())

    def ready_nodes(self) -> list[TaskNode]:
        """返回依赖已满足的可执行节点（并发扇出的确定性顺序）。"""
        done = {n.task_id for n in self._nodes.values() if n.status == "done"}
        return [
            n
            for n in self._nodes.values()
            if n.status == "pending" and all(dep in done for dep in n.depends_on)
        ]

    # ------------------------------------------------------------------
    # 预算分配
    # ------------------------------------------------------------------
    def allocate_budget(self, researcher: str, tenant_id: str, total: int) -> BudgetAllocation:
        """按 Agent 拆分预算（人维度总额 → Agent 维度）。"""
        agents = sorted(self._agent_budgets)
        if not agents:
            return BudgetAllocation(tenant_id=tenant_id, allocations={researcher: total})
        per = total // len(agents)
        allocations = {a: per for a in agents}
        allocations[agents[-1]] += total - per * len(agents)
        return BudgetAllocation(tenant_id=tenant_id, allocations=allocations)

    # ------------------------------------------------------------------
    # 冲突裁决
    # ------------------------------------------------------------------
    def resolve_conflict(
        self,
        *,
        conflict_id: str,
        tenant_id: str,
        position_a: dict[str, Any],
        position_b: dict[str, Any],
        evidence_a: Sequence[str],
        evidence_b: Sequence[str],
        resolution: str,
    ) -> ConflictResolution:
        """记录冲突裁决 —— 双方证据必须显式保留，不允许"综合一下"。"""
        if not evidence_a or not evidence_b:
            raise ValueError("冲突裁决必须记录双方证据")
        conflict = ConflictResolution(
            tenant_id=tenant_id,
            conflict_id=conflict_id,
            position_a=dict(position_a),
            position_b=dict(position_b),
            resolution=resolution,
            evidence_a=list(evidence_a),
            evidence_b=list(evidence_b),
        )
        self._conflicts.append(conflict)
        return conflict

    @property
    def conflicts(self) -> tuple[ConflictResolution, ...]:
        return tuple(self._conflicts)

    # ------------------------------------------------------------------
    # 冲突裁决（PRD 5.10）
    # ------------------------------------------------------------------
    def detect_and_open_conflict(
        self,
        *,
        tenant_id: str,
        backtest: BacktestReport,
        attribution: AttributionReport,
        agent_backtest: str = "agent:A2",
        agent_attribution: str = "agent:A4",
        conflict_id: str | None = None,
        residual_threshold: float = RESIDUAL_CONTRADICTION_THRESHOLD,
    ) -> ConflictCase | None:
        """**运行时**检测矛盾并登记冲突。

        这是 PRD 5.10「A2 与 A4 结论矛盾时召集复议」的落地路径。

        ## 为什么必须走这一条

        旧实现只有 :meth:`open_conflict`（手工登记），
        而它**只在测试里被调用过** —— 运行时没有任何路径会
        发现"A2 与 A4 矛盾了"。

        手工登记 = 人已经知道了才会登记。
        PRD 要的是**系统自己发现矛盾并强制留痕**。

        ## 返回

        发现矛盾 → :class:`ConflictCase`（已登记）；
        无矛盾 → ``None``。

        **登记 ≠ 裁决** —— 裁决仍须显式调用
        :meth:`adjudicate_conflict`。
        """
        finding = detect_factor_contradiction(
            tenant_id=tenant_id,
            backtest=backtest,
            attribution=attribution,
            agent_backtest=agent_backtest,
            agent_attribution=agent_attribution,
            conflict_id=conflict_id,
            residual_threshold=residual_threshold,
        )
        if finding is None:
            return None
        position_a, position_b = build_contradiction_positions(
            finding,
            backtest=backtest,
            attribution=attribution,
        )
        return self.open_conflict(
            conflict_id=finding.conflict_id,
            tenant_id=finding.tenant_id,
            topic=finding.topic,
            position_a=position_a,
            position_b=position_b,
        )

    def open_conflict(
        self,
        *,
        conflict_id: str,
        tenant_id: str,
        topic: str,
        position_a: ConflictPosition,
        position_b: ConflictPosition,
    ) -> ConflictCase:
        """登记一个待裁决冲突。

        典型场景：**A2 与 A4 结论矛盾** ——
        A2 说"因子有效"，A4 说"收益全来自行业暴露"。

        登记时不做任何判断，只把双方的立场和证据固定下来。
        """
        if position_a.agent_id == position_b.agent_id:
            raise ValidationError(
                "冲突双方必须是不同 Agent（同一 Agent 的自相矛盾不是冲突）",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        case = ConflictCase(
            conflict_id=conflict_id,
            tenant_id=tenant_id,
            topic=topic,
            position_a=position_a,
            position_b=position_b,
        )
        self._conflict_registry.register(case)
        return case

    def adjudicate_conflict(
        self,
        *,
        conflict_id: str,
        outcome: ResolutionOutcome,
        reasoning: str,
        follow_up: str | None = None,
        escalated_to: str | None = None,
        winner_agent_id: str | None = None,
    ) -> ConflictAdjudication:
        """执行裁决并留下完整记录。

        裁决必须**显式**给出 —— 不做隐式判断。
        需要建议时用 :meth:`suggest_conflict_resolution`，
        但建议不等于裁决，裁决必须有人/流程签字。
        """
        adjudication = self._conflict_registry.adjudicate(
            conflict_id=conflict_id,
            outcome=outcome,
            reasoning=reasoning,
            follow_up=follow_up,
            escalated_to=escalated_to,
            winner_agent_id=winner_agent_id,
        )
        self._conflicts.append(
            ConflictResolution(
                tenant_id=adjudication.tenant_id,
                conflict_id=adjudication.conflict_id,
                position_a={
                    "outcome": adjudication.outcome.value,
                    "winner_agent_id": adjudication.winner_agent_id,
                    "reasoning": adjudication.reasoning,
                    "accepted_evidence": [
                        e.to_dict() for e in adjudication.accepted_evidence
                    ],
                    "rejected_evidence": [
                        e.to_dict() for e in adjudication.rejected_evidence
                    ],
                },
                position_b={"topic": conflict_id},
                resolution=adjudication.outcome.value,
                evidence_a=[
                    e.artifact_id for e in adjudication.accepted_evidence
                ],
                evidence_b=[
                    e.artifact_id for e in adjudication.rejected_evidence
                ],
            )
        )
        return adjudication

    def suggest_conflict_resolution(
        self, conflict_id: str
    ) -> tuple[ResolutionOutcome, str]:
        """给出**建议**裁决（不代替裁决）。

        存在的意义是：让"证据强弱"这件事有**确定性的**依据，
        而不是每次靠 LLM 临场感觉。
        """
        case = self._conflict_registry.get_case(conflict_id)
        return suggest_outcome(case)

    @property
    def conflict_registry(self) -> ConflictRegistry:
        return self._conflict_registry

    def conflict_completeness_rate(self) -> float:
        """冲突裁决记录完整率（PRD 5.10：100%）。"""
        return self._conflict_registry.completeness_rate()

    # ------------------------------------------------------------------
    # 只发任务，不放行动作
    # ------------------------------------------------------------------
    def issue_action(
        self,
        *,
        tenant_id: str,
        action_type: str,
        target: str,
        requester: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """生成**动作请求**（不含任何凭证，且必须经 Harness 放行）。"""
        return {
            "request_id": stable_id("req", {"action": action_type, "target": target}),
            "tenant_id": tenant_id,
            "action_type": action_type,
            "target": target,
            "requester": requester,
            "payload": dict(payload or {}),
            "requires_harness_approval": True,
            "contains_credentials": False,
        }

    # ------------------------------------------------------------------
    def _run(self, task: Task, spans: list[TraceSpan]) -> Artifact:
        raise NotImplementedError("编排 Agent 通过 decompose/allocate_budget 驱动，不直接产出工件")
