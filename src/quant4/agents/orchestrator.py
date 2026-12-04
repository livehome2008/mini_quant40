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
from .artifacts import BudgetAllocation, ConflictResolution, TaskGraph
from .base import BaseAgent, Task, TraceSpan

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
    ) -> None:
        super().__init__(budget_limit=budget_limit)
        self._agent_budgets = dict(agent_budgets or {})
        self._nodes: dict[str, TaskNode] = {}
        self._conflicts: list[ConflictResolution] = []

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
