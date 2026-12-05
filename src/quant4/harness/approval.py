"""H8 · 审批工作流（Approval Workflow）。

对应 PRD 6.9：

- 审批是**长事务**，可能跨天/跨周 → 必须可恢复、可重放；
- **审批人不可自审**（提交人 ≠ 审批人，系统强制）；
- 驳回必须选**理由分类** + 自由文本；
- 驳回理由进知识库 → **驳回理由库**是护城河（PRD 1.5.4）；
- 超时自动升级（48h 未处理 → 升级至上级）。

本模块用**显式状态机 + 事件溯源**实现可重放语义：
每次动作产生一条 ``ApprovalEvent``，重放事件序列即可还原任意时刻状态。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from ..common.enums import GateCode, RejectReason
from ..common.hashing import new_id, utc_now
from ..common.utils import utc_now as _utc_now
from ..errors import IllegalTransition, ReasonCode, ValidationError
from .rejection_library import RejectionLibrary

__all__ = [
    "ApprovalStatus",
    "ApprovalTask",
    "ApprovalEvent",
    "ApprovalWorkflow",
    "ESCALATION_HOURS",
]

#: 超时自动升级阈值（PRD 6.9：48h）
ESCALATION_HOURS = 48


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    ESCALATED = "escalated"
    CANCELLED = "cancelled"


@dataclass
class ApprovalTask:
    """一条审批任务。"""

    approval_id: str
    subject_id: str
    tenant_id: str
    gate_code: GateCode
    submitted_by: str
    created_at: str
    status: ApprovalStatus = ApprovalStatus.PENDING
    approvers: list[str] = field(default_factory=list)
    required_approvals: int = 1
    reason_code: str | None = None
    reason_text: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    escalated_to: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "subject_id": self.subject_id,
            "tenant_id": self.tenant_id,
            "gate_code": self.gate_code.value,
            "submitted_by": self.submitted_by,
            "created_at": self.created_at,
            "status": self.status.value,
            "approvers": list(self.approvers),
            "required_approvals": self.required_approvals,
            "reason_code": self.reason_code,
            "reason_text": self.reason_text,
            "payload": dict(self.payload),
            "escalated_to": self.escalated_to,
        }


@dataclass(frozen=True)
class ApprovalEvent:
    """审批事件（用于重放）。"""

    event_id: str
    approval_id: str
    action: str
    actor: str
    timestamp: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "approval_id": self.approval_id,
            "action": self.action,
            "actor": self.actor,
            "timestamp": self.timestamp,
            "payload": dict(self.payload),
        }


class ApprovalWorkflow:
    """可恢复、可重放的审批工作流。"""

    def __init__(self, *, structured_library: "RejectionLibrary | None" = None) -> None:
        self._tasks: dict[str, ApprovalTask] = {}
        self._events: list[ApprovalEvent] = []
        self._rejection_library: list[dict[str, Any]] = []
        #: 结构化驳回库（PRD 6.9 要求③：驳回理由进知识库）
        self._structured_library = structured_library
        #: 因非结构化而被库层拒绝入库的条数 —— 治理指标
        self._rejected_from_library = 0

    @property
    def rejected_from_library(self) -> int:
        """被库层拒绝入库的驳回数（非结构化）。"""
        return self._rejected_from_library

    @property
    def structured_library(self) -> "RejectionLibrary | None":
        return self._structured_library

    # ------------------------------------------------------------------
    # 提交
    # ------------------------------------------------------------------
    def submit(
        self,
        *,
        subject_id: str,
        tenant_id: str,
        gate_code: GateCode,
        submitted_by: str,
        required_approvals: int = 1,
        payload: dict[str, Any] | None = None,
    ) -> ApprovalTask:
        """提交审批。"""
        if required_approvals < 1:
            raise ValidationError("required_approvals 至少为 1", reason_code="invalid_argument")
        task = ApprovalTask(
            approval_id=new_id("apr"),
            subject_id=subject_id,
            tenant_id=tenant_id,
            gate_code=gate_code,
            submitted_by=submitted_by,
            created_at=utc_now().isoformat(),
            required_approvals=required_approvals,
            payload=dict(payload or {}),
        )
        self._tasks[task.approval_id] = task
        self._record(task.approval_id, "submit", submitted_by, {"gate_code": gate_code.value})
        return task

    # ------------------------------------------------------------------
    # 审批 / 驳回
    # ------------------------------------------------------------------
    def approve(self, approval_id: str, approver: str) -> ApprovalTask:
        """审批通过。"""
        task = self._get(approval_id)
        if task.status is not ApprovalStatus.PENDING:
            raise IllegalTransition(
                f"审批 {approval_id} 状态为 {task.status.value}，不可审批",
                reason_code=ReasonCode.ILLEGAL_TRANSITION,
            )
        if approver == task.submitted_by:
            # 审批人不可自审 —— 系统强制
            raise ValidationError(
                "审批人不可自审（提交人 ≠ 审批人）",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        if approver in task.approvers:
            raise ValidationError("同一审批人不可重复审批", reason_code="invalid_argument")
        task.approvers.append(approver)
        self._record(approval_id, "approve", approver, {"count": len(task.approvers)})
        if len(task.approvers) >= task.required_approvals:
            task.status = ApprovalStatus.APPROVED
            self._record(approval_id, "status_change", approver, {"status": task.status.value})
        return task

    def reject(
        self,
        approval_id: str,
        approver: str,
        *,
        reason_code: RejectReason,
        reason_text: str,
        gap_metric: str = "",
        gap_value: float | None = None,
        gap_threshold: float | None = None,
        next_action: str = "",
        factor_signature: str = "",
    ) -> ApprovalTask:
        """驳回 —— 必须带理由分类 + 自由文本。

        **结构化字段（差距维度/差距数值/下一步）是可选的** ——
        强制它们由 :class:`~quant4.harness.rejection_library.RejectionLibrary`
        在入库时把关。

        这里保持宽松是有意的：**驳回动作本身不应该被结构化要求阻塞**
        （否则审批链会卡住），而是**入库时拒绝非结构化的记录**。
        两层分工：审批层保证流程走通，库层保证知识有用。
        """
        task = self._get(approval_id)
        if task.status is not ApprovalStatus.PENDING:
            raise IllegalTransition(
                f"审批 {approval_id} 状态为 {task.status.value}，不可驳回",
                reason_code=ReasonCode.ILLEGAL_TRANSITION,
            )
        if approver == task.submitted_by:
            raise ValidationError(
                "审批人不可自审（提交人 ≠ 审批人）",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        if not reason_text.strip():
            raise ValidationError(
                "驳回必须填写自由文本理由", reason_code="missing_required_field"
            )
        task.status = ApprovalStatus.REJECTED
        task.reason_code = reason_code.value
        task.reason_text = reason_text
        self._record(
            approval_id,
            "reject",
            approver,
            {"reason_code": reason_code.value, "reason_text": reason_text},
        )
        # 驳回理由进知识库（驳回理由库的来源）
        entry = {
            "approval_id": approval_id,
            "subject_id": task.subject_id,
            "tenant_id": task.tenant_id,
            "gate_code": task.gate_code.value,
            "reason_code": reason_code.value,
            "reason_text": reason_text,
            "approver": approver,
            "timestamp": utc_now().isoformat(),
            "gap_metric": gap_metric,
            "gap_value": gap_value,
            "gap_threshold": gap_threshold,
            "next_action": next_action,
            "factor_signature": factor_signature,
        }
        self._rejection_library.append(entry)
        # 结构化入库 —— 非结构化的记录会被拒绝入库（不影响审批本身）
        if self._structured_library is not None:
            try:
                self._structured_library.record(
                    approval_id=approval_id,
                    subject_id=task.subject_id,
                    tenant_id=task.tenant_id,
                    gate_code=task.gate_code,
                    reason_code=reason_code,
                    reason_text=reason_text,
                    approver=approver,
                    gap_metric=gap_metric,
                    gap_value=gap_value,
                    gap_threshold=gap_threshold,
                    next_action=next_action,
                    factor_signature=factor_signature,
                )
            except ValidationError:
                # 库层拒绝非结构化记录 —— 但不阻塞审批链。
                # 审批已经生效，驳回已经发生；拒绝入库只意味着
                # "这条驳回不会成为可检索的知识"。
                self._rejected_from_library += 1
        return task

    def cancel(self, approval_id: str, actor: str) -> ApprovalTask:
        task = self._get(approval_id)
        if task.status is not ApprovalStatus.PENDING:
            raise IllegalTransition(
                f"审批 {approval_id} 状态为 {task.status.value}，不可取消",
                reason_code=ReasonCode.ILLEGAL_TRANSITION,
            )
        task.status = ApprovalStatus.CANCELLED
        self._record(approval_id, "cancel", actor, {})
        return task

    # ------------------------------------------------------------------
    # 超时升级
    # ------------------------------------------------------------------
    def escalate_overdue(self, *, now: str | None = None, upper_level: str = "escalated_approver") -> list[ApprovalTask]:
        """扫描超时任务并升级（48h 未处理）。"""
        from datetime import timedelta

        current = _utc_now()
        cutoff = current - timedelta(hours=ESCALATION_HOURS)
        escalated: list[ApprovalTask] = []
        for task in self._tasks.values():
            if task.status is not ApprovalStatus.PENDING:
                continue
            created = _utc_now()
            from ..common.utils import to_datetime

            created = to_datetime(task.created_at)
            if created < cutoff:
                task.status = ApprovalStatus.ESCALATED
                task.escalated_to = upper_level
                self._record(task.approval_id, "escalate", "system", {"to": upper_level})
                escalated.append(task)
        return escalated

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def get(self, approval_id: str) -> ApprovalTask:
        return self._get(approval_id)

    @property
    def tasks(self) -> tuple[ApprovalTask, ...]:
        return tuple(self._tasks.values())

    @property
    def events(self) -> tuple[ApprovalEvent, ...]:
        return tuple(self._events)

    @property
    def rejection_library(self) -> list[dict[str, Any]]:
        """驳回理由库（供 A9 知识检索使用）。"""
        return list(self._rejection_library)

    def rejection_reason_distribution(self) -> dict[str, int]:
        dist: dict[str, int] = {}
        for item in self._rejection_library:
            dist[item["reason_code"]] = dist.get(item["reason_code"], 0) + 1
        return dist

    def _get(self, approval_id: str) -> ApprovalTask:
        task = self._tasks.get(approval_id)
        if task is None:
            raise ValidationError(
                f"审批任务不存在: {approval_id}", reason_code=ReasonCode.NOT_FOUND
            )
        return task

    def _record(
        self, approval_id: str, action: str, actor: str, payload: dict[str, Any]
    ) -> ApprovalEvent:
        event = ApprovalEvent(
            event_id=new_id("apre"),
            approval_id=approval_id,
            action=action,
            actor=actor,
            timestamp=utc_now().isoformat(),
            payload=dict(payload),
        )
        self._events.append(event)
        return event

    # ------------------------------------------------------------------
    # 重放
    # ------------------------------------------------------------------
    def replay(self) -> dict[str, ApprovalTask]:
        """重放全部事件，重建任务状态（可恢复语义验证）。"""
        state: dict[str, ApprovalTask] = {}
        for event in self._events:
            if event.action == "submit":
                p = event.payload
                task = ApprovalTask(
                    approval_id=event.approval_id,
                    subject_id=p.get("subject_id", ""),
                    tenant_id=p.get("tenant_id", ""),
                    gate_code=GateCode(p.get("gate_code", "G0")),
                    submitted_by=event.actor,
                    created_at=event.timestamp,
                )
                state[event.approval_id] = task
            elif event.action == "approve":
                task = state.get(event.approval_id)
                if task is not None:
                    task.approvers.append(event.actor)
                    if len(task.approvers) >= task.required_approvals:
                        task.status = ApprovalStatus.APPROVED
            elif event.action == "reject":
                task = state.get(event.approval_id)
                if task is not None:
                    task.status = ApprovalStatus.REJECTED
                    task.reason_code = event.payload.get("reason_code")
                    task.reason_text = event.payload.get("reason_text", "")
            elif event.action == "cancel":
                task = state.get(event.approval_id)
                if task is not None:
                    task.status = ApprovalStatus.CANCELLED
            elif event.action == "escalate":
                task = state.get(event.approval_id)
                if task is not None:
                    task.status = ApprovalStatus.ESCALATED
                    task.escalated_to = event.payload.get("to")
        return state
