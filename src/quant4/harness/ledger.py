"""H1 · 证据链账本（Evidence Ledger）。

对应 PRD 6.2：
- **Append-only**：不允许 update/delete，只能追加"修正事件"；
- **哈希链**：每条记录含 ``prev_hash``，改任一历史记录必被链发现；
- 覆盖全链：数据→假设→因子→回测→归因→审批→订单→成交→监控→下线；
- 账本独立存储，**Agent 无写权限**（只有 Harness 可写）。

设计要点
--------
1. 存储层用**追加式接口**暴露（``append`` / ``append_correction``），
   不提供任何 ``update`` / ``delete`` 方法 —— 结构性防止篡改。
2. 链校验用 :func:`verify_chain`，逐条重算 ``entry_hash`` 并比对 ``prev_hash``。
3. 血缘可回溯用 :meth:`EvidenceLedger.trace_lineage`，
   沿 ``evidence_refs`` 反向走到原始数据快照。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Sequence

from ..common.hashing import hash_obj, new_id, utc_now
from ..errors import HashMismatch, NotFoundError, ValidationError

__all__ = [
    "EventType",
    "Decision",
    "LedgerEntry",
    "EvidenceLedger",
    "GENESIS_HASH",
]

#: 链首的 prev_hash（无前驱）
GENESIS_HASH = "0" * 64


class EventType(str, Enum):
    """证据链事件类型（覆盖 PRD 6.2 全链）。"""

    DATA_SNAPSHOT = "data_snapshot"
    HYPOTHESIS_DRAFTED = "hypothesis_drafted"
    HYPOTHESIS_SIGNED = "hypothesis_signed"
    FACTOR_SPEC = "factor_spec"
    DEBATE_RECORD = "debate_record"
    BACKTEST_RUN = "backtest_run"
    TRIAL_REGISTERED = "trial_registered"
    GATE_DECISION = "gate_decision"
    ATTRIBUTION = "attribution"
    COMPLIANCE_EVIDENCE = "compliance_evidence"
    APPROVAL = "approval"
    ORDER_SPEC = "order_spec"
    EXECUTION = "execution"
    MONITOR_ALERT = "monitor_alert"
    RISK_ACTION = "risk_action"
    RETIREMENT = "retirement"
    CORRECTION = "correction"


class Decision(str, Enum):
    """决策字段（PRD 6.2）：通过 / 驳回 / 异常。"""

    PASS = "pass"
    REJECT = "reject"
    ANOMALY = "anomaly"
    INFO = "info"


@dataclass(frozen=True)
class LedgerEntry:
    """账本记录（不可变）。"""

    event_id: str
    event_type: EventType
    actor: str
    tenant_id: str
    artifact_id: str
    artifact_hash: str
    evidence_refs: tuple[str, ...]
    timestamp: str
    decision: Decision
    prev_hash: str
    entry_hash: str
    reason_code: str | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "actor": self.actor,
            "tenant_id": self.tenant_id,
            "artifact_id": self.artifact_id,
            "artifact_hash": self.artifact_hash,
            "evidence_refs": list(self.evidence_refs),
            "timestamp": self.timestamp,
            "decision": self.decision.value,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "reason_code": self.reason_code,
            "metadata": dict(self.metadata),
        }


class EvidenceLedger:
    """Append-only + 哈希链证据账本。"""

    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []
        self._index: dict[str, LedgerEntry] = {}

    # ------------------------------------------------------------------
    # 写入（只有 append，没有 update/delete）
    # ------------------------------------------------------------------
    def append(
        self,
        *,
        event_type: EventType,
        actor: str,
        tenant_id: str,
        artifact_id: str,
        artifact_hash: str,
        evidence_refs: Sequence[str] = (),
        decision: Decision = Decision.INFO,
        reason_code: str | None = None,
        metadata: dict | None = None,
        event_id: str | None = None,
        timestamp: str | None = None,
    ) -> LedgerEntry:
        """追加一条记录并返回。

        ``event_id`` / ``timestamp`` 可显式传入 —— 这是**同步复制**的必需品：
        副本必须与主副本逐字节一致（包括这两个字段），
        否则两边算出的 ``entry_hash`` 不同，RPO=0 的校验就失去意义。
        """
        if not actor:
            raise ValidationError("actor 不能为空", reason_code="invalid_argument")
        prev_hash = self._entries[-1].entry_hash if self._entries else GENESIS_HASH
        event_id = event_id or new_id("evt")
        timestamp = timestamp or utc_now().isoformat()
        body = {
            "event_id": event_id,
            "event_type": event_type.value,
            "actor": actor,
            "tenant_id": tenant_id,
            "artifact_id": artifact_id,
            "artifact_hash": artifact_hash,
            "evidence_refs": list(evidence_refs),
            "timestamp": timestamp,
            "decision": decision.value,
            "prev_hash": prev_hash,
            "reason_code": reason_code,
            "metadata": metadata or {},
        }
        entry_hash = hash_obj(body)
        entry = LedgerEntry(
            event_id=event_id,
            event_type=event_type,
            actor=actor,
            tenant_id=tenant_id,
            artifact_id=artifact_id,
            artifact_hash=artifact_hash,
            evidence_refs=tuple(evidence_refs),
            timestamp=timestamp,
            decision=decision,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            reason_code=reason_code,
            metadata=dict(metadata or {}),
        )
        self._entries.append(entry)
        self._index[event_id] = entry
        return entry

    def append_correction(
        self,
        *,
        target_event_id: str,
        actor: str,
        tenant_id: str,
        reason: str,
        metadata: dict | None = None,
    ) -> LedgerEntry:
        """追加一条**修正事件**指向被修正的记录。

        历史记录本身保持不变 —— PRD 6.2 硬要求①。
        """
        target = self._index.get(target_event_id)
        if target is None:
            raise NotFoundError(f"目标事件不存在: {target_event_id}")
        return self.append(
            event_type=EventType.CORRECTION,
            actor=actor,
            tenant_id=tenant_id,
            artifact_id=target.artifact_id,
            artifact_hash=target.artifact_hash,
            evidence_refs=[target.event_id],
            decision=Decision.INFO,
            reason_code="correction",
            metadata={"target_event_id": target_event_id, "reason": reason, **(metadata or {})},
        )

    # ------------------------------------------------------------------
    # 读取
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> tuple[LedgerEntry, ...]:
        return tuple(self._entries)

    def get(self, event_id: str) -> LedgerEntry:
        entry = self._index.get(event_id)
        if entry is None:
            raise NotFoundError(f"事件不存在: {event_id}")
        return entry

    def by_artifact(self, artifact_id: str) -> tuple[LedgerEntry, ...]:
        return tuple(e for e in self._entries if e.artifact_id == artifact_id)

    def by_tenant(self, tenant_id: str) -> tuple[LedgerEntry, ...]:
        return tuple(e for e in self._entries if e.tenant_id == tenant_id)

    def by_event_type(self, event_type: EventType) -> tuple[LedgerEntry, ...]:
        return tuple(e for e in self._entries if e.event_type == event_type)

    # ------------------------------------------------------------------
    # 校验与血缘
    # ------------------------------------------------------------------
    def verify_chain(self) -> bool:
        """校验整条哈希链。

        返回 ``True`` 表示未被篡改；``False`` 表示检测到篡改。
        """
        prev = GENESIS_HASH
        for entry in self._entries:
            if entry.prev_hash != prev:
                return False
            body = {
                "event_id": entry.event_id,
                "event_type": entry.event_type.value,
                "actor": entry.actor,
                "tenant_id": entry.tenant_id,
                "artifact_id": entry.artifact_id,
                "artifact_hash": entry.artifact_hash,
                "evidence_refs": list(entry.evidence_refs),
                "timestamp": entry.timestamp,
                "decision": entry.decision.value,
                "prev_hash": entry.prev_hash,
                "reason_code": entry.reason_code,
                "metadata": entry.metadata,
            }
            if hash_obj(body) != entry.entry_hash:
                return False
            prev = entry.entry_hash
        return True

    def assert_chain_valid(self) -> None:
        if not self.verify_chain():
            raise HashMismatch("证据链校验失败：检测到篡改", reason_code="hash_mismatch")

    def trace_lineage(self, artifact_id: str) -> list[str]:
        """反向血缘：从工件回溯到原始数据快照。

        返回从上游到下游的 ``artifact_id`` 序列。
        找不到任何上游时返回空列表（调用方按业务判定）。
        """
        # event_id → 该事件涉及的 artifact_id
        artifact_of_event: dict[str, str] = {}
        for entry in self._entries:
            artifact_of_event[entry.event_id] = entry.artifact_id

        chain: list[str] = []
        seen: set[str] = set()
        stack = [artifact_id]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            chain.append(current)
            for entry in self.by_artifact(current):
                if entry.event_type == EventType.CORRECTION:
                    continue
                for ref in entry.evidence_refs:
                    upstream_artifact = artifact_of_event.get(ref)
                    if upstream_artifact is not None and upstream_artifact not in seen:
                        stack.append(upstream_artifact)
        chain.reverse()
        return chain

    def find_snapshot_ids(self, artifact_id: str) -> list[str]:
        """沿血缘找出链上出现过的 data_snapshot 工件 ID。"""
        lineage = self.trace_lineage(artifact_id)
        snapshots: list[str] = []
        for aid in lineage:
            for entry in self.by_artifact(aid):
                if entry.event_type == EventType.DATA_SNAPSHOT:
                    snapshots.append(aid)
        # 去重保序
        return list(dict.fromkeys(snapshots))

    def export(self) -> list[dict]:
        return [e.to_dict() for e in self._entries]

    @classmethod
    def from_entries(cls, entries: Iterable[LedgerEntry]) -> "EvidenceLedger":
        ledger = cls()
        for entry in entries:
            ledger._entries.append(entry)
            ledger._index[entry.event_id] = entry
        return ledger
