"""会话记忆的租户隔离（PRD 5.0 记忆契约）。

PRD 5.0 的一行：

    | 记忆 | 会话记忆按 ``tenant_id`` 隔离；**不得跨策略携带**；
            记忆读写在审计内 |

**为什么"按 tenant_id 隔离"还不够**

PRD 把这条拆成两半：**按租户隔离** + **不得跨策略携带**。
这是两个不同的维度：

- **租户隔离** —— 防止 A 租户看到 B 租户的记忆（这是安全边界）；
- **策略隔离** —— 防止**同一租户内**策略 X 的记忆渗进策略 Y
  （这是治理边界，PRD 18.6 第 10 条讲的正是"平台外研究占比"这类问题）。

只做租户隔离，会漏掉"策略 A 的记忆让策略 B 看起来更好"这种污染。
这类污染不会触发任何安全告警 —— 它只会让回测结果变好，
而**回测结果变好恰恰是研究系统最危险的失效方向**。

所以本模块的记忆键是**三维**的：``(tenant_id, strategy_id, session_id)``，
而且**读取时必须显式提供**这三个维度 —— 不提供就查不到，
不提供"全部记忆"这种操作。

**记忆读写必须在审计内** —— 本模块每次读写都产生一条
:class:`MemoryAuditEvent`，可回溯"哪次推理读到了什么"。

**为什么记忆需要配额**：记忆是**上下文污染**的载体。
如果没有上限，一个失败的因子研究会不断往记忆里塞试探结果，
下一个任务读进去就带着"这个方向好像不行"的暗示 ——
这就是**用记忆做 p-hacking**。所以本模块强制
**每次任务写入上限**与**总容量上限**。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from ..common.hashing import hash_obj, new_id, stable_id, utc_now
from ..errors import PrivilegeEscalation, ReasonCode, ValidationError

__all__ = [
    "MemoryEntry",
    "MemoryAuditEvent",
    "MemoryScope",
    "MemoryStore",
    "MEMORY_WRITE_LIMIT_PER_TASK",
    "MEMORY_CAPACITY_PER_SCOPE",
]


#: 单次任务最多写入的记忆条数 —— 防止"用记忆做 p-hacking"
MEMORY_WRITE_LIMIT_PER_TASK = 50

#: 单个作用域（租户+策略+会话）的记忆容量上限
MEMORY_CAPACITY_PER_SCOPE = 500


@dataclass(frozen=True)
class MemoryScope:
    """记忆作用域 —— 三维定位。

    **三维缺一不可**：

    - ``tenant_id``：安全边界（PRD 5.0 租户隔离）；
    - ``strategy_id``：治理边界（不得跨策略携带）；
    - ``session_id``：会话边界。
    """

    tenant_id: str
    strategy_id: str
    session_id: str

    def key(self) -> str:
        return stable_id("mscope", self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "strategy_id": self.strategy_id,
            "session_id": self.session_id,
        }


@dataclass(frozen=True)
class MemoryEntry:
    """一条记忆。"""

    memory_id: str
    scope: MemoryScope
    task_id: str
    kind: str
    content: str
    created_at: str = field(default_factory=lambda: utc_now().isoformat())
    #: 内容哈希 —— 审计对账用（不存明文，避免记忆成为泄密面）
    content_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "scope": self.scope.to_dict(),
            "task_id": self.task_id,
            "kind": self.kind,
            "content_hash": self.content_hash,
            "created_at": self.created_at,
            "content_preview": self.content[:80],
        }


@dataclass(frozen=True)
class MemoryAuditEvent:
    """记忆读写审计事件（PRD 5.0：记忆读写在审计内）。"""

    event_id: str
    action: str          # read / write / evict / deny
    scope: MemoryScope
    task_id: str
    actor: str
    memory_ids: tuple[str, ...]
    timestamp: str = field(default_factory=lambda: utc_now().isoformat())
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "action": self.action,
            "scope": self.scope.to_dict(),
            "task_id": self.task_id,
            "actor": self.actor,
            "memory_ids": list(self.memory_ids),
            "timestamp": self.timestamp,
            "reason": self.reason,
        }


class MemoryStore:
    """按租户 + 策略 + 会话隔离的记忆存储（PRD 5.0）。

    四条硬约束：

    1. **三维定位** —— 读取必须显式提供三个维度；
    2. **不得跨策略携带** —— 换个 ``strategy_id`` 就查不到；
    3. **读写在审计内** —— 每次操作产生审计事件；
    4. **有配额** —— 防止用记忆做 p-hacking。
    """

    def __init__(
        self,
        *,
        write_limit_per_task: int = MEMORY_WRITE_LIMIT_PER_TASK,
        capacity_per_scope: int = MEMORY_CAPACITY_PER_SCOPE,
    ) -> None:
        self._write_limit = write_limit_per_task
        self._capacity = capacity_per_scope
        self._entries: dict[str, list[MemoryEntry]] = {}
        self._audit: list[MemoryAuditEvent] = []

    # ------------------------------------------------------------------
    # 写
    # ------------------------------------------------------------------
    def remember(
        self,
        *,
        scope: MemoryScope,
        task_id: str,
        kind: str,
        content: str,
        actor: str = "agent",
    ) -> MemoryEntry:
        """写入一条记忆。"""
        bucket = self._entries.setdefault(scope.key(), [])
        task_writes = sum(
            1 for e in bucket if e.task_id == task_id
        )
        if task_writes >= self._write_limit:
            self._audit.append(MemoryAuditEvent(
                event_id=new_id("memevt"),
                action="deny",
                scope=scope,
                task_id=task_id,
                actor=actor,
                memory_ids=(),
                reason=f"单任务写入上限 {self._write_limit} 已达",
            ))
            raise ValidationError(
                f"单任务记忆写入数 {task_writes} 达上限 {self._write_limit}"
                "（防止用记忆做 p-hacking）",
                reason_code=ReasonCode.BUDGET_EXCEEDED,
                task_id=task_id,
                limit=self._write_limit,
            )
        if len(bucket) >= self._capacity:
            # 容量满 → 淘汰最早的（这是有界的遗忘，不是无限堆积）
            evicted = bucket.pop(0)
            self._audit.append(MemoryAuditEvent(
                event_id=new_id("memevt"),
                action="evict",
                scope=scope,
                task_id=task_id,
                actor=actor,
                memory_ids=(evicted.memory_id,),
                reason=f"作用域容量 {self._capacity} 已满，淘汰最早一条",
            ))

        entry = MemoryEntry(
            memory_id=stable_id("mem", {
                "scope": scope.to_dict(),
                "task_id": task_id,
                "kind": kind,
                "content": content,
            }),
            scope=scope,
            task_id=task_id,
            kind=kind,
            content=content,
            content_hash=hash_obj({"content": content}),
        )
        bucket.append(entry)
        self._audit.append(MemoryAuditEvent(
            event_id=new_id("memevt"),
            action="write",
            scope=scope,
            task_id=task_id,
            actor=actor,
            memory_ids=(entry.memory_id,),
        ))
        return entry

    # ------------------------------------------------------------------
    # 读
    # ------------------------------------------------------------------
    def recall(
        self,
        *,
        scope: MemoryScope,
        task_id: str = "",
        kinds: Sequence[str] = (),
        limit: int = 100,
        actor: str = "agent",
    ) -> list[MemoryEntry]:
        """读取记忆 —— **必须显式提供完整作用域**。

        不提供完整作用域就查不到 —— 这不是不便，
        而是**防止"顺手捞一下别的策略的记忆"**这种无意识越界。
        """
        bucket = self._entries.get(scope.key(), [])
        selected = [
            e for e in bucket
            if not kinds or e.kind in kinds
        ]
        selected = selected[-limit:] if limit > 0 else selected
        self._audit.append(MemoryAuditEvent(
            event_id=new_id("memevt"),
            action="read",
            scope=scope,
            task_id=task_id,
            actor=actor,
            memory_ids=tuple(e.memory_id for e in selected),
        ))
        return selected

    # ------------------------------------------------------------------
    # 越界检查
    # ------------------------------------------------------------------
    def assert_no_cross_strategy_leak(
        self, *, tenant_id: str, strategy_id: str, task_id: str
    ) -> None:
        """检查本次任务读到的记忆是否全部属于本策略。

        这是一个**主动探针** —— 在任务结束时跑一次，
        确认"这个策略的推理过程没有掺进别的策略的记忆"。
        """
        leaked: list[str] = []
        for event in self._audit:
            if event.task_id != task_id or event.action != "read":
                continue
            if event.scope.tenant_id != tenant_id:
                continue
            if event.scope.strategy_id != strategy_id:
                leaked.append(event.scope.strategy_id)
        if leaked:
            self._audit.append(MemoryAuditEvent(
                event_id=new_id("memevt"),
                action="deny",
                scope=MemoryScope(tenant_id, strategy_id, ""),
                task_id=task_id,
                actor="harness:memory",
                memory_ids=(),
                reason=f"跨策略记忆泄漏: {sorted(set(leaked))}",
            ))
            raise PrivilegeEscalation(
                f"跨策略记忆泄漏：读到其他策略 {sorted(set(leaked))} 的记忆"
                "（PRD 5.0：不得跨策略携带）",
                reason_code=ReasonCode.DOMAIN_ISOLATION_VIOLATION,
                task_id=task_id,
                leaked_strategies=sorted(set(leaked)),
            )

    def assert_tenant_isolation(self, *, tenant_id: str, task_id: str) -> None:
        """检查本次任务读到的记忆是否全部属于本租户。"""
        leaked: list[str] = []
        for event in self._audit:
            if event.task_id != task_id or event.action != "read":
                continue
            if event.scope.tenant_id != tenant_id:
                leaked.append(event.scope.tenant_id)
        if leaked:
            raise PrivilegeEscalation(
                f"跨租户记忆泄漏：读到租户 {sorted(set(leaked))} 的记忆"
                "（PRD 5.0：会话记忆按 tenant_id 隔离）",
                reason_code=ReasonCode.CROSS_TENANT_ACCESS,
                task_id=task_id,
                leaked_tenants=sorted(set(leaked)),
            )

    # ------------------------------------------------------------------
    # 审计
    # ------------------------------------------------------------------
    @property
    def audit_events(self) -> tuple[MemoryAuditEvent, ...]:
        return tuple(self._audit)

    def audit_report(self) -> dict[str, Any]:
        by_action: dict[str, int] = {}
        for e in self._audit:
            by_action[e.action] = by_action.get(e.action, 0) + 1
        return {
            "total_events": len(self._audit),
            "by_action": by_action,
            "scopes": len(self._entries),
            "total_entries": sum(len(v) for v in self._entries.values()),
            "write_limit_per_task": self._write_limit,
            "capacity_per_scope": self._capacity,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit": self.audit_report(),
            "entries": [
                e.to_dict()
                for bucket in self._entries.values()
                for e in bucket
            ],
        }
