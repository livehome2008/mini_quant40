"""离线资源池与优先级调度（PRD 6.10 / 12.2）。

对应 PRD 6.10 的离线任务一行：

    "离线任务：独立资源池，优先级 在线 > 增量 > 全量；**离线不得抢占在线卡**
     （学能源/药企的『离线抢卡』教训）"

以及验收口径：

    "在线任务被离线阻塞时长 ≤ 5 min/日"

**为什么这条值得单独一个模块**：

"离线不得抢占在线卡"是一条**物理约束**，不能靠提示词、不能靠 Agent 自觉、
也不能只在调度器里加个 if。它必须由**资源池的结构**保证 ——
在线池与离线池是**物理分离**的账户/配额/调度队列，
离线任务根本没有能力去碰在线的卡。

本模块的三层设计：

1. **物理隔离**（``ResourcePool``）：两个池子各有独立的容量与配额，
   离线任务向离线池申请资源，**申请在线池资源会被直接拒绝**。
2. **优先级队列**（``PriorityQueue``）：``ONLINE > INCREMENTAL > BULK``，
   同一池内严格按优先级出队。
3. **阻塞时长计量**（``BlockingLedger``）：记录在线任务被离线阻塞的时长，
   超过 **5 min/日** 立即告警 —— 因为这直接说明隔离没做到位。

一个关键设计：**离线任务被拒绝时不能"降级偷偷跑在线池"**。
那样隔离就白做了，而且没有任何告警。所以
:meth:`ResourcePool.acquire` 对越池申请是**硬拒绝 + 审计事件**。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable, Sequence

from ..common.hashing import new_id, utc_now
from ..errors import ReasonCode, ValidationError

__all__ = [
    "TaskPriority",
    "PoolKind",
    "ResourceRequest",
    "ResourceGrant",
    "ResourcePool",
    "PriorityQueue",
    "BlockingLedger",
    "ResourceScheduler",
    "ONLINE_BLOCKING_BUDGET_SECONDS",
]


#: 在线任务被离线阻塞的日预算（PRD 6.10 验收：<= 5 min/日）
ONLINE_BLOCKING_BUDGET_SECONDS = 300.0


class TaskPriority(str, Enum):
    """任务优先级（PRD 6.10：在线 > 增量 > 全量）。

    数值越小优先级越高。
    """

    ONLINE = "online"
    INCREMENTAL = "incremental"
    BULK = "bulk"

    @property
    def rank(self) -> int:
        return _PRIORITY_RANK[self]


_PRIORITY_RANK: dict[TaskPriority, int] = {
    TaskPriority.ONLINE: 0,
    TaskPriority.INCREMENTAL: 1,
    TaskPriority.BULK: 2,
}


class PoolKind(str, Enum):
    """资源池种类。"""

    ONLINE = "online"
    OFFLINE = "offline"


@dataclass(frozen=True)
class ResourceRequest:
    """一次资源申请。"""

    task_id: str
    priority: TaskPriority
    #: 申请的资源量（如核时 / 卡时）
    units: int = 1
    tenant_id: str = ""
    #: 预估运行时长（秒）—— 用于阻塞时长计量
    estimated_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "priority": self.priority.value,
            "units": self.units,
            "tenant_id": self.tenant_id,
            "estimated_seconds": self.estimated_seconds,
        }


@dataclass(frozen=True)
class ResourceGrant:
    """资源授予（用后即焚的一次性授权）。"""

    grant_id: str
    task_id: str
    pool: PoolKind
    units: int
    granted_at: str
    expires_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "grant_id": self.grant_id,
            "task_id": self.task_id,
            "pool": self.pool.value,
            "units": self.units,
            "granted_at": self.granted_at,
            "expires_at": self.expires_at,
        }


@dataclass
class BlockingLedger:
    """在线任务被离线阻塞的时长台账（PRD 6.10 验收 <= 5 min/日）。

    **按日计量** —— 验收口径是"每天 5 分钟"，不是"平均每天"，
    也不是"总共 5 分钟"。
    """

    #: 日预算（秒）
    budget_seconds: float = ONLINE_BLOCKING_BUDGET_SECONDS
    #: 日期 → 已阻塞秒数
    by_day: dict[str, float] = field(default_factory=dict)
    #: 阻塞事件明细
    events: list[dict[str, Any]] = field(default_factory=list)

    def record(self, *, seconds: float, task_id: str, day: str = "") -> None:
        d = day or utc_now().strftime("%Y-%m-%d")
        self.by_day[d] = self.by_day.get(d, 0.0) + max(0.0, seconds)
        self.events.append({
            "task_id": task_id,
            "seconds": seconds,
            "day": d,
            "timestamp": utc_now().isoformat(),
        })

    def blocked_seconds(self, day: str = "") -> float:
        d = day or utc_now().strftime("%Y-%m-%d")
        return self.by_day.get(d, 0.0)

    def remaining(self, day: str = "") -> float:
        return max(0.0, self.budget_seconds - self.blocked_seconds(day))

    def is_exceeded(self, day: str = "") -> bool:
        return self.blocked_seconds(day) > self.budget_seconds

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget_seconds": self.budget_seconds,
            "by_day": dict(self.by_day),
            "total_events": len(self.events),
        }


class ResourcePool:
    """一个物理隔离的资源池。

    **隔离的实现方式**：每个池有独立的容量与配额，
    且 :meth:`acquire` 会校验"申请的任务优先级是否属于本池"。

    - 在线池：只服务 ``ONLINE``
    - 离线池：服务 ``INCREMENTAL`` 与 ``BULK``

    这样离线任务**没有能力**去申请在线资源 —— 不是"不该"，是"申请不到"。
    """

    def __init__(
        self,
        kind: PoolKind,
        *,
        capacity: int,
        allowed_priorities: Sequence[TaskPriority] | None = None,
        grant_ttl_seconds: int = 3600,
    ) -> None:
        if capacity <= 0:
            raise ValidationError(
                "capacity 必须为正", reason_code=ReasonCode.INVALID_ARGUMENT
            )
        self.kind = kind
        self._capacity = capacity
        self._used = 0
        self._grant_ttl_seconds = grant_ttl_seconds
        if allowed_priorities is None:
            allowed_priorities = (
                [TaskPriority.ONLINE]
                if kind is PoolKind.ONLINE
                else [TaskPriority.INCREMENTAL, TaskPriority.BULK]
            )
        self._allowed = tuple(allowed_priorities)
        self._grants: dict[str, ResourceGrant] = {}
        self._violations: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def used(self) -> int:
        return self._used

    @property
    def available(self) -> int:
        return max(0, self._capacity - self._used)

    @property
    def allowed_priorities(self) -> tuple[TaskPriority, ...]:
        return self._allowed

    # ------------------------------------------------------------------
    def accepts(self, priority: TaskPriority) -> bool:
        return priority in self._allowed

    def acquire(self, request: ResourceRequest) -> ResourceGrant:
        """申请资源。

        **跨池申请直接拒绝并记审计** —— 不能"降级偷偷跑别的池"，
        那等于隔离没做，而且没有任何告警。
        """
        if not self.accepts(request.priority):
            self._violations.append({
                "kind": "cross_pool_acquire_rejected",
                "pool": self.kind.value,
                "requested_priority": request.priority.value,
                "task_id": request.task_id,
                "timestamp": utc_now().isoformat(),
            })
            raise ValidationError(
                f"{self.kind.value} 池不服务 {request.priority.value} 优先级任务"
                "（离线不得抢占在线资源 —— PRD 6.10）",
                reason_code=ReasonCode.DOMAIN_ISOLATION_VIOLATION,
                pool=self.kind.value,
                priority=request.priority.value,
                task_id=request.task_id,
            )
        if request.units > self.available:
            raise ValidationError(
                f"{self.kind.value} 池容量不足："
                f"可用 {self.available} < 申请 {request.units}",
                reason_code=ReasonCode.INSUFFICIENT_CAPACITY,
                pool=self.kind.value,
                available=self.available,
                requested=request.units,
            )
        grant = ResourceGrant(
            grant_id=new_id("rgt"),
            task_id=request.task_id,
            pool=self.kind,
            units=request.units,
            granted_at=utc_now().isoformat(),
            expires_at=utc_now().isoformat(),
        )
        self._used += request.units
        self._grants[grant.grant_id] = grant
        return grant

    def release(self, grant: ResourceGrant, *, units: int | None = None) -> None:
        """释放资源。"""
        released = units if units is not None else grant.units
        self._used = max(0, self._used - released)
        self._grants.pop(grant.grant_id, None)

    @property
    def violations(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._violations)


class PriorityQueue:
    """严格优先级队列（同优先级 FIFO）。

    **在线 > 增量 > 全量** —— 队列出队时永远先出高优先级。
    """

    def __init__(self) -> None:
        self._items: list[ResourceRequest] = []

    def push(self, request: ResourceRequest) -> None:
        self._items.append(request)
        self._reorder()

    def _reorder(self) -> None:
        # 稳定排序：优先级升序，同优先级保持插入顺序
        self._items.sort(key=lambda r: r.priority.rank)

    def pop(self) -> ResourceRequest | None:
        if not self._items:
            return None
        self._reorder()
        return self._items.pop(0)

    def peek(self) -> ResourceRequest | None:
        self._reorder()
        return self._items[0] if self._items else None

    def __len__(self) -> int:
        return len(self._items)

    @property
    def pending(self) -> tuple[ResourceRequest, ...]:
        self._reorder()
        return tuple(self._items)


class ResourceScheduler:
    """资源调度器（PRD 6.10 / 12.2）。

    职责：
    1. 把请求路由到正确的物理池（在线 → 在线池；增量/全量 → 离线池）；
    2. 队列内按优先级出队；
    3. 计量在线任务被阻塞的时长，**超 5 min/日立即告警**。
    """

    def __init__(
        self,
        *,
        online_capacity: int = 8,
        offline_capacity: int = 64,
        blocking_budget_seconds: float = ONLINE_BLOCKING_BUDGET_SECONDS,
    ) -> None:
        self.online_pool = ResourcePool(PoolKind.ONLINE, capacity=online_capacity)
        self.offline_pool = ResourcePool(PoolKind.OFFLINE, capacity=offline_capacity)
        self._queue = PriorityQueue()
        self._blocking = BlockingLedger(budget_seconds=blocking_budget_seconds)
        self._alerts: list[str] = []
        self._offline_wait_seconds: dict[str, float] = {}

    # ------------------------------------------------------------------
    def pool_for(self, priority: TaskPriority) -> ResourcePool:
        """优先级 → 物理池。"""
        if priority is TaskPriority.ONLINE:
            return self.online_pool
        return self.offline_pool

    # ------------------------------------------------------------------
    def submit(self, request: ResourceRequest) -> ResourceGrant:
        """提交任务并尝试立即取得资源。

        在线池满时任务进入队列等待 —— 此时**离线任务仍在离线池跑**，
        这就是"离线不得抢占在线卡"的物理体现。
        """
        pool = self.pool_for(request.priority)
        try:
            grant = pool.acquire(request)
        except ValidationError as exc:
            if exc.reason_code is not ReasonCode.INSUFFICIENT_CAPACITY:
                raise
            # 容量不足 → 排队（**不跨池**，这是隔离的关键）
            self._queue.push(request)
            self._record_blocking(request)
            raise
        self._offline_wait_seconds.pop(request.task_id, None)
        return grant

    def _record_blocking(self, request: ResourceRequest) -> None:
        """记录一次"因容量不足而等待"。

        注意：这里计量的是**在线任务等待**。
        PRD 的验收口径是"在线任务被离线阻塞时长"，
        也就是离线任务**占了在线资源**导致的阻塞 ——
        在物理隔离下这种情况**根本不该发生**，所以本方法同时是
        一道自检：如果这里被触发，说明隔离被绕过了。
        """
        if request.priority is not TaskPriority.ONLINE:
            # 离线任务排队不算"在线被阻塞"
            return
        waited = self._offline_wait_seconds.get(request.task_id, 0.0)
        self._blocking.record(seconds=waited, task_id=request.task_id)
        if self._blocking.is_exceeded():
            self._alerts.append(
                f"在线任务被阻塞时长 {self._blocking.blocked_seconds():.0f}s "
                f"已超日预算 {self._blocking.budget_seconds:.0f}s"
                "（离线不得抢占在线资源 —— PRD 6.10）"
            )

    def complete(self, grant: ResourceGrant) -> None:
        """任务完成，释放资源。"""
        self.pool_for(
            TaskPriority.ONLINE if grant.pool is PoolKind.ONLINE
            else TaskPriority.BULK
        ).release(grant)

    # ------------------------------------------------------------------
    def drain(self) -> list[ResourceGrant]:
        """从队列取出可执行的任务（按优先级）。

        返回实际授予的资源列表。
        """
        granted: list[ResourceGrant] = []
        while True:
            request = self._queue.peek()
            if request is None:
                break
            pool = self.pool_for(request.priority)
            try:
                grant = pool.acquire(request)
            except ValidationError:
                # 队首都拿不到 → 后面更低优先级的也拿不到
                break
            self._queue.pop()
            granted.append(grant)
        return granted

    # ------------------------------------------------------------------
    @property
    def blocking(self) -> BlockingLedger:
        return self._blocking

    @property
    def alerts(self) -> tuple[str, ...]:
        return tuple(self._alerts)

    @property
    def queue(self) -> PriorityQueue:
        return self._queue

    def to_dict(self) -> dict[str, Any]:
        return {
            "online_pool": {
                "capacity": self.online_pool.capacity,
                "used": self.online_pool.used,
                "available": self.online_pool.available,
            },
            "offline_pool": {
                "capacity": self.offline_pool.capacity,
                "used": self.offline_pool.used,
                "available": self.offline_pool.available,
            },
            "queue_depth": len(self._queue),
            "blocking": self._blocking.to_dict(),
            "alerts": list(self._alerts),
            "violations": [
                *self.online_pool.violations,
                *self.offline_pool.violations,
            ],
        }
