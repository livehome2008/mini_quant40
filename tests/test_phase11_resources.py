"""PRD 6.10 / 12.2 离线资源池与优先级调度测试。

核心断言：**离线不得抢占在线资源** —— 这是物理约束，不是提示词。
"""

from __future__ import annotations

import pytest

from quant4.errors import ReasonCode, ValidationError
from quant4.harness.resources import (
    ONLINE_BLOCKING_BUDGET_SECONDS,
    BlockingLedger,
    PoolKind,
    PriorityQueue,
    ResourcePool,
    ResourceRequest,
    ResourceScheduler,
    TaskPriority,
)


class TestPhysicalIsolation:
    def test_online_pool_only_serves_online(self) -> None:
        pool = ResourcePool(PoolKind.ONLINE, capacity=4)
        assert pool.accepts(TaskPriority.ONLINE)
        assert not pool.accepts(TaskPriority.INCREMENTAL)
        assert not pool.accepts(TaskPriority.BULK)

    def test_offline_pool_serves_incremental_and_bulk(self) -> None:
        pool = ResourcePool(PoolKind.OFFLINE, capacity=4)
        assert pool.accepts(TaskPriority.INCREMENTAL)
        assert pool.accepts(TaskPriority.BULK)
        assert not pool.accepts(TaskPriority.ONLINE)

    def test_offline_task_cannot_acquire_online_pool(self) -> None:
        """离线任务申请在线资源必须被拒 —— 不是'不该'，是'申请不到'。"""
        pool = ResourcePool(PoolKind.ONLINE, capacity=4)
        with pytest.raises(ValidationError) as exc:
            pool.acquire(
                ResourceRequest(task_id="off1", priority=TaskPriority.BULK, units=1)
            )
        assert exc.value.reason_code is ReasonCode.DOMAIN_ISOLATION_VIOLATION

    def test_cross_pool_attempt_is_recorded(self) -> None:
        """越池申请必须留痕 —— 否则事后查不到。"""
        pool = ResourcePool(PoolKind.ONLINE, capacity=4)
        with pytest.raises(ValidationError):
            pool.acquire(
                ResourceRequest(task_id="off1", priority=TaskPriority.BULK, units=1)
            )
        assert len(pool.violations) == 1
        assert pool.violations[0]["kind"] == "cross_pool_acquire_rejected"

    def test_pools_have_independent_capacity(self) -> None:
        scheduler = ResourceScheduler(online_capacity=1, offline_capacity=10)
        scheduler.submit(
            ResourceRequest(task_id="on1", priority=TaskPriority.ONLINE, units=1)
        )
        # 在线池满 → 离线池仍可用
        assert scheduler.online_pool.available == 0
        assert scheduler.offline_pool.available == 10
        grant = scheduler.submit(
            ResourceRequest(task_id="off1", priority=TaskPriority.BULK, units=5)
        )
        assert grant.pool is PoolKind.OFFLINE

    def test_offline_capacity_does_not_consume_online(self) -> None:
        scheduler = ResourceScheduler(online_capacity=2, offline_capacity=10)
        scheduler.submit(
            ResourceRequest(task_id="off1", priority=TaskPriority.BULK, units=10)
        )
        assert scheduler.online_pool.used == 0
        assert scheduler.offline_pool.used == 10


class TestPriorityOrder:
    def test_priority_rank_ordering(self) -> None:
        assert TaskPriority.ONLINE.rank < TaskPriority.INCREMENTAL.rank
        assert TaskPriority.INCREMENTAL.rank < TaskPriority.BULK.rank

    def test_queue_pops_in_priority_order(self) -> None:
        queue = PriorityQueue()
        for priority in (
            TaskPriority.BULK, TaskPriority.ONLINE, TaskPriority.INCREMENTAL
        ):
            queue.push(
                ResourceRequest(task_id=priority.value, priority=priority)
            )
        assert [queue.pop().task_id for _ in range(3)] == [
            "online", "incremental", "bulk"
        ]

    def test_same_priority_is_fifo(self) -> None:
        queue = PriorityQueue()
        for i in range(5):
            queue.push(
                ResourceRequest(task_id=f"t{i}", priority=TaskPriority.BULK)
            )
        assert [queue.pop().task_id for _ in range(5)] == [
            "t0", "t1", "t2", "t3", "t4"
        ]

    def test_peek_returns_highest_priority(self) -> None:
        queue = PriorityQueue()
        queue.push(ResourceRequest(task_id="bulk", priority=TaskPriority.BULK))
        queue.push(ResourceRequest(task_id="online", priority=TaskPriority.ONLINE))
        assert queue.peek().task_id == "online"

    def test_empty_queue_pop_returns_none(self) -> None:
        assert PriorityQueue().pop() is None

    def test_drain_respects_priority(self) -> None:
        scheduler = ResourceScheduler(online_capacity=1, offline_capacity=10)
        # 先占满在线池
        first = scheduler.submit(
            ResourceRequest(task_id="on1", priority=TaskPriority.ONLINE, units=1)
        )
        # 在线池已满 → 第二个在线任务排队
        with pytest.raises(ValidationError):
            scheduler.submit(
                ResourceRequest(task_id="on2", priority=TaskPriority.ONLINE, units=1)
            )
        scheduler.submit(
            ResourceRequest(task_id="off1", priority=TaskPriority.BULK, units=1)
        )
        # 释放在线资源
        scheduler.complete(first)
        granted = scheduler.drain()
        # 在线任务优先拿到资源
        assert granted[0].task_id == "on2"
        assert granted[0].pool is PoolKind.ONLINE


class TestBlockingBudget:
    def test_budget_is_five_minutes_per_day(self) -> None:
        assert ONLINE_BLOCKING_BUDGET_SECONDS == 300.0

    def test_ledger_accumulates_per_day(self) -> None:
        ledger = BlockingLedger(budget_seconds=300.0)
        ledger.record(seconds=100.0, task_id="t1", day="2026-12-05")
        ledger.record(seconds=150.0, task_id="t2", day="2026-12-05")
        assert ledger.blocked_seconds("2026-12-05") == 250.0
        assert not ledger.is_exceeded("2026-12-05")

    def test_exceeding_budget_is_detected(self) -> None:
        ledger = BlockingLedger(budget_seconds=300.0)
        ledger.record(seconds=400.0, task_id="t1", day="2026-12-05")
        assert ledger.is_exceeded("2026-12-05")
        assert ledger.remaining("2026-12-05") == 0.0

    def test_budget_is_per_day_not_cumulative(self) -> None:
        ledger = BlockingLedger(budget_seconds=300.0)
        ledger.record(seconds=250.0, task_id="t1", day="2026-12-05")
        ledger.record(seconds=250.0, task_id="t2", day="2026-12-06")
        assert not ledger.is_exceeded("2026-12-06")
        assert ledger.blocked_seconds("2026-12-05") == 250.0

    def test_online_queueing_records_blocking(self) -> None:
        scheduler = ResourceScheduler(online_capacity=1, offline_capacity=10)
        scheduler.submit(
            ResourceRequest(task_id="on1", priority=TaskPriority.ONLINE, units=1)
        )
        with pytest.raises(ValidationError):
            scheduler.submit(
                ResourceRequest(task_id="on2", priority=TaskPriority.ONLINE, units=1)
            )
        assert len(scheduler.queue) == 1

    def test_offline_queueing_does_not_count_as_online_blocked(self) -> None:
        """离线任务排队不算'在线被阻塞'。"""
        scheduler = ResourceScheduler(online_capacity=2, offline_capacity=1)
        scheduler.submit(
            ResourceRequest(task_id="off1", priority=TaskPriority.BULK, units=1)
        )
        with pytest.raises(ValidationError):
            scheduler.submit(
                ResourceRequest(task_id="off2", priority=TaskPriority.BULK, units=1)
            )
        assert scheduler.blocking.blocked_seconds() == 0.0

    def test_offline_does_not_preempt_online(self) -> None:
        """离线任务无法从在线池取走资源 —— 这是本模块存在的核心理由。"""
        scheduler = ResourceScheduler(online_capacity=1, offline_capacity=10)
        scheduler.submit(
            ResourceRequest(task_id="on1", priority=TaskPriority.ONLINE, units=1)
        )
        # 离线任务来了，在线池满 —— 离线必须去自己的池
        grant = scheduler.submit(
            ResourceRequest(task_id="off1", priority=TaskPriority.BULK, units=1)
        )
        assert grant.pool is PoolKind.OFFLINE
        assert scheduler.online_pool.used == 1


class TestSchedulerReporting:
    def test_to_dict_shape(self) -> None:
        scheduler = ResourceScheduler(online_capacity=2, offline_capacity=4)
        scheduler.submit(
            ResourceRequest(task_id="on1", priority=TaskPriority.ONLINE, units=1)
        )
        data = scheduler.to_dict()
        assert set(data) == {
            "online_pool", "offline_pool", "queue_depth",
            "blocking", "alerts", "violations",
        }
        assert data["online_pool"]["used"] == 1
        assert data["online_pool"]["capacity"] == 2

    def test_release_returns_capacity(self) -> None:
        scheduler = ResourceScheduler(online_capacity=2, offline_capacity=4)
        grant = scheduler.submit(
            ResourceRequest(task_id="on1", priority=TaskPriority.ONLINE, units=1)
        )
        scheduler.complete(grant)
        assert scheduler.online_pool.used == 0
        assert scheduler.online_pool.available == 2

    def test_capacity_exceeded_raises_insufficient(self) -> None:
        scheduler = ResourceScheduler(online_capacity=1, offline_capacity=1)
        with pytest.raises(ValidationError) as exc:
            scheduler.submit(
                ResourceRequest(task_id="x", priority=TaskPriority.ONLINE, units=5)
            )
        assert exc.value.reason_code is ReasonCode.INSUFFICIENT_CAPACITY
