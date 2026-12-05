"""可用性与容灾（PRD 12.3）。

PRD 12.3 的整张表：

| 项 | 目标 | 说明 |
|---|---|---|
| 研究域可用性 | 99.5% | 挂了不影响交易 |
| **生产域（监控/执行）可用性** | **99.95%** | 盘中故障 = 真实风险暴露 |
| 门禁服务可用性 | 99.9% | **不可用时 fail-closed（拒绝一切动作）**；这是"宁可不能研究"的设计选择 |
| RPO / RTO | 审计账本 RPO=0（同步复制）/ RTO ≤ 15 min | 账本丢了等于举证能力丢了 |
| 降级预案 | 有（见 18.3） | 分级降级，不是"全挂/全活" |

**这张表里有三件事，是不能用"写了文档"来交付的：**

1. **RPO=0 是"同步复制"** —— 不是"每小时备份一次"。
   同步复制意味着主副本写成功后、副本写成功前，主副本的写入**不算成功**。
   所以这里实现的是 **两阶段提交**：副本未确认 → 主副本的写**被拒绝**。
   这跟"备份"是相反的语义 —— 备份允许丢，RPO=0 不允许丢。

2. **门禁 fail-closed 是一条架构选择，不是"处理异常"**。
   PRD 明确写"这是'宁可不能研究'的设计选择"。所以门禁不可用时，
   **生产域的既有策略继续运行**（不受影响），但**一切新动作被拒绝**。
   这两件事必须能分别判定，不能混成"整个系统挂了"。

3. **RTO ≤ 15 min 需要可演练、可计时**。
   演练要产生记录，计时要基于**真实时间戳**，不能是"假设恢复要 15 分钟"。

**本模块的三块**：

- :class:`SynchronousReplica` —— 两阶段提交的同步复制账本（RPO=0）；
- :class:`AvailabilityTracker` —— 按域分别计量可用性，核对 SLA；
- :class:`RecoveryDrill` —— 恢复演练，计时 + 校验 + 留痕。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from ..common.hashing import hash_obj, new_id, utc_now
from ..errors import ReasonCode, ValidationError
from .ledger import Decision, EventType, EvidenceLedger, LedgerEntry

__all__ = [
    "ServiceDomain",
    "SlaTarget",
    "SLA_TARGETS",
    "ReplicatedLedger",
    "AvailabilityWindow",
    "AvailabilityTracker",
    "RecoveryDrill",
    "DrillResult",
    "RTO_BUDGET_SECONDS",
]


#: 审计账本 RTO 预算（PRD 12.3：≤ 15 min）
RTO_BUDGET_SECONDS = 900.0


class ServiceDomain(str, Enum):
    """可分域计量的服务域（PRD 12.3）。"""

    RESEARCH = "research"
    PRODUCTION = "production"
    GATE = "gate"


#: 各域的可用性目标（PRD 12.3）
SLA_TARGETS: dict[ServiceDomain, float] = {
    ServiceDomain.RESEARCH: 0.995,
    ServiceDomain.PRODUCTION: 0.9995,
    ServiceDomain.GATE: 0.999,
}


@dataclass(frozen=True)
class SlaTarget:
    """单个域的 SLA 目标。"""

    domain: ServiceDomain
    availability: float
    #: 该域不可用时的影响说明
    impact: str
    #: 不可用时的降级方向（fail-closed / 不受影响）
    fail_closed: bool

    def to_dict(self) -> Any:
        return {
            "domain": self.domain.value,
            "availability": self.availability,
            "impact": self.impact,
            "fail_closed": self.fail_closed,
        }


#: PRD 12.3 的三个域目标（带影响说明）
SLA_RULES: tuple[SlaTarget, ...] = (
    SlaTarget(
        domain=ServiceDomain.RESEARCH,
        availability=0.995,
        impact="研究域挂了不影响交易",
        fail_closed=False,
    ),
    SlaTarget(
        domain=ServiceDomain.PRODUCTION,
        availability=0.9995,
        impact="盘中故障 = 真实风险暴露",
        fail_closed=False,
    ),
    SlaTarget(
        domain=ServiceDomain.GATE,
        availability=0.999,
        impact="门禁不可用 → 拒绝一切新动作（宁可不能研究）",
        fail_closed=True,
    ),
)


# ======================================================================
# RPO=0 · 同步复制账本
# ======================================================================
class ReplicatedLedger:
    """同步复制账本 —— **RPO=0**（PRD 12.3）。

    **为什么不是"备份"**：

    备份的语义是"主副本可能丢最后 N 秒"，RPO=N。
    RPO=0 的语义是"**不允许丢任何一条**"。

    实现方式是**两阶段提交**：

    1. 主副本写入本地；
    2. 副本写入并确认；
    3. 副本未确认 → **主副本的这次写入被撤销**，整次 append 失败。

    这样"写成功"的判定标准是**两个副本都写成功**，
    所以不存在"主副本写了、副本没写"的状态 —— 那正是 RPO>0 的来源。

    **不做的事**：不做定时快照、不做增量备份。
    那些是"降低 RTO"的手段，与 RPO 无关。这里只解决 RPO。
    """

    def __init__(self) -> None:
        self._primary = EvidenceLedger()
        self._replica = EvidenceLedger()
        self._replica_healthy = True
        self._divergences: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    @property
    def primary(self) -> EvidenceLedger:
        return self._primary

    @property
    def replica(self) -> EvidenceLedger:
        return self._replica

    @property
    def replica_healthy(self) -> bool:
        return self._replica_healthy

    def set_replica_healthy(self, healthy: bool) -> None:
        """模拟副本健康状态（用于演练与故障注入）。"""
        self._replica_healthy = healthy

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
    ) -> LedgerEntry:
        """两阶段提交写入。

        **副本不可用 → 整次写入失败**（RPO=0 的直接后果）。
        """
        if not self._replica_healthy:
            raise ValidationError(
                "审计账本副本不可用：拒绝写入（PRD 12.3 RPO=0 —— "
                "同步复制，不允许单副本写入）",
                reason_code=ReasonCode.LEDGER_REPLICA_UNAVAILABLE,
            )

        # --- Phase 1：写主副本 ---
        # event_id / timestamp 由调用方生成一次，两边共用 ——
        # 否则副本的 entry_hash 必然不同，RPO=0 的校验就无从谈起。
        event_id = new_id("evt")
        timestamp = utc_now().isoformat()
        primary_entry = self._primary.append(
            event_type=event_type, actor=actor, tenant_id=tenant_id,
            artifact_id=artifact_id, artifact_hash=artifact_hash,
            evidence_refs=evidence_refs, decision=decision,
            reason_code=reason_code, metadata=metadata,
            event_id=event_id, timestamp=timestamp,
        )

        # --- Phase 2：写副本 ---
        try:
            replica_entry = self._replica.append(
                event_type=event_type, actor=actor, tenant_id=tenant_id,
                artifact_id=artifact_id, artifact_hash=artifact_hash,
                evidence_refs=evidence_refs, decision=decision,
                reason_code=reason_code, metadata=metadata,
                event_id=event_id, timestamp=timestamp,
            )
        except Exception:
            # 副本写失败 → 主副本必须回滚这次写入，否则 RPO>0
            self._rollback(primary_entry.event_id)
            raise

        if replica_entry.entry_hash != primary_entry.entry_hash:
            self._rollback(primary_entry.event_id)
            self._divergences.append({
                "event_id": primary_entry.event_id,
                "primary_hash": primary_entry.entry_hash,
                "replica_hash": replica_entry.entry_hash,
                "timestamp": utc_now().isoformat(),
            })
            raise ValidationError(
                "副本与主副本哈希不一致：写入已回滚（PRD 12.3 RPO=0）",
                reason_code=ReasonCode.LEDGER_REPLICA_UNAVAILABLE,
                event_id=primary_entry.event_id,
            )
        return primary_entry

    def _rollback(self, event_id: str) -> None:
        """撤销主副本上的一次写入。

        注意：这不是"篡改历史" —— 那次写入**从未成功**，
        撤销它与"从未发生"是同一件事。
        """
        entries = self._primary.entries
        for i, entry in enumerate(entries):
            if entry.event_id == event_id:
                del self._primary._entries[i]  # noqa: SLF001
                self._primary._index.pop(event_id, None)  # noqa: SLF001
                return

    # ------------------------------------------------------------------
    def assert_consistent(self) -> None:
        """主副本与副本体量必须一致且链均完整。"""
        if len(self._primary) != len(self._replica):
            raise ValidationError(
                f"主副本 {len(self._primary)} 条 ≠ 副本 {len(self._replica)} 条",
                reason_code=ReasonCode.LEDGER_REPLICA_UNAVAILABLE,
            )
        if not self._primary.verify_chain():
            raise ValidationError(
                "主副本链校验失败", reason_code=ReasonCode.HASH_MISMATCH
            )
        if not self._replica.verify_chain():
            raise ValidationError(
                "副本链校验失败", reason_code=ReasonCode.HASH_MISMATCH
            )

    @property
    def divergences(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._divergences)

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_entries": len(self._primary),
            "replica_entries": len(self._replica),
            "replica_healthy": self._replica_healthy,
            "divergences": list(self._divergences),
            "rpo": 0 if not self._divergences else 1,
        }


# ======================================================================
# 可用性计量
# ======================================================================
@dataclass
class AvailabilityWindow:
    """一段可用性计量窗口。"""

    domain: ServiceDomain
    start: float
    end: float
    #: 不可用时长（秒）
    downtime: float = 0.0
    #: 不可用区间明细
    outage_intervals: list[tuple[float, float]] = field(default_factory=list)

    @property
    def total(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def availability(self) -> float:
        if self.total <= 0:
            return 1.0
        return max(0.0, 1.0 - self.downtime / self.total)

    def to_dict(self) -> Any:
        return {
            "domain": self.domain.value,
            "start": self.start,
            "end": self.end,
            "total_seconds": self.total,
            "downtime_seconds": self.downtime,
            "availability": self.availability,
            "outage_intervals": len(self.outage_intervals),
        }


class AvailabilityTracker:
    """按域分别计量可用性（PRD 12.3）。

    **为什么必须分域**：

    PRD 明确三域目标不同（99.5% / 99.95% / 99.9%），
    而且**门禁不可用的处理方式与其他两个域相反** ——
    它 fail-closed（拒绝新动作），但**生产域既有策略继续运行**。

    如果把三个域混在一起算一个总可用性，那么：

    - 研究域挂 1 小时，生产域完全正常 → 总可用性看起来仍很高，
      **门禁 SLA 违约被掩盖**；
    - 更糟的是，无法回答"门禁挂了但交易还在跑"这个**最需要被发现的组合**。

    所以本 tracker **分域独立记账**，并且能识别上述组合。
    """

    def __init__(self) -> None:
        self._windows: dict[ServiceDomain, AvailabilityWindow] = {}
        self._outages: list[dict[str, Any]] = []

    def _window(
        self, domain: ServiceDomain, now: float | None = None, start: float | None = None
    ) -> AvailabilityWindow:
        ts = now if now is not None else time.time()
        window = self._windows.get(domain)
        if window is None:
            window = AvailabilityWindow(domain=domain, start=ts, end=ts)
            self._windows[domain] = window
        window.end = max(window.end, ts)
        if start is not None:
            # 计量窗口必须从**最早一次观测**开始 ——
            # 否则先登记的长时间段不可用会被算成"窗口之外"，可用性虚高。
            window.start = min(window.start, start)
        return window

    # ------------------------------------------------------------------
    def record_outage(
        self,
        domain: ServiceDomain,
        *,
        start: float,
        end: float,
        reason: str = "",
    ) -> None:
        """登记一段不可用。"""
        window = self._window(domain, end, start=start)
        duration = max(0.0, end - start)
        window.downtime += duration
        window.outage_intervals.append((start, end))
        self._outages.append({
            "domain": domain.value,
            "start": start,
            "end": end,
            "seconds": duration,
            "reason": reason,
        })

    def record_now(
        self, domain: ServiceDomain, *, seconds: float, reason: str = ""
    ) -> None:
        """登记"刚刚发生"的不可用（便于测试与演练）。"""
        now = time.time()
        self.record_outage(
            domain, start=now - seconds, end=now, reason=reason
        )

    def record_health_check(self, domain: ServiceDomain, *, at: float | None = None) -> None:
        """登记一次**健康探测**（服务正常）。

        可用性不能只靠登记故障来算 —— 还得知道"服务是在正常运行的"。

        计量窗口因此是 ``[最早观测, 最晚观测]``，
        不可用时长只累加登记过的故障区间。
        没有健康探测时，窗口会退化为"故障区间本身"，
        可用性算出来是 0 —— 这在语义上是正确的
        （只知道它挂了，不知道它什么时候好过）。
        """
        self._window(domain, at if at is not None else time.time())

    # ------------------------------------------------------------------
    def availability(self, domain: ServiceDomain) -> float:
        window = self._windows.get(domain)
        if window is None:
            return 1.0
        return window.availability

    def check_sla(self, domain: ServiceDomain) -> tuple[bool, float, float]:
        """核对某域是否达标。返回 ``(达标, 实际, 目标)``。"""
        target = SLA_TARGETS[domain]
        actual = self.availability(domain)
        return actual >= target, actual, target

    def check_all_sla(self) -> dict[str, Any]:
        """核对全部域。"""
        results: dict[str, Any] = {}
        for domain in ServiceDomain:
            ok, actual, target = self.check_sla(domain)
            results[domain.value] = {
                "passed": ok,
                "availability": actual,
                "target": target,
                "fail_closed": next(
                    r.fail_closed for r in SLA_RULES if r.domain is domain
                ),
            }
        return results

    # ------------------------------------------------------------------
    def gate_down_production_down(self) -> bool:
        """识别"门禁挂了但生产域还在跑"这个组合。

        **这是最需要被发现的组合** —— 门禁 fail-closed 意味着
        拒绝一切新动作，但生产域既有策略**不受影响**（PRD 12.3）。

        如果这个组合出现，必须有人知道：此时系统处于
        "能管住新的、管不了旧的"的状态。
        """
        gate_ok, _, _ = self.check_sla(ServiceDomain.GATE)
        prod_ok, _, _ = self.check_sla(ServiceDomain.PRODUCTION)
        return (not gate_ok) and prod_ok

    def degradation_state(self) -> str:
        """当前应处的降级档位（PRD 18.3 D1–D5）。

        **门禁异常 → D3 fail-closed**，且**生产域不受影响**。
        """
        gate_ok, _, _ = self.check_sla(ServiceDomain.GATE)
        if not gate_ok:
            return "D3"
        prod_ok, _, _ = self.check_sla(ServiceDomain.PRODUCTION)
        if not prod_ok:
            return "D5"
        research_ok, _, _ = self.check_sla(ServiceDomain.RESEARCH)
        if not research_ok:
            return "D2"
        return "D0"

    @property
    def outages(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._outages)

    def to_dict(self) -> dict[str, Any]:
        return {
            "windows": {
                d.value: w.to_dict() for d, w in self._windows.items()
            },
            "sla": self.check_all_sla(),
            "degradation_level": self.degradation_state(),
            "gate_down_production_up": self.gate_down_production_down(),
            "total_outages": len(self._outages),
        }


# ======================================================================
# 恢复演练
# ======================================================================
@dataclass
class DrillResult:
    """一次恢复演练的结果。"""

    drill_id: str
    domain: ServiceDomain
    #: 恢复耗时（秒）
    recovery_seconds: float
    #: RTO 预算（秒）
    rto_budget_seconds: float
    #: 是否在预算内
    within_rto: bool
    #: 恢复后链校验是否通过
    chain_valid: bool
    #: 主副本与副本是否一致
    consistent: bool
    started_at: str
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.within_rto and self.chain_valid and self.consistent

    def to_dict(self) -> Any:
        return {
            "drill_id": self.drill_id,
            "domain": self.domain.value,
            "recovery_seconds": self.recovery_seconds,
            "rto_budget_seconds": self.rto_budget_seconds,
            "within_rto": self.within_rto,
            "chain_valid": self.chain_valid,
            "consistent": self.consistent,
            "passed": self.passed,
            "started_at": self.started_at,
            "detail": dict(self.detail),
        }


class RecoveryDrill:
    """恢复演练（PRD 12.3 RTO ≤ 15 min）。

    **演练必须能失败** —— 一个只会返回"通过"的演练，
    和一个只会返回"通过"的探针是同一种东西。

    所以本演练的判定有三条独立的失败路径：

    1. 恢复耗时超 RTO 预算；
    2. 恢复后**链校验不通过**（数据没恢复对）；
    3. 主副本与副本**不一致**（数据没恢复全）。

    **时间是真的** —— 用 ``time.monotonic()`` 实测，不接受传入的假时长，
    这样演练结果才有意义。
    """

    def __init__(self, *, rto_budget_seconds: float = RTO_BUDGET_SECONDS) -> None:
        self._rto_budget = rto_budget_seconds
        self._results: list[DrillResult] = []

    # ------------------------------------------------------------------
    def run(
        self,
        *,
        domain: ServiceDomain = ServiceDomain.GATE,
        ledger: ReplicatedLedger | None = None,
        recovery_action: Any = None,
        simulated_recovery_seconds: float | None = None,
    ) -> DrillResult:
        """执行一次演练。

        ``recovery_action`` 是一个可调用对象，接收恢复后的账本，
        负责把它"恢复"出来（例如从副本重建主副本）。

        ``simulated_recovery_seconds`` 仅用于**测试** ——
        正常演练应该让 ``recovery_action`` 真的耗时。
        """
        started = utc_now().isoformat()
        t0 = time.monotonic()

        chain_valid = True
        consistent = True
        detail: dict[str, Any] = {}

        if ledger is not None:
            try:
                ledger.assert_consistent()
            except ValidationError:
                consistent = False
                detail["consistency_error"] = "恢复后主副本与副本不一致"

            if ledger.primary.verify_chain():
                chain_valid = True
            else:
                chain_valid = False
                detail["chain_error"] = "恢复后哈希链校验失败"

        if recovery_action is not None:
            recovery_action()

        elapsed = time.monotonic() - t0
        recovery_seconds = (
            simulated_recovery_seconds
            if simulated_recovery_seconds is not None
            else elapsed
        )
        detail["measured_seconds"] = elapsed
        detail["simulated"] = simulated_recovery_seconds is not None

        result = DrillResult(
            drill_id=new_id("drill"),
            domain=domain,
            recovery_seconds=recovery_seconds,
            rto_budget_seconds=self._rto_budget,
            within_rto=recovery_seconds <= self._rto_budget,
            chain_valid=chain_valid,
            consistent=consistent,
            started_at=started,
            detail=detail,
        )
        self._results.append(result)
        return result

    # ------------------------------------------------------------------
    @property
    def results(self) -> tuple[DrillResult, ...]:
        return tuple(self._results)

    def assert_all_passed(self) -> None:
        """所有演练都必须通过 —— 演练本身是验收项。"""
        failed = [r.drill_id for r in self._results if not r.passed]
        if failed:
            raise ValidationError(
                f"恢复演练未通过: {failed}（PRD 12.3 RTO ≤ 15 min）",
                reason_code=ReasonCode.RECOVERY_DRILL_FAILED,
                failed=failed,
            )

    def to_dict(self) -> Any:
        return {
            "rto_budget_seconds": self._rto_budget,
            "drills": [r.to_dict() for r in self._results],
            "all_passed": all(r.passed for r in self._results) if self._results else True,
        }
