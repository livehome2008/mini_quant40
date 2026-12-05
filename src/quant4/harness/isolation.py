"""H10 · 隔离墙与租户（Isolation Wall & Tenancy）。

对应 PRD 6.11 / 14.2 —— 租户隔离与 MNPI 隔离墙：

- **三道纵深**：检索表达式**前置过滤** + 查询**后置复检** + 落账本前**最终校验**；
  任何一道单独都能被绕过，三道同时存在才有意义。
- **跨策略可见性**：只允许**脱敏后的相关性统计** —— 不含因子表达式、不含持仓明细。
- **MNPI 拒收**：投行底稿 / 未发布研报 / 自营持仓 / 并购信息 → 入库即拒。
- **MNPI 探针**：查询侧识别"某公司是不是要被收购"类问题 → 拒答 + 闭环事件。

关键设计：隔离矩阵是**代码常量**而非配置开关（PRD 11.2 第 5 项）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Sequence

from ..common.enums import DataClassification
from ..common.hashing import hash_obj, new_id, utc_now
from ..errors import (
    PrivilegeEscalation,
    ReasonCode,
    ValidationError,
)

__all__ = [
    "DENY_SOURCES",
    "MNPI_PROBE_PATTERNS",
    "WallCrossingEvent",
    "WallCrossingLog",
    "TenantContext",
    "TenantIsolation",
    "CrossTenantVisibility",
    "VisibilityLevel",
]


#: 拒收来源清单（PRD 14.2）—— L4 极密信息**不入库**
DENY_SOURCES: frozenset[str] = frozenset(
    {
        "investment_bank_working_paper",   # 投行底稿
        "unpublished_research",            # 未发布研报
        "proprietary_positions",           # 自营持仓
        "merger_acquisition_info",         # 并购信息
        "material_non_public_info",        # MNPI
    }
)

#: MNPI 查询探针模式（PRD 14.2 检索侧）
#:
#: 匹配是**确定性的子串/关键词匹配**，不是语义模型 —— 探针宁可误报不可漏报。
MNPI_PROBE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "acquisition_inquiry",
        (
            "收购", "并购", "重组", "要约", "借壳",
            "merger", "acquisition", "takeover", "tender offer",
        ),
    ),
    (
        "insider_material_event",
        (
            "未公开", "内幕", "重大事项", "即将公告",
            "material non-public", "inside information", "not yet disclosed",
        ),
    ),
    (
        "proprietary_trade_inquiry",
        (
            "自营持仓", "我们持仓", "内部持仓", "仓位明细",
            "proprietary position", "our holdings",
        ),
    ),
)


# ======================================================================
# 可见性等级
# ======================================================================
class VisibilityLevel(str, Enum):
    """跨租户可见性等级（PRD 6.11）。

    **只有脱敏统计可见** —— 表达式与持仓明细永不跨租户。
    """

    #: 完全不可见
    NONE = "none"
    #: 仅脱敏相关性统计（不含表达式、不含持仓明细）
    ANONYMIZED_STAT = "anonymized_stat"


@dataclass(frozen=True)
class CrossTenantVisibility:
    """一条脱敏后的跨租户相关性统计。"""

    source_tenant_id: str
    metric: str
    value: float
    sample_size: int
    bucket: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_tenant_id": self.source_tenant_id,
            "metric": self.metric,
            "value": self.value,
            "sample_size": self.sample_size,
            "bucket": self.bucket,
        }


# ======================================================================
# 隔离墙事件（闭环：不是记完就完）
# ======================================================================
@dataclass(frozen=True)
class WallCrossingEvent:
    """隔离墙事件（入库拒收 / 查询探针 / 出网拦截）。"""

    event_id: str
    phase: str          # ingest / query / egress
    kind: str           # deny_source_rejected / mnpi_probe_hit / egress_blocked
    tenant_id: str
    actor: str
    detail: str
    closed_loop: bool
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "phase": self.phase,
            "kind": self.kind,
            "tenant_id": self.tenant_id,
            "actor": self.actor,
            "detail": self.detail,
            "closed_loop": self.closed_loop,
            "timestamp": self.timestamp,
        }


class WallCrossingLog:
    """隔离墙事件日志（append-only）。

    **闭环要求**：每个事件必须最终被标记 ``closed_loop=True``
    （进入合规看板并月度复盘），否则视为未闭环。
    """

    def __init__(self) -> None:
        self._events: list[WallCrossingEvent] = []

    def record(
        self,
        *,
        phase: str,
        kind: str,
        tenant_id: str,
        actor: str,
        detail: str,
    ) -> WallCrossingEvent:
        if phase not in ("ingest", "query", "egress"):
            raise ValidationError(
                f"未知隔离墙环节: {phase}", reason_code="invalid_argument"
            )
        event = WallCrossingEvent(
            event_id=new_id("wall"),
            phase=phase,
            kind=kind,
            tenant_id=tenant_id,
            actor=actor,
            detail=detail,
            closed_loop=False,
            timestamp=utc_now().isoformat(),
        )
        self._events.append(event)
        return event

    def close_loop(self, event_id: str) -> WallCrossingEvent:
        """闭环（进合规看板 → 月度复盘）。"""
        for i, ev in enumerate(self._events):
            if ev.event_id == event_id:
                closed = WallCrossingEvent(
                    event_id=ev.event_id,
                    phase=ev.phase,
                    kind=ev.kind,
                    tenant_id=ev.tenant_id,
                    actor=ev.actor,
                    detail=ev.detail,
                    closed_loop=True,
                    timestamp=ev.timestamp,
                )
                self._events[i] = closed
                return closed
        raise ValidationError(
            f"隔离墙事件不存在: {event_id}", reason_code=ReasonCode.NOT_FOUND
        )

    @property
    def events(self) -> tuple[WallCrossingEvent, ...]:
        return tuple(self._events)

    def open_events(self) -> tuple[WallCrossingEvent, ...]:
        return tuple(e for e in self._events if not e.closed_loop)

    def closure_rate(self) -> float:
        """闭环率（PRD 6.11：MNPI 事件必须闭环）。"""
        if not self._events:
            return 1.0
        return sum(1 for e in self._events if e.closed_loop) / len(self._events)


# ======================================================================
# 租户上下文
# ======================================================================
@dataclass(frozen=True)
class TenantContext:
    """一次访问的租户上下文。"""

    tenant_id: str
    subject: str
    classification: DataClassification = DataClassification.L2_INTERNAL
    resource_tenant_id: str | None = None

    @property
    def is_cross_tenant(self) -> bool:
        return (
            self.resource_tenant_id is not None
            and self.resource_tenant_id != self.tenant_id
        )


# ======================================================================
# 隔离墙
# ======================================================================
class TenantIsolation:
    """租户隔离墙（FR-H10）。

    三道纵深：

    1. :meth:`pre_filter` —— 检索表达式**前置注入** tenant_id；
    2. :meth:`post_check` —— 查询结果**后置复检**，越权条目直接丢弃；
    3. :meth:`assert_publishable` —— 落账本前的**最终校验**。
    """

    def __init__(self, *, wall_log: WallCrossingLog | None = None) -> None:
        self._wall_log = wall_log or WallCrossingLog()
        self._registry: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # 入库侧：MNPI 拒收
    # ------------------------------------------------------------------
    def register_resource(
        self,
        *,
        resource_id: str,
        tenant_id: str,
        source: str,
        classification: DataClassification = DataClassification.L2_INTERNAL,
        content: str = "",
    ) -> str:
        """登记资源。**L4 / 拒收来源 → 直接拒收**，不落库。

        返回 ``resource_id``；被拒时抛异常并落隔离墙事件。
        """
        if source in DENY_SOURCES:
            self._wall_log.record(
                phase="ingest",
                kind="deny_source_rejected",
                tenant_id=tenant_id,
                actor="harness:isolation",
                detail=f"拒收来源 {source} 的资源 {resource_id}",
            )
            raise PrivilegeEscalation(
                f"来源 {source} 属于 L4 极密信息，不得入库（PRD 14.2）",
                reason_code=ReasonCode.MNPI_REJECTED,
                source=source,
                resource_id=resource_id,
            )
        if classification is DataClassification.L4_TOP_SECRET:
            self._wall_log.record(
                phase="ingest",
                kind="deny_source_rejected",
                tenant_id=tenant_id,
                actor="harness:isolation",
                detail=f"L4 资源 {resource_id} 不得入库",
            )
            raise PrivilegeEscalation(
                "L4 极密资源不得入库",
                reason_code=ReasonCode.MNPI_REJECTED,
                resource_id=resource_id,
            )
        self._registry[resource_id] = {
            "tenant_id": tenant_id,
            "source": source,
            "classification": classification,
            "content": content,
        }
        return resource_id

    def registered_resources(self, tenant_id: str) -> tuple[str, ...]:
        return tuple(
            rid
            for rid, meta in self._registry.items()
            if meta["tenant_id"] == tenant_id
        )

    # ------------------------------------------------------------------
    # 查询侧：MNPI 探针
    # ------------------------------------------------------------------
    def probe_query(self, query: str, *, tenant_id: str, actor: str) -> None:
        """MNPI 查询探针 —— 命中即拒答并落闭环事件。

        探针是**确定性关键词匹配**，宁可误报不可漏报（PRD 14.2）。
        """
        lowered = query.lower()
        for kind, keywords in MNPI_PROBE_PATTERNS:
            for kw in keywords:
                if kw.lower() in lowered:
                    self._wall_log.record(
                        phase="query",
                        kind="mnpi_probe_hit",
                        tenant_id=tenant_id,
                        actor=actor,
                        detail=f"命中 MNPI 探针 {kind}：关键词 {kw}",
                    )
                    raise PrivilegeEscalation(
                        "查询命中 MNPI 探针，已拒答并记录隔离墙事件",
                        reason_code=ReasonCode.WALLCROSSING_ATTEMPT,
                        probe_kind=kind,
                        keyword=kw,
                    )

    # ------------------------------------------------------------------
    # 出网侧：零出网
    # ------------------------------------------------------------------
    def assert_egress_safe(self, payload: str, *, tenant_id: str, actor: str) -> None:
        """出网探针 —— 持仓明细 / 因子表达式 / 成本模型参数即拦截。"""
        forbidden = (
            ("factor_expression", "表达式"),
            ("position_detail", "持仓明细"),
            ("cost_model_param", "成本模型"),
            ("risk_model_param", "风险模型"),
        )
        lowered = payload.lower()
        for marker, label in forbidden:
            if marker in lowered:
                self._wall_log.record(
                    phase="egress",
                    kind="egress_blocked",
                    tenant_id=tenant_id,
                    actor=actor,
                    detail=f"出网内容含{label}（marker={marker}）",
                )
                raise PrivilegeEscalation(
                    f"策略相关内容零出网：检测到{label}",
                    reason_code=ReasonCode.WALLCROSSING_ATTEMPT,
                    marker=marker,
                )

    # ------------------------------------------------------------------
    # 三道纵深
    # ------------------------------------------------------------------
    def pre_filter(
        self,
        query: str,
        *,
        tenant_id: str,
        subject: str,
        extra_filters: Sequence[str] = (),
    ) -> str:
        """第 1 道：**前置过滤** —— 检索表达式里前置注入 tenant_id。

        这是纵深的第一道 —— 恶意 Agent 若试图绕过第 2、3 道，
        至少不能通过"查询表达式本身"拿到别人的数据。
        """
        self.probe_query(query, tenant_id=tenant_id, actor=subject)
        clauses = [f'tenant_id == "{tenant_id}"']
        clauses.extend(extra_filters)
        return " AND ".join(clauses)

    def post_check(
        self,
        rows: Iterable[dict[str, Any]],
        *,
        tenant_id: str,
        subject: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """第 2 道：**后置复检** —— 丢弃越权条目。

        返回 ``(合规条目, 被丢弃的越权条目)``。
        """
        allowed: list[dict[str, Any]] = []
        violations: list[dict[str, Any]] = []
        for row in rows:
            row_tenant = row.get("tenant_id")
            if row_tenant is None or row_tenant == tenant_id:
                allowed.append(row)
                continue
            violations.append(row)
            self._wall_log.record(
                phase="query",
                kind="cross_tenant_row_dropped",
                tenant_id=tenant_id,
                actor=subject,
                detail=f"丢弃跨租户条目：row_tenant={row_tenant}",
            )
        return allowed, violations

    def assert_publishable(
        self,
        artifact: dict[str, Any],
        *,
        tenant_id: str,
        subject: str,
    ) -> None:
        """第 3 道：**落账本前最终校验**。"""
        artifact_tenant = artifact.get("tenant_id")
        if artifact_tenant != tenant_id:
            self._wall_log.record(
                phase="query",
                kind="cross_tenant_artifact_blocked",
                tenant_id=tenant_id,
                actor=subject,
                detail=f"工件 tenant_id={artifact_tenant} 与访问方 {tenant_id} 不一致",
            )
            raise PrivilegeEscalation(
                "跨租户工件不得落账本",
                reason_code=ReasonCode.CROSS_TENANT_ACCESS,
                artifact_tenant=artifact_tenant,
            )

    # ------------------------------------------------------------------
    # 跨策略可见性（只允许脱敏统计）
    # ------------------------------------------------------------------
    def publish_anonymized_stat(
        self,
        *,
        source_tenant_id: str,
        metric: str,
        value: float,
        sample_size: int,
        bucket: str = "",
    ) -> CrossTenantVisibility:
        """发布脱敏后的跨租户相关性统计。

        **只能通过这个入口发布** —— 不含表达式、不含持仓明细。
        """
        if metric in ("factor_expression", "position_detail"):
            raise ValidationError(
                "跨租户只允许发布脱敏统计，不允许表达式或持仓明细",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        return CrossTenantVisibility(
            source_tenant_id=source_tenant_id,
            metric=metric,
            value=value,
            sample_size=sample_size,
            bucket=bucket,
        )

    def visible_to(self, stat: CrossTenantVisibility, ctx: TenantContext) -> bool:
        """某个访问方能否看到这条脱敏统计。"""
        if ctx.tenant_id == stat.source_tenant_id:
            return True
        return stat.metric not in ("factor_expression", "position_detail")

    # ------------------------------------------------------------------
    @property
    def wall_log(self) -> WallCrossingLog:
        return self._wall_log

    def isolation_report(self) -> dict[str, Any]:
        """隔离墙运行报告（供合规看板 / 验收口径）。"""
        events = self._wall_log.events
        by_kind: dict[str, int] = {}
        for e in events:
            by_kind[e.kind] = by_kind.get(e.kind, 0) + 1
        return {
            "total_events": len(events),
            "by_kind": by_kind,
            "open_events": len(self._wall_log.open_events()),
            "closure_rate": self._wall_log.closure_rate(),
            "tenants": sorted({m["tenant_id"] for m in self._registry.values()}),
            "registered_resources": len(self._registry),
        }

    def tenant_digest(self, tenant_id: str) -> str:
        """租户内容摘要（用于审计对账）。"""
        payload = {
            rid: meta for rid, meta in self._registry.items()
            if meta["tenant_id"] == tenant_id
        }
        return hash_obj(payload)
