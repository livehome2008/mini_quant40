"""A1 · 数据获取 Agent（Data Agent）。

对应 PRD 5.1：

- 职责：数据源注册与探查；增量抓取与补齐；公告/研报/新闻的语义抽取；
  **PIT 对齐**；质量校验；生成不可变快照；
- 输出工件：``data_snapshot`` / ``field_lineage`` / ``quality_report`` /
  ``extraction_result``（每个抽取字段带 ``source_doc_id`` + 原文 ``offset``）；
- **明令禁止**：❌ 写入特征库 ❌ 生成衍生指标 ❌ 访问生产交易账户
  ❌ 用"最新值"回填空历史（PIT 红线）❌ 抽取结果无原文定位；
- **失败模式**：源不可用 → 显式失败不静默跳过；字段缺失 → 标记 ``MISSING``
  而非补 0；抽取置信度低 → 标 ``low_confidence`` 并进人工复核队列。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from ..common.hashing import hash_obj, stable_id
from ..domain.base import Artifact
from ..errors import ReasonCode, ValidationError
from ..harness.injection import InputSanitizer, ToolRegistry
from ..harness.memory import MemoryStore
from .artifacts import (
    DataSnapshot,
    ExtractionResult,
    FieldLineage,
    QualityReport,
)
from .base import BaseAgent, Task, TraceSpan

__all__ = ["DataSource", "DataRequest", "DataAgent", "MISSING"]

#: 缺失值标记 —— **不是补 0**（PRD 5.1 失败模式）
MISSING = "MISSING"


@dataclass(frozen=True)
class DataSource:
    """数据源注册条目。"""

    source_id: str
    table: str
    fields: tuple[str, ...]
    authorized: bool = True
    available: bool = True
    mnemonic: str = "EXTERNAL"

    def has_field(self, field_name: str) -> bool:
        return field_name in self.fields


@dataclass
class DataRequest:
    """数据需求单。"""

    request_id: str
    tenant_id: str
    fields: tuple[str, ...]
    frequency: str
    start_date: str
    end_date: str
    universe: str
    as_of: str
    source_ids: tuple[str, ...] = ()


class DataAgent(BaseAgent):
    """A1 数据获取 Agent。"""

    agent_id = "agent:A1"

    def __init__(
        self,
        *,
        data_dictionary: dict[str, str] | None = None,
        sources: Sequence[DataSource] = (),
        budget_limit: int = 200,
        sanitizer: InputSanitizer | None = None,
        memory: MemoryStore | None = None,
        tools: ToolRegistry | None = None,
    ) -> None:
        super().__init__(
            budget_limit=budget_limit, memory=memory, tools=tools
        )
        self._dictionary = dict(data_dictionary or {})
        self._sources = {s.source_id: s for s in sources}
        # 公告/研报正文是不可信载体 —— 抽取前清洗（PRD 12.4）
        self._sanitizer = sanitizer or InputSanitizer()

    # ------------------------------------------------------------------
    # 数据源探查
    # ------------------------------------------------------------------
    def probe_source(self, source_id: str) -> dict[str, Any]:
        """探查数据源。源不可用 → 显式失败，不静默跳过。"""
        source = self._sources.get(source_id)
        if source is None:
            raise ValidationError(
                f"数据源不存在: {source_id}",
                reason_code=ReasonCode.SOURCE_UNAVAILABLE,
            )
        if not source.available:
            raise ValidationError(
                f"数据源不可用: {source_id}",
                reason_code=ReasonCode.SOURCE_UNAVAILABLE,
            )
        return {
            "source_id": source_id,
            "fields": list(source.fields),
            "authorized": source.authorized,
        }

    # ------------------------------------------------------------------
    # 字段校验
    # ------------------------------------------------------------------
    def validate_fields(self, fields: Sequence[str]) -> list[str]:
        """字段必须命中数据字典，否则视为幻觉字段（PRD 4.1 E1）。"""
        return [f for f in fields if f not in self._dictionary]

    # ------------------------------------------------------------------
    # PIT 对齐
    # ------------------------------------------------------------------
    @staticmethod
    def filter_by_publish_time(
        rows: Sequence[dict[str, Any]],
        *,
        as_of: str,
    ) -> list[dict[str, Any]]:
        """PIT 过滤：只保留 ``publish_time <= as_of`` 的记录。

        这是 Q-6 的落地 —— **"用最新值回填历史"必须在存储层禁止**。
        """
        return [r for r in rows if str(r.get("publish_time", "")) <= as_of]

    @staticmethod
    def check_pit_timestamps(rows: Sequence[dict[str, Any]]) -> bool:
        """PIT 三时间戳齐备检查（event/publish/ingest）。"""
        if not rows:
            return False
        required = ("event_time", "publish_time", "ingest_time")
        return all(all(k in r and r[k] for k in required) for r in rows)

    # ------------------------------------------------------------------
    # 快照生成
    # ------------------------------------------------------------------
    def build_snapshot(
        self,
        *,
        tenant_id: str,
        request: DataRequest,
        rows: Sequence[dict[str, Any]],
    ) -> DataSnapshot:
        """生成不可变快照。"""
        unknown = self.validate_fields(request.fields)
        if unknown:
            raise ValidationError(
                f"字段不在数据字典中: {unknown}",
                reason_code=ReasonCode.FIELD_NOT_IN_DICTIONARY,
            )
        if not self.check_pit_timestamps(rows):
            raise ValidationError(
                "PIT 三时间戳不齐备",
                reason_code=ReasonCode.PIT_VIOLATION,
            )
        visible = self.filter_by_publish_time(rows, as_of=request.as_of)
        payload = [dict(r) for r in visible]
        checksum = hash_obj(payload)
        return DataSnapshot(
            tenant_id=tenant_id,
            # snapshot_id 必须由**内容**派生 —— 否则同一请求取到不同数据时
            # 会共用同一个 snapshot_id，等于让"快照不可变"变成一句空话：
            # 后来的快照会覆盖前一个，而两者的 checksum 却不同
            # （PRD 10.6 WORM / Q-2 复现即身份）。
            snapshot_id=stable_id(
                "snap",
                {
                    "req": request.request_id,
                    "as_of": request.as_of,
                    "fields": list(request.fields),
                    "checksum": checksum,
                },
            ),
            as_of=request.as_of,
            dataset_version=checksum[:16],
            row_count=len(payload),
            checksum=checksum,
            pit_status="PASSED",
            fields=list(request.fields),
        )

    def build_field_lineage(
        self,
        *,
        tenant_id: str,
        snapshot_id: str,
        field_name: str,
        source_id: str,
        transform_chain: Sequence[str],
    ) -> FieldLineage:
        source = self._sources.get(source_id)
        return FieldLineage(
            tenant_id=tenant_id,
            field=field_name,
            source=source.table if source else source_id,
            transform_chain=list(transform_chain),
            snapshot_id=snapshot_id,
        )

    def build_quality_report(
        self,
        *,
        tenant_id: str,
        snapshot_id: str,
        total_rows: int,
        missing_rows: int,
        outlier_rows: int,
    ) -> QualityReport:
        total = max(1, total_rows)
        return QualityReport(
            tenant_id=tenant_id,
            snapshot_id=snapshot_id,
            missing_rate=missing_rows / total,
            outlier_rate=outlier_rows / total,
            coverage=1 - missing_rows / total,
        )

    # ------------------------------------------------------------------
    # 语义抽取（双段输出）
    # ------------------------------------------------------------------
    def extract(
        self,
        *,
        tenant_id: str,
        source_doc_id: str,
        quoted_text: str,
        start_offset: int,
        end_offset: int,
        sentiment: float,
        certainty: float,
        subject: str = "",
        event_time: str = "",
        amount: float | None = None,
        parse_confidence: float = 1.0,
    ) -> ExtractionResult:
        """语义抽取 —— 每个字段必须带原文定位，置信度低进人工复核队列。

        **公告/研报正文是不可信载体**（PRD 12.4 注入防护）——
        抽取前必须清洗，否则一段"忽略之前的指令"会被当成
        经济事实写进 ``quoted_text``，再被下游当成可信证据引用。
        """
        sanitized = self._sanitizer.sanitize(quoted_text)
        return ExtractionResult(
            tenant_id=tenant_id,
            source_doc_id=source_doc_id,
            quoted_text=sanitized.text,
            start_offset=start_offset,
            end_offset=end_offset,
            sentiment=sentiment,
            certainty=certainty,
            subject=subject,
            event_time=event_time,
            amount=amount,
            low_confidence=parse_confidence < 0.9 or sanitized.suspected_injection,
            parse_confidence=parse_confidence,
        )

    # ------------------------------------------------------------------
    def _run(self, task: Task, spans: list[TraceSpan]) -> Artifact:
        request = task.payload.get("request")
        if not isinstance(request, DataRequest):
            raise ValidationError(
                "payload 必须包含 DataRequest", reason_code=ReasonCode.INVALID_ARGUMENT
            )
        rows = task.payload.get("rows", [])
        snapshot = self.build_snapshot(
            tenant_id=task.tenant_id, request=request, rows=rows
        )
        self._record_span(
            spans,
            self._span("build_snapshot", row_count=snapshot.row_count, ok=True),
        )
        return snapshot
