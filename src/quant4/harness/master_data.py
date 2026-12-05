"""H11 扩展 · 主数据与程序化交易报备（PRD 6.12 / 14.1）。

对应 PRD 6.12 的关键要求：

> 报送：程序化交易报备要素**从主数据自动生成**，**不从文档抽取**
> （文档会过期，主数据不会）。

因此本模块提供：

- :class:`MasterDataRegistry` —— 报备要素的唯一真源（版本化）；
- :class:`FilingReportBuilder` —— 从主数据生成报备要素；
- **一致性校验**：报备要素与主数据一致率必须 100%。

另外 PRD 14.1 明确：**PRD 不硬编码条文序号**，
所有规则引用走 ``clause_anchor`` 表（由合规岗在实施期逐条核验录入）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from ..common.hashing import hash_obj, new_id, utc_now
from ..errors import ReasonCode, ValidationError

__all__ = [
    "MasterDataRecord",
    "MasterDataRegistry",
    "FilingElement",
    "FilingReport",
    "FilingReportBuilder",
    "ClauseAnchor",
    "ClauseAnchorTable",
]


# ======================================================================
# 主数据
# ======================================================================
@dataclass(frozen=True)
class MasterDataRecord:
    """一条主数据记录（版本化 + 生效时间）。"""

    key: str
    value: Any
    version: str
    effective_from: str
    effective_to: str | None = None
    source_ref: str = ""

    def is_effective(self, as_of: str) -> bool:
        if self.effective_from > as_of:
            return False
        if self.effective_to is not None and as_of >= self.effective_to:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "version": self.version,
            "effective_from": self.effective_from,
            "effective_to": self.effective_to,
            "source_ref": self.source_ref,
        }


class MasterDataRegistry:
    """主数据登记表（报备要素的唯一真源）。

    **同一 key 的历史版本全部保留** —— 这样"报备要素 vs 主数据"的
    一致性校验可以回溯到任意时点。
    """

    def __init__(self) -> None:
        self._records: dict[str, list[MasterDataRecord]] = {}

    def put(self, record: MasterDataRecord) -> MasterDataRecord:
        self._records.setdefault(record.key, []).append(record)
        return record

    def get(self, key: str, *, as_of: str) -> MasterDataRecord:
        """取某时点生效的版本。"""
        candidates = [
            r for r in self._records.get(key, []) if r.is_effective(as_of)
        ]
        if not candidates:
            raise ValidationError(
                f"主数据在 {as_of} 无生效版本: {key}",
                reason_code=ReasonCode.NOT_FOUND,
            )
        # 取生效版本中最新的一条
        return sorted(candidates, key=lambda r: r.effective_from)[-1]

    def value(self, key: str, *, as_of: str) -> Any:
        return self.get(key, as_of=as_of).value

    def versions(self, key: str) -> tuple[MasterDataRecord, ...]:
        return tuple(self._records.get(key, ()))

    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._records))

    def digest(self, *, as_of: str) -> str:
        """主数据摘要（用于与报备要素比对）。"""
        payload = {}
        for key in self.keys():
            try:
                payload[key] = self.get(key, as_of=as_of).value
            except ValidationError:
                payload[key] = None
        return hash_obj(payload)


# ======================================================================
# 报备
# ======================================================================
@dataclass(frozen=True)
class FilingElement:
    """一个报备要素。"""

    element_name: str
    value: Any
    master_data_key: str
    master_data_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "element_name": self.element_name,
            "value": self.value,
            "master_data_key": self.master_data_key,
            "master_data_version": self.master_data_version,
        }


@dataclass
class FilingReport:
    """程序化交易报备报告。"""

    report_id: str
    strategy_id: str
    tenant_id: str
    as_of: str
    elements: list[FilingElement] = field(default_factory=list)
    generated_at: str = field(default_factory=lambda: utc_now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "strategy_id": self.strategy_id,
            "tenant_id": self.tenant_id,
            "as_of": self.as_of,
            "elements": [e.to_dict() for e in self.elements],
            "generated_at": self.generated_at,
        }

    def element(self, name: str) -> FilingElement | None:
        for e in self.elements:
            if e.element_name == name:
                return e
        return None


class FilingReportBuilder:
    """从主数据生成报备要素（PRD 6.12）。

    **只从主数据取** —— 不接受任何"从文档抽取"的值。
    """

    #: 报备要素 → 主数据 key 的映射（显式常量，可审计）
    REQUIRED_ELEMENTS: dict[str, str] = {
        "strategy_name": "strategy.name",
        "account_id": "strategy.account_id",
        "algo_type": "strategy.algo_type",
        "trading_exchange": "strategy.exchange",
        "risk_control_person": "strategy.risk_contact",
        "max_order_rate": "strategy.max_order_rate",
        "universe": "strategy.universe",
    }

    def __init__(self, registry: MasterDataRegistry) -> None:
        self._registry = registry

    def build(
        self, *, strategy_id: str, tenant_id: str, as_of: str
    ) -> FilingReport:
        """生成报备报告。"""
        report = FilingReport(
            report_id=new_id("fil"),
            strategy_id=strategy_id,
            tenant_id=tenant_id,
            as_of=as_of,
        )
        for element_name, key in self.REQUIRED_ELEMENTS.items():
            record = self._registry.get(key, as_of=as_of)
            report.elements.append(
                FilingElement(
                    element_name=element_name,
                    value=record.value,
                    master_data_key=key,
                    master_data_version=record.version,
                )
            )
        return report

    def consistency_with_master_data(
        self, report: FilingReport
    ) -> tuple[bool, list[str]]:
        """报备要素与主数据一致率必须 100%（PRD 6.12 验收）。

        返回 ``(是否一致, 不一致的元素名列表)``。
        """
        mismatches: list[str] = []
        for element in report.elements:
            try:
                record = self._registry.get(element.master_data_key, as_of=report.as_of)
            except ValidationError:
                mismatches.append(element.element_name)
                continue
            if record.value != element.value:
                mismatches.append(element.element_name)
        return (not mismatches, mismatches)

    def missing_elements(self, report: FilingReport) -> list[str]:
        """缺失的必报要素。"""
        present = {e.element_name for e in report.elements}
        return [name for name in self.REQUIRED_ELEMENTS if name not in present]

    def assert_complete_and_consistent(self, report: FilingReport) -> None:
        missing = self.missing_elements(report)
        if missing:
            raise ValidationError(
                f"报备要素缺失: {missing}",
                reason_code=ReasonCode.MISSING_REQUIRED_FIELD,
                missing=missing,
            )
        consistent, mismatches = self.consistency_with_master_data(report)
        if not consistent:
            raise ValidationError(
                f"报备要素与主数据不一致: {mismatches}",
                reason_code=ReasonCode.SCHEMA_INVALID,
                mismatches=mismatches,
            )


# ======================================================================
# 条文锚点表（PRD 14.1）
# ======================================================================
@dataclass(frozen=True)
class ClauseAnchor:
    """条文锚点（由合规岗逐条核验录入）。"""

    clause_anchor: str
    rule_id: str
    rule_version: str
    effective_from: str
    verified_by: str
    active: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "clause_anchor": self.clause_anchor,
            "rule_id": self.rule_id,
            "rule_version": self.rule_version,
            "effective_from": self.effective_from,
            "verified_by": self.verified_by,
            "active": self.active,
        }


class ClauseAnchorTable:
    """条文锚点表。

    验收标准：**每个引用都能在表中命中且指向现行有效版本**（PRD 14.1）。
    """

    def __init__(self, anchors: Iterable[ClauseAnchor] = ()) -> None:
        self._anchors: dict[str, ClauseAnchor] = {}
        for a in anchors:
            self._anchors[a.clause_anchor] = a

    def add(self, anchor: ClauseAnchor) -> ClauseAnchor:
        self._anchors[anchor.clause_anchor] = anchor
        return anchor

    def lookup(self, clause_anchor: str) -> ClauseAnchor:
        anchor = self._anchors.get(clause_anchor)
        if anchor is None:
            raise ValidationError(
                f"条文锚点未登记: {clause_anchor}",
                reason_code=ReasonCode.CLAUSE_NOT_FOUND,
            )
        if not anchor.active:
            raise ValidationError(
                f"条文锚点已失效: {clause_anchor}",
                reason_code=ReasonCode.CLAUSE_NOT_FOUND,
            )
        return anchor

    def assert_active(self, clause_anchor: str) -> ClauseAnchor:
        return self.lookup(clause_anchor)

    def all_references_resolve(
        self, clause_anchors: Sequence[str]
    ) -> tuple[bool, list[str]]:
        """所有引用都能命中且指向现行有效版本。"""
        unresolved = []
        for ref in clause_anchors:
            try:
                self.lookup(ref)
            except ValidationError:
                unresolved.append(ref)
        return (not unresolved, unresolved)
