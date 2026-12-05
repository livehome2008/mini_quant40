"""A6 · 合规 Agent（Compliance Agent）。

对应 PRD 5.6：

- 职责：合规条款检索（**必须引用现行有效版本**）；交易行为与策略参数合规检查；
  持仓与交易限制校验；证据包生成；**把人工复核项明确列出**；
- **规则版本化**：每条规则带 ``clause_anchor`` + ``rule_version``；
  规则更新时自动标记受影响的策略；
- **签字权在合规官，不在 AI**（Q-7）。Agent 只生成证据包；
- **明令禁止**：❌ 用 AI 判断替代合规官判断 ❌ 遗漏"待人工确认"项
  ❌ 引用已失效规则版本 ❌ 在合规通过前生成 Order Spec。

**"待人工确认项不允许为空"** —— 即使全部检查通过，也必须列出
"已确认无风险"的检查项，否则 Agent 就有了"漏写"的空隙。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from ..common.hashing import stable_id
from ..domain.base import Artifact
from ..errors import ReasonCode, ValidationError
from .artifacts import ComplianceEvidencePack, RuleHit
from .base import BaseAgent, Task, TraceSpan
from .compliance_patterns import (
    DetectionHit,
    OrderEvent,
    PatternDetector,
    RelatedAccountMap,
)

__all__ = [
    "ComplianceRule",
    "ComplianceAgent",
    "PatternDetector",
    "OrderEvent",
    "RelatedAccountMap",
    "DetectionHit",
]


@dataclass(frozen=True)
class ComplianceRule:
    """合规规则（版本化 + 条款锚点）。"""

    rule_id: str
    clause_anchor: str
    version: str
    effective_from: str
    severity: str            # high / medium / low
    description: str
    active: bool = True


class ComplianceAgent(BaseAgent):
    """A6 合规 Agent。"""

    agent_id = "agent:A6"

    def __init__(
        self,
        *,
        rules: Sequence[ComplianceRule] = (),
        budget_limit: int = 200,
        pattern_detector: PatternDetector | None = None,
        related_accounts: RelatedAccountMap | None = None,
    ) -> None:
        super().__init__(budget_limit=budget_limit)
        self._rules = {r.rule_id: r for r in rules}
        #: 违规模式检测器（PRD 5.6 审什么 ①：六类交易行为）
        self._detector = pattern_detector or PatternDetector(
            related_accounts=related_accounts
        )

    # ------------------------------------------------------------------
    def active_rules(self) -> tuple[ComplianceRule, ...]:
        return tuple(r for r in self._rules.values() if r.active)

    def lookup_rule(self, rule_id: str) -> ComplianceRule:
        rule = self._rules.get(rule_id)
        if rule is None:
            raise ValidationError(
                f"规则不存在: {rule_id}", reason_code=ReasonCode.CLAUSE_NOT_FOUND
            )
        if not rule.active:
            raise ValidationError(
                f"规则已失效: {rule_id}（版本 {rule.version}）",
                reason_code=ReasonCode.CLAUSE_NOT_FOUND,
            )
        return rule

    # ------------------------------------------------------------------
    def build_rule_hit(
        self,
        *,
        tenant_id: str,
        rule_id: str,
        evidence_refs: Sequence[str],
    ) -> RuleHit:
        """构造规则命中（必须带条款锚点与版本）。"""
        rule = self.lookup_rule(rule_id)
        return RuleHit(
            tenant_id=tenant_id,
            rule_id=rule.rule_id,
            clause_anchor=rule.clause_anchor,
            rule_version=rule.version,
            severity=rule.severity,
            evidence_refs=list(evidence_refs),
            description=rule.description,
        )

    # ------------------------------------------------------------------
    def check_parameters(
        self,
        *,
        tenant_id: str,
        params: dict[str, Any],
        rules: Sequence[ComplianceRule] = (),
    ) -> list[RuleHit]:
        """策略参数合规检查（确定性查表）。"""
        hits: list[RuleHit] = []
        for rule in rules or self.active_rules():
            if rule.rule_id == "max_turnover" and params.get("annual_turnover", 0) > 15:
                hits.append(self.build_rule_hit(
                    tenant_id=tenant_id,
                    rule_id=rule.rule_id,
                    evidence_refs=[f"annual_turnover={params['annual_turnover']}"],
                ))
            if rule.rule_id == "max_single_stock_weight" and params.get("max_weight", 0) > 0.10:
                hits.append(self.build_rule_hit(
                    tenant_id=tenant_id,
                    rule_id=rule.rule_id,
                    evidence_refs=[f"max_weight={params['max_weight']}"],
                ))
            if rule.rule_id == "no_st_trading" and params.get("include_st", False):
                hits.append(self.build_rule_hit(
                    tenant_id=tenant_id,
                    rule_id=rule.rule_id,
                    evidence_refs=["include_st=True"],
                ))
        return hits

    # ------------------------------------------------------------------
    def build_evidence_pack(
        self,
        *,
        tenant_id: str,
        strategy_id: str,
        rule_hits: Sequence[RuleHit],
        evidence: dict[str, Any],
        manual_items: Sequence[str],
        risk_level: str = "low",
    ) -> ComplianceEvidencePack:
        """生成合规证据包。"""
        return ComplianceEvidencePack(
            tenant_id=tenant_id,
            strategy_id=strategy_id,
            rule_hits=list(rule_hits),
            evidence=dict(evidence),
            risk_level=risk_level,
            manual_items=list(manual_items),
        )

    # ------------------------------------------------------------------
    def detect_patterns(
        self,
        *,
        tenant_id: str,
        events: Sequence[OrderEvent | dict[str, Any]],
        strategy_id: str = "",
    ) -> list[RuleHit]:
        """**交易行为模式检测**（PRD 5.6 审什么 ①）。

        六类违规模式：自成交 / 对倒 / 拉抬打压 / 频繁撤单 / 尾盘异动 / 关联账户。

        **检测结果转成 ``RuleHit``** 而不是另一套工件 —— 因为证据包
        只能装一种命中列表（PRD 5.6 输出工件①"规则命中清单"）。
        拆成两套会让合规官需要看两个地方。

        严重级映射：HIGH/MEDIUM 直接映射，LOW 降为 low 并**必须进人工确认项**
        —— 关联账户活动本身不一定是违规，是**需要人工确认的线索**。
        """
        hits = self._detector.detect(events)
        rule_hits: list[RuleHit] = []
        for hit in hits:
            rule_hits.append(RuleHit(
                tenant_id=tenant_id,
                rule_id=f"pattern:{hit.pattern.value}",
                clause_anchor=hit.clause_anchor,
                rule_version="1.0",
                severity=hit.severity.value,
                evidence_refs=list(hit.evidence_refs),
                description=(
                    f"{hit.detail}"
                    f"（实测 {hit.observed:.6g} / 阈值 {hit.threshold:.6g}）"
                    if hit.quantified else hit.detail
                ),
            ))
        return rule_hits

    # ------------------------------------------------------------------
    def pattern_coverage(
        self,
        events: Sequence[OrderEvent | dict[str, Any]],
    ) -> dict[str, Any]:
        """各类模式的**可检测性**报告。

        **不能检测 ≠ 没有违规** —— 这个区分必须显式，
        否则合规官会把"未检测到"误读为"不存在"。
        """
        return self._detector.coverage_report(events)

    # ------------------------------------------------------------------
    def default_manual_items(self, *, checked: Sequence[str]) -> list[str]:
        """生成"已确认无风险"的检查项（避免空列表漏洞）。"""
        items = [f"已确认无风险：{c}" for c in checked]
        if not items:
            items = ["已确认无风险：策略参数未触发任何登记规则的限制阈值"]
        return items

    # ------------------------------------------------------------------
    def _run(self, task: Task, spans: list[TraceSpan]) -> Artifact:
        payload = task.payload
        hits = self.check_parameters(
            tenant_id=task.tenant_id,
            params=payload.get("params", {}),
        )
        # 交易行为模式检测（PRD 5.6 审什么 ①）
        pattern_hits: list[RuleHit] = []
        events = payload.get("events")
        if events:
            pattern_hits = self.detect_patterns(
                tenant_id=task.tenant_id,
                events=events,
                strategy_id=payload.get("strategy_id", ""),
            )
        all_hits = list(hits) + list(pattern_hits)
        manual_items = self.default_manual_items(
            checked=payload.get("checked", ["参数集中度", "换手率", "标的范围"])
        )
        # LOW 级命中（如关联账户活动）必须进人工确认项 ——
        # 它本身不一定是违规，是需要人看一眼的线索。
        for hit in pattern_hits:
            if hit.severity == "low":
                manual_items.append(
                    f"待人工确认：{hit.rule_id} —— {hit.description}"
                )
        pack = self.build_evidence_pack(
            tenant_id=task.tenant_id,
            strategy_id=payload.get("strategy_id", "unknown"),
            rule_hits=all_hits,
            evidence=payload.get("evidence", {}),
            manual_items=manual_items,
            risk_level="high" if any(
                h.severity == "high" for h in all_hits
            ) else ("medium" if all_hits else "low"),
        )
        self._record_span(
            spans,
            self._span(
                "compliance",
                hits=len(all_hits),
                pattern_hits=len(pattern_hits),
                ok=True,
            ),
        )
        return pack
