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

__all__ = ["ComplianceRule", "ComplianceAgent"]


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
    ) -> None:
        super().__init__(budget_limit=budget_limit)
        self._rules = {r.rule_id: r for r in rules}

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
        pack = self.build_evidence_pack(
            tenant_id=task.tenant_id,
            strategy_id=payload.get("strategy_id", "unknown"),
            rule_hits=hits,
            evidence=payload.get("evidence", {}),
            manual_items=self.default_manual_items(
                checked=payload.get("checked", ["参数集中度", "换手率", "标的范围"])
            ),
            risk_level="high" if hits else "low",
        )
        self._record_span(spans, self._span("compliance", hits=len(hits), ok=True))
        return pack
