"""A0 · 冲突裁决（Conflict Resolution）。

对应 PRD 5.10：

> **冲突裁决**（如 A2 与 A4 结论矛盾时召集复议）
> **输出工件**：`conflict_resolution`（矛盾时必须显式记录双方证据，不允许"综合一下"）
> **验收指标**：冲突裁决记录完整 100%

## 为什么不直接把"两边意见"合成一个结论

这是整个模块最核心的一条纪律。

A2（因子挖掘）说"这个因子好"，A4（风险归因）说"这个因子带来的
收益全来自行业暴露" —— 这两个结论**都可能是对的**，
但它们**不能被平均**成"因子效果中等"。

平均掉的不是数字，是**可追溯性**：
三个月后回看，你没法知道当初是采信了哪一方、
放弃了哪一方、依据是什么。

所以裁决结果**必须**是下列四者之一，且**必须**留下双方的原始证据：

| 裁决 | 含义 |
|---|---|
| `accept_a` | 采信 A |
| `accept_b` | 采信 B |
| `reject_both` | 双方都不成立（需要重新做） |
| `escalate` | 升级人工（投委会/合规官） |

**没有 `compromise` 这一档** —— 这是刻意的。
"综合一下"听起来公平，但两边证据强度不对等时，
折中等于让较弱的一方借较强的一方过关。

## 证据必须可核验，不能是自由文本

裁决记录里写"证据 A 显示信号强"没有意义 ——
三个月后没人能验证这句话。

所以每条证据必须绑定到一个**工件 ID**（可回查证据账本），
并带上**类型**和**关键量值**：

    {
        "artifact_id": "backtest_report_xxx",   # 可回查
        "evidence_type": "backtest",             # 机器可校验
        "claim": "IS Sharpe 2.1, OOS 0.4",
        "metrics": {"is_sharpe": 2.1, "oos_sharpe": 0.4},
    }

`evidence_type` 是**受控词表** —— 因为裁决的下一步动作
（要不要升级、要不要补证据）依赖证据类型，
自由文本没法驱动这个判断。

## A0 依然不持有凭证

冲突裁决听起来像"权力"，但 A0 拿到的是**证据引用**，不是凭证。
裁决记录本身也是**只读工件**，不触发任何动作 ——
要动手必须走 Harness 门禁。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Sequence

from ..common.hashing import stable_id
from ..domain.base import Artifact
from ..errors import ReasonCode, ValidationError

__all__ = [
    "ResolutionOutcome",
    "EvidenceType",
    "ConflictEvidence",
    "ConflictPosition",
    "ConflictCase",
    "ConflictAdjudication",
    "ConflictRegistry",
]


class ResolutionOutcome(str, Enum):
    """裁决结果。

    **刻意不提供 `compromise`** —— 见模块文档。
    """

    ACCEPT_A = "accept_a"
    ACCEPT_B = "accept_b"
    REJECT_BOTH = "reject_both"
    ESCALATE = "escalate"

    @property
    def requires_human(self) -> bool:
        """是否必须升级人工（投委会 / 合规官）。"""
        return self is ResolutionOutcome.ESCALATE


class EvidenceType(str, Enum):
    """证据类型（受控词表）。

    裁决的下一步动作依赖证据类型，所以不能用自由文本 ——
    否则"要不要升级人工"这个判断就变成了 LLM 自由裁量。
    """

    BACKTEST = "backtest"
    RISK_ATTRIBUTION = "risk_attribution"
    HOLDOUT = "holdout"
    REPRODUCIBILITY = "reproducibility"
    COMPLIANCE = "compliance"
    CAPACITY = "capacity"
    DATA_QUALITY = "data_quality"


#: 证据类型 → 权重（用于判断"哪一方证据更强"）
#:
#: 权重的含义是"这类证据在技术争议中的说服力"，
#: 不是"谁说了算" —— 权重只用于**建议**，最终裁决仍由人工/流程决定。
EVIDENCE_WEIGHTS: dict[EvidenceType, float] = {
    EvidenceType.BACKTEST: 1.0,
    EvidenceType.RISK_ATTRIBUTION: 1.0,
    EvidenceType.HOLDOUT: 1.2,
    EvidenceType.REPRODUCIBILITY: 1.2,
    EvidenceType.COMPLIANCE: 1.5,     # 合规问题没有"折中"
    EvidenceType.CAPACITY: 0.8,
    EvidenceType.DATA_QUALITY: 0.8,
}


@dataclass(frozen=True)
class ConflictEvidence:
    """一条冲突证据。

    ``artifact_id`` 必须能在证据账本里回查到 ——
    这是"取证取代自证"在冲突裁决场景的落地。
    """

    artifact_id: str
    evidence_type: EvidenceType
    claim: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.artifact_id:
            raise ValidationError(
                "冲突证据必须绑定可回查的工件 ID（取证取代自证）",
                reason_code=ReasonCode.MISSING_REQUIRED_FIELD,
            )
        if not self.claim:
            raise ValidationError(
                "冲突证据必须写明主张（claim），不能只有工件 ID",
                reason_code=ReasonCode.MISSING_REQUIRED_FIELD,
            )

    @property
    def weight(self) -> float:
        return EVIDENCE_WEIGHTS.get(self.evidence_type, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "evidence_type": self.evidence_type.value,
            "claim": str(self.claim),
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ConflictEvidence":
        return cls(
            artifact_id=payload["artifact_id"],
            evidence_type=EvidenceType(payload["evidence_type"]),
            claim=str(payload["claim"]),
            metrics=dict(payload.get("metrics", {})),
        )


@dataclass(frozen=True)
class ConflictPosition:
    """冲突的一方立场。

    ``agent_id`` 说明是谁主张的 —— 因为"谁说的"影响证据的可信度评估，
    比如 A2 自己说"我的因子好" vs A4 说"这个因子收益都来自行业暴露"。
    """

    agent_id: str
    position: str
    evidence: tuple[ConflictEvidence, ...] = ()

    def __post_init__(self) -> None:
        if not self.agent_id:
            raise ValidationError(
                "冲突立场必须标明提出方（agent_id）",
                reason_code=ReasonCode.MISSING_REQUIRED_FIELD,
            )
        if not self.position:
            raise ValidationError(
                "冲突立场必须有明确主张，不能为空",
                reason_code=ReasonCode.MISSING_REQUIRED_FIELD,
            )
        if not self.evidence:
            raise ValidationError(
                f"{self.agent_id} 的立场必须附带证据（PRD 5.10：不允许'综合一下'）",
                reason_code=ReasonCode.MISSING_REQUIRED_FIELD,
            )

    @property
    def evidence_score(self) -> float:
        """证据强度之和（仅用于**建议**，不自动裁决）。"""
        return sum(e.weight for e in self.evidence)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "position": self.position,
            "evidence": [e.to_dict() for e in self.evidence],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ConflictPosition":
        return cls(
            agent_id=payload["agent_id"],
            position=payload["position"],
            evidence=tuple(
                ConflictEvidence.from_dict(e) for e in payload.get("evidence", [])
            ),
        )


@dataclass(frozen=True)
class ConflictCase:
    """一个待裁决的冲突。"""

    conflict_id: str
    tenant_id: str
    topic: str
    position_a: ConflictPosition
    position_b: ConflictPosition

    def to_dict(self) -> dict[str, Any]:
        return {
            "conflict_id": self.conflict_id,
            "tenant_id": self.tenant_id,
            "topic": self.topic,
            "position_a": self.position_a.to_dict(),
            "position_b": self.position_b.to_dict(),
        }


@dataclass(frozen=True)
class ConflictAdjudication:
    """裁决结果。

    **关键**：``rejected_evidence`` 记录被否决的证据 ——
    只记"采信了谁"是不够的，
    放弃哪一方、依据什么，也必须留痕。
    """

    conflict_id: str
    tenant_id: str
    outcome: ResolutionOutcome
    winner_agent_id: str | None
    reasoning: str
    accepted_evidence: tuple[ConflictEvidence, ...] = ()
    rejected_evidence: tuple[ConflictEvidence, ...] = ()
    follow_up: str | None = None
    escalated_to: str | None = None
    #: 提交裁决时的证据总数（由登记簿填写）
    #:
    #: 用来验证**一份证据都没丢** —— 这是"记录完整"的真正含义。
    #: 光看 accepted/rejected 两个桶非空是不够的：
    #: reject_both 时全部证据都在 rejected 里，
    #: escalate 时全部都在 accepted 里，两个桶的分布不同但都不能丢。
    evidence_total: int = 0

    def __post_init__(self) -> None:
        if not self.reasoning:
            raise ValidationError(
                "裁决必须写明理由（不允许无理由裁决）",
                reason_code=ReasonCode.MISSING_REQUIRED_FIELD,
            )
        if self.outcome is ResolutionOutcome.ESCALATE and not self.escalated_to:
            raise ValidationError(
                "升级人工必须指定接收方",
                reason_code=ReasonCode.MISSING_REQUIRED_FIELD,
            )
        if self.outcome in (
            ResolutionOutcome.ACCEPT_A, ResolutionOutcome.ACCEPT_B
        ) and not self.winner_agent_id:
            raise ValidationError(
                "采信一方必须标明赢家",
                reason_code=ReasonCode.MISSING_REQUIRED_FIELD,
            )
        if (
            not self.accepted_evidence
            and self.outcome not in (
                ResolutionOutcome.ESCALATE, ResolutionOutcome.REJECT_BOTH
            )
        ):
            raise ValidationError(
                "裁决必须保留被采信的证据",
                reason_code=ReasonCode.MISSING_REQUIRED_FIELD,
            )
        # reject_both / escalate 都必须**有证据留存** ——
        # "双方都不够格"和"升级人工"同样要有依据，不能是空口判断。
        if not self.accepted_evidence and not self.rejected_evidence:
            raise ValidationError(
                "裁决必须保留证据（哪怕双方都不采信，也要留下判断依据）",
                reason_code=ReasonCode.MISSING_REQUIRED_FIELD,
            )

    @property
    def complete(self) -> bool:
        """记录完整性（PRD 5.10：冲突裁决记录完整 100%）。

        完整性 = **提交时有多少条证据，现在就有多少条**。
        一条都不能少。

        刻意不用"两个桶都非空"来判断：
        - reject_both 时全部证据在 rejected 桶，accepted 桶是空的；
        - escalate 时全部证据在 accepted 桶（作为升级材料）。

        两种都是完整的，但按"桶非空"判都会误报不完整。
        """
        retained = len(self.accepted_evidence) + len(self.rejected_evidence)
        if self.evidence_total <= 0:
            return retained > 0
        return retained == self.evidence_total

    def to_dict(self) -> dict[str, Any]:
        return {
            "conflict_id": self.conflict_id,
            "tenant_id": self.tenant_id,
            "outcome": self.outcome.value,
            "winner_agent_id": self.winner_agent_id,
            "reasoning": self.reasoning,
            "accepted_evidence": [e.to_dict() for e in self.accepted_evidence],
            "rejected_evidence": [e.to_dict() for e in self.rejected_evidence],
            "follow_up": self.follow_up,
            "escalated_to": self.escalated_to,
        }


class ConflictRegistry:
    """冲突裁决登记簿。

    A0 用它记录每一次裁决，供审计与重放。
    """

    def __init__(self) -> None:
        self._adjudications: dict[str, ConflictAdjudication] = {}
        self._cases: dict[str, ConflictCase] = {}

    # ------------------------------------------------------------------
    def register(self, case: ConflictCase) -> None:
        """登记一个待裁决冲突。"""
        if case.conflict_id in self._cases:
            raise ValidationError(
                f"冲突 {case.conflict_id} 已登记",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        self._cases[case.conflict_id] = case

    # ------------------------------------------------------------------
    def adjudicate(
        self,
        *,
        conflict_id: str,
        outcome: ResolutionOutcome,
        reasoning: str,
        follow_up: str | None = None,
        escalated_to: str | None = None,
        winner_agent_id: str | None = None,
    ) -> ConflictAdjudication:
        """执行裁决。

        **裁决本身不做判断** —— 调用方已经知道要采信谁。
        本方法负责的是**把裁决记录完整**：把双方的证据
        按采信/否决分装好，一份都不能丢。
        """
        case = self._cases.get(conflict_id)
        if case is None:
            raise ValidationError(
                f"冲突 {conflict_id} 未登记",
                reason_code=ReasonCode.NOT_FOUND,
            )

        if outcome in (ResolutionOutcome.ACCEPT_A, ResolutionOutcome.ACCEPT_B):
            winner = winner_agent_id or (
                case.position_a.agent_id
                if outcome is ResolutionOutcome.ACCEPT_A
                else case.position_b.agent_id
            )
            if winner not in (
                case.position_a.agent_id, case.position_b.agent_id
            ):
                raise ValidationError(
                    f"赢家 {winner} 不是冲突当事方",
                    reason_code=ReasonCode.INVALID_ARGUMENT,
                )
        else:
            winner = None

        accepted, rejected = self._partition_evidence(
            case, outcome, winner_agent_id=winner
        )

        adjudication = ConflictAdjudication(
            conflict_id=conflict_id,
            tenant_id=case.tenant_id,
            outcome=outcome,
            winner_agent_id=winner,
            reasoning=reasoning,
            accepted_evidence=accepted,
            rejected_evidence=rejected,
            follow_up=follow_up,
            escalated_to=escalated_to,
            evidence_total=len(case.position_a.evidence)
            + len(case.position_b.evidence),
        )
        self._adjudications[conflict_id] = adjudication
        return adjudication

    # ------------------------------------------------------------------
    def _partition_evidence(
        self,
        case: ConflictCase,
        outcome: ResolutionOutcome,
        *,
        winner_agent_id: str | None,
    ) -> tuple[tuple[ConflictEvidence, ...], tuple[ConflictEvidence, ...]]:
        """把双方证据按采信/否决分装。

        ``REJECT_BOTH`` 和 ``ESCALATE`` 的处理不同：
        - REJECT_BOTH：双方的证据都是**不足**，但仍然要保留 ——
          因为"我们认为双方都不够格"这个判断本身要有依据；
        - ESCALATE：证据**待定**，但仍要保留 ——
          升级的时候要带着材料，不能只带结论。
        """
        a_evidence = case.position_a.evidence
        b_evidence = case.position_b.evidence

        if outcome is ResolutionOutcome.ACCEPT_A:
            return a_evidence, b_evidence
        if outcome is ResolutionOutcome.ACCEPT_B:
            return b_evidence, a_evidence
        if outcome is ResolutionOutcome.REJECT_BOTH:
            # 双方都保留在 rejected 里 —— 一份都不能丢
            return (), a_evidence + b_evidence
        # ESCALATE：证据待定，全部保留在 accepted（作为升级材料）
        return a_evidence + b_evidence, ()

    # ------------------------------------------------------------------
    @property
    def adjudications(self) -> tuple[ConflictAdjudication, ...]:
        return tuple(self._adjudications.values())

    @property
    def cases(self) -> tuple[ConflictCase, ...]:
        """已登记的**全部**冲突（按登记顺序）。

        审计需要看到"登记过但还没裁决"的冲突 ——
        只有 :meth:`get_case` 按 ID 查是不够的。
        """
        return tuple(self._cases.values())

    def get(self, conflict_id: str) -> ConflictAdjudication:
        adj = self._adjudications.get(conflict_id)
        if adj is None:
            raise ValidationError(
                f"冲突 {conflict_id} 尚未裁决",
                reason_code=ReasonCode.NOT_FOUND,
            )
        return adj

    def get_case(self, conflict_id: str) -> ConflictCase:
        case = self._cases.get(conflict_id)
        if case is None:
            raise ValidationError(
                f"冲突 {conflict_id} 未登记",
                reason_code=ReasonCode.NOT_FOUND,
            )
        return case

    def completeness_rate(self) -> float:
        """记录完整率（PRD 5.10：100%）。"""
        if not self._adjudications:
            return 1.0
        complete = sum(1 for a in self._adjudications.values() if a.complete)
        return complete / len(self._adjudications)


# ======================================================================
# 建议器（不代替裁决）
# ======================================================================
def suggest_outcome(case: ConflictCase) -> tuple[ResolutionOutcome, str]:
    """基于证据强度给出**建议**裁决。

    **这不是裁决** —— 它只提供一个默认倾向和理由，
    最终裁决必须由人或流程显式做出。

    三条规则：

    1. **合规优先** —— 只要有一方提出合规类证据且另一方没有，
       合规问题没有折中余地，直接建议 ``escalate``；
    2. **证据强度对比** —— 分数明显不同时建议采信强者；
    3. **势均力敌** —— 分数接近时不猜，升级人工。
    """
    a_score = case.position_a.evidence_score
    b_score = case.position_b.evidence_score

    a_compliance = any(
        e.evidence_type is EvidenceType.COMPLIANCE for e in case.position_a.evidence
    )
    b_compliance = any(
        e.evidence_type is EvidenceType.COMPLIANCE for e in case.position_b.evidence
    )
    if a_compliance != b_compliance:
        side = "A" if a_compliance else "B"
        return (
            ResolutionOutcome.ESCALATE,
            f"一方提出合规类证据（{side}）—— 合规问题无折中余地，升级处理",
        )

    if a_score > b_score * 1.2:
        return (
            ResolutionOutcome.ACCEPT_A,
            f"证据强度 A={a_score:.1f} 明显高于 B={b_score:.1f}，建议采信 A",
        )
    if b_score > a_score * 1.2:
        return (
            ResolutionOutcome.ACCEPT_B,
            f"证据强度 B={b_score:.1f} 明显高于 A={a_score:.1f}，建议采信 B",
        )
    return (
        ResolutionOutcome.ESCALATE,
        f"证据强度接近（A={a_score:.1f}, B={b_score:.1f}），不猜，升级人工",
    )
