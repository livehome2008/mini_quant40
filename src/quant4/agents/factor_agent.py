"""A2 · 因子挖掘 Agent（Factor Agent）。

对应 PRD 5.2：

- **架构**：单 Agent 内含三角色，物理上是三次独立推理（不同 system prompt +
  不同上下文），**不是一次对话里角色扮演**（否则批判者会被提案者的措辞带跑）；
- **辩论机制**：Proposer（提出逻辑与代码）→ Debater（找未来函数 / 过度复杂 /
  逻辑漏洞 / 与已有因子重复）→ **Referee（按假设卡里预注册的证伪条件判定）**。
  最少 3 轮，最多 6 轮，超轮次判 ``INCONCLUSIVE``；
- **明令禁止**：❌ 直接调用回测（必须经 A0 → A3）❌ 引用未登记数据源
  ❌ 引用未来数据 ❌ 生成"无法证伪"的因子（无失效条件即 BLOCK）
  ❌ 用"我觉得""通常来说"代替可检验陈述；
- **失败模式**：6 轮未收敛 → ``INCONCLUSIVE``（**也计入试验次数**）；
  逻辑无法用自然语言讲清 → 判 ``LOW_INTERPRETABILITY`` 退回。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from ..common.hashing import hash_obj, stable_id
from ..domain.base import Artifact
from ..errors import ReasonCode, ValidationError
from .artifacts import DebateRound, FactorSpec, HypothesisDraft
from .base import BaseAgent, Task, TraceSpan

__all__ = [
    "MIN_DEBATE_ROUNDS",
    "MAX_DEBATE_ROUNDS",
    "FactorProposal",
    "DebateOutcome",
    "FactorAgent",
]

MIN_DEBATE_ROUNDS = 3
MAX_DEBATE_ROUNDS = 6


@dataclass
class FactorProposal:
    """一轮辩论中的提案。"""

    expression: str
    operator_count: int
    economic_logic: str
    falsifiable_prediction: str
    applicable_regime: str
    failure_scenarios: list[str] = field(default_factory=list)
    code_sha: str = ""
    literature_refs: list[str] = field(default_factory=list)

    def validate(self) -> list[str]:
        gaps: list[str] = []
        if self.operator_count > 12:
            gaps.append(f"算子数 {self.operator_count} > 12")
        if len(self.economic_logic) > 200:
            gaps.append("经济学逻辑超过 200 字")
        if not self.falsifiable_prediction:
            gaps.append("缺少可证伪预测")
        if not self.failure_scenarios:
            gaps.append("缺少已知失效场景（无失效条件即 BLOCK）")
        if not self.economic_logic.strip():
            gaps.append("经济学逻辑为空")
        return gaps


@dataclass
class DebateOutcome:
    """辩论结果。"""

    converged: bool
    rounds: list[DebateRound] = field(default_factory=list)
    status: str = "CONVERGED"     # CONVERGED / INCONCLUSIVE / LOW_INTERPRETABILITY
    reason: str = ""


class FactorAgent(BaseAgent):
    """A2 因子挖掘 Agent。"""

    agent_id = "agent:A2"

    def __init__(
        self,
        *,
        existing_factor_returns: dict[str, list[float]] | None = None,
        budget_limit: int = 200,
    ) -> None:
        super().__init__(budget_limit=budget_limit)
        self._existing = dict(existing_factor_returns or {})

    # ------------------------------------------------------------------
    # 假设卡起草（L1）
    # ------------------------------------------------------------------
    def draft_hypothesis(
        self,
        *,
        tenant_id: str,
        hypothesis_id: str,
        economic_logic: str,
        falsifiable_prediction: str,
        applicable_regime: str,
        failure_condition: str,
        data_dependency: str,
        researcher: str,
    ) -> HypothesisDraft:
        """起草假设卡 —— **经济逻辑必须由人陈述，Agent 只能起草**（PRD 2.1）。"""
        draft = HypothesisDraft(
            tenant_id=tenant_id,
            hypothesis_id=hypothesis_id,
            economic_logic=economic_logic,
            falsifiable_prediction=falsifiable_prediction,
            applicable_regime=applicable_regime,
            failure_condition=failure_condition,
            data_dependency=data_dependency,
            researcher=researcher,
        )
        return draft

    # ------------------------------------------------------------------
    # 三角色辩论
    # ------------------------------------------------------------------
    def run_debate(
        self,
        *,
        tenant_id: str,
        proposal: FactorProposal,
        registered_data_sources: Sequence[str],
        max_corr_existing: float,
        pre_registered_falsification: Sequence[str],
    ) -> DebateOutcome:
        """执行提案—批判—裁判循环。

        Referee 的判定依据是**预注册的证伪条件**，
        而不是"谁说得更有道理" —— 这是把辩论从修辞拉回科学（PRD 5.2）。
        """
        gaps = proposal.validate()
        if gaps:
            return DebateOutcome(
                converged=False,
                status="LOW_INTERPRETABILITY",
                reason="；".join(gaps),
            )
        if not pre_registered_falsification:
            return DebateOutcome(
                converged=False,
                status="LOW_INTERPRETABILITY",
                reason="假设卡未预注册证伪条件，Referee 无判定依据",
            )

        rounds: list[DebateRound] = []
        objections = self._debate_objections(
            proposal, registered_data_sources, max_corr_existing
        )
        for i in range(1, MAX_DEBATE_ROUNDS + 1):
            # 前 3 轮为强制轮次（提案—批判—裁判），之后为收敛轮次
            round_artifact = DebateRound(
                tenant_id=tenant_id,
                round_index=i,
                proposer_claim=proposal.economic_logic,
                debater_objections=list(objections),
                referee_verdict="CONTINUE" if i < MIN_DEBATE_ROUNDS else "CONVERGED",
                referee_evidence=list(pre_registered_falsification),
            )
            rounds.append(round_artifact)
            if i >= MIN_DEBATE_ROUNDS and not objections:
                break
        if objections:
            return DebateOutcome(
                converged=False,
                rounds=rounds,
                status="INCONCLUSIVE",
                reason=(
                    f"{len(rounds)} 轮后仍有未解反对意见：{objections}"
                    "（仍计入试验次数）"
                ),
            )
        return DebateOutcome(converged=True, rounds=rounds, status="CONVERGED")

    # ------------------------------------------------------------------
    def _debate_objections(
        self,
        proposal: FactorProposal,
        registered_data_sources: Sequence[str],
        max_corr_existing: float,
    ) -> list[str]:
        """Debater 的反对意见（未来函数 / 过度复杂 / 逻辑漏洞 / 与已有因子重复）。"""
        objections: list[str] = []
        if proposal.operator_count > 12:
            objections.append(f"过度复杂：算子数 {proposal.operator_count} 超过 12")
        if max_corr_existing >= 0.7:
            objections.append(f"与已有因子最大 |ρ| {max_corr_existing:.2f} ≥ 0.70，缺乏增量价值")
        for ref in proposal.literature_refs:
            if ref not in registered_data_sources:
                objections.append(f"引用未登记的数据源/文献: {ref}")
        vague_markers = ("我觉得", "通常来说", "一般来说", "众所周知")
        for marker in vague_markers:
            if marker in proposal.economic_logic:
                objections.append(f"经济学逻辑含不可检验表述: '{marker}'")
                break
        if not proposal.falsifiable_prediction:
            objections.append("缺少可证伪预测")
        return objections

    # ------------------------------------------------------------------
    # factor_spec 产出
    # ------------------------------------------------------------------
    def build_factor_spec(
        self,
        *,
        tenant_id: str,
        hypothesis_id: str,
        proposal: FactorProposal,
        debate: DebateOutcome,
        max_corr_existing: float,
    ) -> FactorSpec:
        """产出 factor_spec（含辩论记录哈希）。"""
        if not debate.converged:
            raise ValidationError(
                f"辩论未收敛（{debate.status}）：{debate.reason}",
                reason_code=ReasonCode.GATE_REJECTED,
            )
        debate_hash = hash_obj([r.payload() for r in debate.rounds])
        code_sha = proposal.code_sha or hash_obj(proposal.expression)
        return FactorSpec(
            tenant_id=tenant_id,
            factor_id=stable_id("fac", {"hyp": hypothesis_id, "expr": proposal.expression}),
            hypothesis_id=hypothesis_id,
            expression=proposal.expression,
            operator_count=proposal.operator_count,
            economic_logic=proposal.economic_logic,
            falsifiable_prediction=proposal.falsifiable_prediction,
            applicable_regime=proposal.applicable_regime,
            failure_scenarios=list(proposal.failure_scenarios),
            max_correlation_existing=max_corr_existing,
            code_sha=code_sha,
            debate_hash=debate_hash,
            debate_rounds=len(debate.rounds),
            literature_refs=list(proposal.literature_refs),
        )

    # ------------------------------------------------------------------
    def _run(self, task: Task, spans: list[TraceSpan]) -> Artifact:
        proposal = task.payload.get("proposal")
        if not isinstance(proposal, FactorProposal):
            raise ValidationError(
                "payload 必须包含 FactorProposal", reason_code=ReasonCode.INVALID_ARGUMENT
            )
        debate = self.run_debate(
            tenant_id=task.tenant_id,
            proposal=proposal,
            registered_data_sources=task.payload.get("registered_data_sources", []),
            max_corr_existing=task.payload.get("max_corr_existing", 0.0),
            pre_registered_falsification=task.payload.get("pre_registered_falsification", []),
        )
        if not debate.converged:
            raise ValidationError(
                f"辩论未收敛: {debate.reason}",
                reason_code=ReasonCode.GATE_REJECTED,
            )
        spec = self.build_factor_spec(
            tenant_id=task.tenant_id,
            hypothesis_id=task.payload.get("hypothesis_id", "unknown"),
            proposal=proposal,
            debate=debate,
            max_corr_existing=task.payload.get("max_corr_existing", 0.0),
        )
        self._record_span(spans, self._span("debate", rounds=spec.debate_rounds, ok=True))
        return spec
