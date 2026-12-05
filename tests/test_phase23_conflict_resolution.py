"""A0 冲突裁决测试（PRD 5.10）。

核心命题：
- **不折中** —— 只有 accept_a / accept_b / reject_both / escalate 四档，
  没有"综合一下"；
- **双方证据都要留痕** —— 只记赢家证据 = 记录不完整；
- **证据必须可核验** —— 绑定工件 ID + 受控类型，不能是自由文本；
- **A0 不持凭证** —— 裁决只产生记录，不触发动作。
"""

from __future__ import annotations

import pytest

from quant4.agents.conflict_resolution import (
    EVIDENCE_WEIGHTS,
    ConflictAdjudication,
    ConflictCase,
    ConflictEvidence,
    ConflictPosition,
    ConflictRegistry,
    EvidenceType,
    ResolutionOutcome,
    suggest_outcome,
)
from quant4.agents.orchestrator import Orchestrator
from quant4.errors import ReasonCode, ValidationError


def _ev(artifact_id: str, etype=EvidenceType.BACKTEST, claim="证据", **metrics):
    return ConflictEvidence(
        artifact_id=artifact_id,
        evidence_type=etype,
        claim=claim,
        metrics=metrics,
    )


def _pos_a(*evidence):
    return ConflictPosition(
        agent_id="A2",
        position="因子有效",
        evidence=tuple(evidence) or (_ev("bt1"),),
    )


def _pos_b(*evidence):
    return ConflictPosition(
        agent_id="A4",
        position="收益来自行业暴露",
        evidence=tuple(evidence) or (_ev("ra1", EvidenceType.RISK_ATTRIBUTION),),
    )


# ======================================================================
# 裁决结果：没有折中档
# ======================================================================
class TestResolutionOutcomes:
    def test_no_compromise_outcome(self) -> None:
        """**刻意不提供 compromise** —— 折中会让弱证据借强证据过关。"""
        values = {o.value for o in ResolutionOutcome}
        assert values == {"accept_a", "accept_b", "reject_both", "escalate"}
        assert "compromise" not in values
        assert "average" not in values
        assert "both" not in values

    def test_escalate_requires_human(self) -> None:
        assert ResolutionOutcome.ESCALATE.requires_human is True
        assert ResolutionOutcome.ACCEPT_A.requires_human is False
        assert ResolutionOutcome.REJECT_BOTH.requires_human is False


# ======================================================================
# 证据：必须可核验
# ======================================================================
class TestEvidenceRequirements:
    def test_artifact_id_required(self) -> None:
        """证据必须绑定可回查的工件 ID。"""
        with pytest.raises(ValidationError) as e:
            ConflictEvidence(
                artifact_id="",
                evidence_type=EvidenceType.BACKTEST,
                claim="x",
            )
        assert e.value.reason_code == ReasonCode.MISSING_REQUIRED_FIELD

    def test_claim_required(self) -> None:
        """只有工件 ID 没有主张，等于没证据。"""
        with pytest.raises(ValidationError):
            ConflictEvidence(
                artifact_id="bt1",
                evidence_type=EvidenceType.BACKTEST,
                claim="",
            )

    def test_metrics_preserved(self) -> None:
        """关键量值要留着 —— 三个月后要能核对。"""
        ev = _ev("bt1", claim="Sharpe 2.1", is_sharpe=2.1, oos_sharpe=0.4)
        assert ev.metrics["is_sharpe"] == 2.1
        assert ev.metrics["oos_sharpe"] == 0.4

    def test_evidence_type_is_controlled_vocab(self) -> None:
        """证据类型是枚举，不能是自由文本。"""
        with pytest.raises(ValueError):
            EvidenceType("随便写点什么")

    def test_compliance_evidence_has_highest_weight(self) -> None:
        """合规类证据权重最高 —— 合规问题没有折中余地。"""
        assert EVIDENCE_WEIGHTS[EvidenceType.COMPLIANCE] == max(
            EVIDENCE_WEIGHTS.values()
        )


class TestPositionRequirements:
    def test_agent_id_required(self) -> None:
        with pytest.raises(ValidationError):
            ConflictPosition(agent_id="", position="x", evidence=(_ev("a"),))

    def test_position_required(self) -> None:
        with pytest.raises(ValidationError):
            ConflictPosition(agent_id="A2", position="", evidence=(_ev("a"),))

    def test_evidence_required(self) -> None:
        """**立场必须附证据** —— 没有证据的主张不构成冲突。"""
        with pytest.raises(ValidationError) as e:
            ConflictPosition(agent_id="A2", position="因子有效", evidence=())
        assert e.value.reason_code == ReasonCode.MISSING_REQUIRED_FIELD


# ======================================================================
# 裁决记录完整性
# ======================================================================
class TestRecordCompleteness:
    def test_accept_a_keeps_both_evidence(self) -> None:
        """采信 A 也不能把 B 的证据丢掉。"""
        reg = ConflictRegistry()
        case = ConflictCase(
            conflict_id="c1", tenant_id="t1", topic="因子有效性",
            position_a=_pos_a(_ev("bt1")),
            position_b=_pos_b(_ev("ra1")),
        )
        reg.register(case)
        adj = reg.adjudicate(
            conflict_id="c1",
            outcome=ResolutionOutcome.ACCEPT_A,
            reasoning="回测证据更强",
        )
        assert {e.artifact_id for e in adj.accepted_evidence} == {"bt1"}
        assert {e.artifact_id for e in adj.rejected_evidence} == {"ra1"}
        assert adj.complete is True

    def test_reject_both_keeps_all_evidence(self) -> None:
        """**双方都不成立**时，两边的证据仍要保留 ——
        "我们认为双方都不够格"这个判断本身要有依据。"""
        reg = ConflictRegistry()
        reg.register(ConflictCase(
            conflict_id="c1", tenant_id="t1", topic="t",
            position_a=_pos_a(_ev("bt1")),
            position_b=_pos_b(_ev("ra1")),
        ))
        adj = reg.adjudicate(
            conflict_id="c1",
            outcome=ResolutionOutcome.REJECT_BOTH,
            reasoning="双方证据都不足",
        )
        assert len(adj.accepted_evidence) == 0
        assert {e.artifact_id for e in adj.rejected_evidence} == {"bt1", "ra1"}
        assert adj.complete is True

    def test_escalate_keeps_all_evidence_as_material(self) -> None:
        """升级时要**带着材料**，不能只带结论。"""
        reg = ConflictRegistry()
        reg.register(ConflictCase(
            conflict_id="c1", tenant_id="t1", topic="t",
            position_a=_pos_a(_ev("bt1")),
            position_b=_pos_b(_ev("ra1")),
        ))
        adj = reg.adjudicate(
            conflict_id="c1",
            outcome=ResolutionOutcome.ESCALATE,
            reasoning="势均力敌",
            escalated_to="投委会",
        )
        assert {e.artifact_id for e in adj.accepted_evidence} == {"bt1", "ra1"}
        assert adj.escalated_to == "投委会"

    def test_escalate_requires_receiver(self) -> None:
        with pytest.raises(ValidationError):
            ConflictAdjudication(
                conflict_id="c1", tenant_id="t1",
                outcome=ResolutionOutcome.ESCALATE,
                winner_agent_id=None,
                reasoning="x",
                accepted_evidence=(_ev("bt1"),),
                escalated_to=None,
            )

    def test_reasoning_required(self) -> None:
        """不允许无理由裁决。"""
        with pytest.raises(ValidationError):
            ConflictAdjudication(
                conflict_id="c1", tenant_id="t1",
                outcome=ResolutionOutcome.ACCEPT_A,
                winner_agent_id="A2",
                reasoning="",
                accepted_evidence=(_ev("bt1"),),
                rejected_evidence=(_ev("ra1"),),
            )

    def test_winner_required_for_accept(self) -> None:
        with pytest.raises(ValidationError):
            ConflictAdjudication(
                conflict_id="c1", tenant_id="t1",
                outcome=ResolutionOutcome.ACCEPT_A,
                winner_agent_id=None,
                reasoning="x",
                accepted_evidence=(_ev("bt1"),),
                rejected_evidence=(_ev("ra1"),),
            )

    def test_completeness_rate_is_100pct(self) -> None:
        """PRD 5.10：冲突裁决记录完整 100%。"""
        reg = ConflictRegistry()
        for i in range(3):
            reg.register(ConflictCase(
                conflict_id=f"c{i}", tenant_id="t1", topic="t",
                position_a=_pos_a(_ev(f"bt{i}")),
                position_b=_pos_b(_ev(f"ra{i}")),
            ))
            reg.adjudicate(
                conflict_id=f"c{i}",
                outcome=ResolutionOutcome.ACCEPT_A,
                reasoning="理由",
            )
        assert reg.completeness_rate() == 1.0

    def test_completeness_detects_evidence_loss(self) -> None:
        """**丢一条证据 = 记录不完整** —— 完整性必须能真的检出丢失。"""
        adj = ConflictAdjudication(
            conflict_id="c1", tenant_id="t1",
            outcome=ResolutionOutcome.ACCEPT_A,
            winner_agent_id="A2",
            reasoning="理由",
            accepted_evidence=(_ev("bt1"),),
            rejected_evidence=(),          # ra1 丢了
            evidence_total=2,
        )
        assert adj.complete is False

    def test_completeness_covers_all_outcomes(self) -> None:
        """三种裁决下的完整性判定都要正确。"""
        reg = ConflictRegistry()
        for i, outcome in enumerate(
            (ResolutionOutcome.ACCEPT_A,
             ResolutionOutcome.REJECT_BOTH,
             ResolutionOutcome.ESCALATE)
        ):
            reg.register(ConflictCase(
                conflict_id=f"c{i}", tenant_id="t1", topic="t",
                position_a=_pos_a(_ev(f"bt{i}")),
                position_b=_pos_b(_ev(f"ra{i}")),
            ))
            reg.adjudicate(
                conflict_id=f"c{i}",
                outcome=outcome,
                reasoning="理由",
                escalated_to="投委会" if outcome is ResolutionOutcome.ESCALATE else None,
            )
        assert reg.completeness_rate() == 1.0


# ======================================================================
# 建议器
# ======================================================================
class TestSuggestion:
    def test_compliance_on_one_side_escalates(self) -> None:
        """一方提合规证据 → 升级，不折中。"""
        case = ConflictCase(
            conflict_id="c1", tenant_id="t1", topic="t",
            position_a=_pos_a(_ev("comp1", EvidenceType.COMPLIANCE)),
            position_b=_pos_b(_ev("ra1", EvidenceType.RISK_ATTRIBUTION)),
        )
        outcome, reason = suggest_outcome(case)
        assert outcome is ResolutionOutcome.ESCALATE
        assert "合规" in reason

    def test_stronger_evidence_wins(self) -> None:
        """证据强度明显不同时建议采信强者。"""
        case = ConflictCase(
            conflict_id="c1", tenant_id="t1", topic="t",
            position_a=_pos_a(
                _ev("bt1"), _ev("h1", EvidenceType.HOLDOUT),
                _ev("r1", EvidenceType.REPRODUCIBILITY),
            ),
            position_b=_pos_b(_ev("ra1", EvidenceType.RISK_ATTRIBUTION)),
        )
        outcome, reason = suggest_outcome(case)
        assert outcome is ResolutionOutcome.ACCEPT_A
        assert "采信 A" in reason

    def test_close_evidence_escalates(self) -> None:
        """势均力敌时不猜。"""
        case = ConflictCase(
            conflict_id="c1", tenant_id="t1", topic="t",
            position_a=_pos_a(_ev("bt1")),
            position_b=_pos_b(_ev("ra1", EvidenceType.RISK_ATTRIBUTION)),
        )
        outcome, reason = suggest_outcome(case)
        assert outcome is ResolutionOutcome.ESCALATE
        assert "不猜" in reason

    def test_suggestion_is_not_a_verdict(self) -> None:
        """建议不改变登记簿状态 —— 裁决必须显式做出。"""
        reg = ConflictRegistry()
        reg.register(ConflictCase(
            conflict_id="c1", tenant_id="t1", topic="t",
            position_a=_pos_a(_ev("bt1")),
            position_b=_pos_b(_ev("ra1")),
        ))
        suggest_outcome(reg.get_case("c1"))
        assert reg.adjudications == ()


# ======================================================================
# Orchestrator 集成
# ======================================================================
class TestOrchestratorIntegration:
    def test_open_conflict_requires_different_agents(self) -> None:
        """同一 Agent 的自相矛盾不是"冲突"。"""
        o = Orchestrator()
        with pytest.raises(ValidationError):
            o.open_conflict(
                conflict_id="c1", tenant_id="t1", topic="t",
                position_a=_pos_a(), position_b=_pos_a(),
            )

    def test_a2_vs_a4_scenario(self) -> None:
        """PRD 5.10 点名的场景：A2 与 A4 结论矛盾。"""
        o = Orchestrator()
        o.open_conflict(
            conflict_id="c1", tenant_id="t1",
            topic="因子 F 的收益来源",
            position_a=ConflictPosition(
                agent_id="A2",
                position="因子 F 在 IS 上表现良好",
                evidence=(_ev("bt_f", claim="IS Sharpe 2.1"),),
            ),
            position_b=ConflictPosition(
                agent_id="A4",
                position="因子 F 的收益 90% 来自行业暴露",
                evidence=(_ev("ra_f", EvidenceType.RISK_ATTRIBUTION,
                              claim="industry_share=0.9"),),
            ),
        )
        adj = o.adjudicate_conflict(
            conflict_id="c1",
            outcome=ResolutionOutcome.ACCEPT_B,
            reasoning="归因报告显示收益来自行业暴露，非因子本身",
            follow_up="剔除行业暴露后重跑因子",
        )
        assert adj.winner_agent_id == "A4"
        assert adj.follow_up == "剔除行业暴露后重跑因子"
        assert {e.artifact_id for e in adj.accepted_evidence} == {"ra_f"}
        assert {e.artifact_id for e in adj.rejected_evidence} == {"bt_f"}

    def test_legacy_resolve_conflict_still_requires_evidence(self) -> None:
        """旧的 resolve_conflict 也要坚持"双方证据必须留痕"。"""
        o = Orchestrator()
        with pytest.raises(ValueError):
            o.resolve_conflict(
                conflict_id="c1", tenant_id="t1",
                position_a={"x": 1}, position_b={"y": 2},
                evidence_a=[], evidence_b=["e"],
                resolution="r",
            )

    def test_completeness_rate_reported(self) -> None:
        o = Orchestrator()
        o.open_conflict(
            conflict_id="c1", tenant_id="t1", topic="t",
            position_a=_pos_a(), position_b=_pos_b(),
        )
        o.adjudicate_conflict(
            conflict_id="c1",
            outcome=ResolutionOutcome.ACCEPT_A,
            reasoning="理由",
        )
        assert o.conflict_completeness_rate() == 1.0

    def test_conflict_record_appears_in_legacy_list(self) -> None:
        """裁决也要进 A0 的冲突列表（审计要能看到）。"""
        o = Orchestrator()
        o.open_conflict(
            conflict_id="c1", tenant_id="t1", topic="t",
            position_a=_pos_a(), position_b=_pos_b(),
        )
        o.adjudicate_conflict(
            conflict_id="c1",
            outcome=ResolutionOutcome.ACCEPT_A,
            reasoning="理由",
        )
        assert len(o.conflicts) == 1
        assert o.conflicts[0].resolution == "accept_a"

    def test_a0_issues_no_credentials(self) -> None:
        """**权力分割**：裁决不改变"只发任务，不放行动作"的约束。"""
        o = Orchestrator()
        o.open_conflict(
            conflict_id="c1", tenant_id="t1", topic="t",
            position_a=_pos_a(), position_b=_pos_b(),
        )
        o.adjudicate_conflict(
            conflict_id="c1",
            outcome=ResolutionOutcome.ACCEPT_A,
            reasoning="理由",
        )
        action = o.issue_action(
            tenant_id="t1", action_type="promote", target="factor:F",
            requester="A0",
        )
        assert action["requires_harness_approval"] is True
        assert action["contains_credentials"] is False

    def test_adjudicate_unknown_conflict_raises(self) -> None:
        o = Orchestrator()
        with pytest.raises(ValidationError) as e:
            o.adjudicate_conflict(
                conflict_id="nope",
                outcome=ResolutionOutcome.ACCEPT_A,
                reasoning="理由",
            )
        assert e.value.reason_code == ReasonCode.NOT_FOUND

    def test_winner_must_be_a_party(self) -> None:
        o = Orchestrator()
        o.open_conflict(
            conflict_id="c1", tenant_id="t1", topic="t",
            position_a=_pos_a(), position_b=_pos_b(),
        )
        with pytest.raises(ValidationError):
            o.adjudicate_conflict(
                conflict_id="c1",
                outcome=ResolutionOutcome.ACCEPT_A,
                reasoning="理由",
                winner_agent_id="A7",   # 不是当事方
            )

    def test_duplicate_registration_rejected(self) -> None:
        reg = ConflictRegistry()
        case = ConflictCase(
            conflict_id="c1", tenant_id="t1", topic="t",
            position_a=_pos_a(), position_b=_pos_b(),
        )
        reg.register(case)
        with pytest.raises(ValidationError):
            reg.register(case)


class TestSerialization:
    def test_evidence_roundtrip(self) -> None:
        ev = _ev("bt1", EvidenceType.BACKTEST, claim="x", is_sharpe=2.1)
        assert ConflictEvidence.from_dict(ev.to_dict()) == ev

    def test_position_roundtrip(self) -> None:
        p = _pos_a(_ev("bt1"))
        assert ConflictPosition.from_dict(p.to_dict()) == p

    def test_adjudication_to_dict_keeps_both_sides(self) -> None:
        reg = ConflictRegistry()
        reg.register(ConflictCase(
            conflict_id="c1", tenant_id="t1", topic="t",
            position_a=_pos_a(_ev("bt1")),
            position_b=_pos_b(_ev("ra1")),
        ))
        adj = reg.adjudicate(
            conflict_id="c1",
            outcome=ResolutionOutcome.ACCEPT_A,
            reasoning="理由",
        )
        d = adj.to_dict()
        assert len(d["accepted_evidence"]) == 1
        assert len(d["rejected_evidence"]) == 1
        assert d["outcome"] == "accept_a"
