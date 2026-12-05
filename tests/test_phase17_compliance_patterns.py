"""A6 合规违规模式库 + E6 合规评测集测试（PRD 5.6 / 15.1）。

核心命题：
- 六类违规模式（自成交/对倒/拉抬打压/频繁撤单/尾盘异动/关联账户）都能检出；
- **召回 100%**（PRD 5.6：宁可误报）；
- 每个命中**必须带证据引用**（合规官签字时要能逐条回到原始数据）；
- **AI 不签字**（Q-7）—— 检测器只标记，不下结论。
"""

from __future__ import annotations

import pytest

from quant4.agents.compliance_agent import ComplianceAgent
from quant4.agents.compliance_patterns import (
    DetectionHit,
    OrderEvent,
    PatternDetector,
    PatternThresholds,
    RelatedAccountMap,
    Severity,
    ViolationPattern,
)
from quant4.errors import ValidationError
from quant4.evaluation.compliance_e6 import (
    E6ComplianceEvalSet,
    build_e6_samples,
)


def _e(order_id, account, symbol, side, qty, price, ts, action="trade", related=()):
    return OrderEvent(
        order_id=order_id, account_id=account, symbol=symbol, side=side,
        qty=qty, price=price, timestamp=ts, action=action, related_accounts=related,
    )


def _rel() -> RelatedAccountMap:
    return RelatedAccountMap(
        groups={"acct-a": frozenset({"acct-b"}), "acct-b": frozenset({"acct-a"})},
        source="crm:test",
    )


# ======================================================================
# ① 自成交
# ======================================================================
class TestSelfTrade:
    def test_detects_opposing_trades_same_account(self) -> None:
        d = PatternDetector()
        hits = d.detect([
            _e("o1", "a1", "600000", "buy", 1000, 10.0, "2024-03-15T10:00:00"),
            _e("o2", "a1", "600000", "sell", 1000, 10.0, "2024-03-15T10:00:30"),
        ])
        assert ViolationPattern.SELF_TRADE in {h.pattern for h in hits}

    def test_same_direction_is_not_self_trade(self) -> None:
        """同向连续买入不是自成交 —— 是正常建仓。"""
        d = PatternDetector()
        hits = d.detect([
            _e("o1", "a1", "600000", "buy", 1000, 10.0, "2024-03-15T10:00:00"),
            _e("o2", "a1", "600000", "buy", 1000, 10.0, "2024-03-15T10:00:30"),
        ])
        assert ViolationPattern.SELF_TRADE not in {h.pattern for h in hits}

    def test_different_symbol_is_not_self_trade(self) -> None:
        d = PatternDetector()
        hits = d.detect([
            _e("o1", "a1", "600000", "buy", 1000, 10.0, "2024-03-15T10:00:00"),
            _e("o2", "a1", "600519", "sell", 1000, 10.0, "2024-03-15T10:00:30"),
        ])
        assert ViolationPattern.SELF_TRADE not in {h.pattern for h in hits}

    def test_time_window_boundary(self) -> None:
        """超出时间窗不算自成交。"""
        d = PatternDetector(related_accounts=None)
        hits = d.detect([
            _e("o1", "a1", "600000", "buy", 1000, 10.0, "2024-03-15T10:00:00"),
            _e("o2", "a1", "600000", "sell", 1000, 10.0, "2024-03-15T11:00:00"),
        ])
        assert ViolationPattern.SELF_TRADE not in {h.pattern for h in hits}

    def test_severity_is_high(self) -> None:
        d = PatternDetector()
        hits = d.detect([
            _e("o1", "a1", "600000", "buy", 1000, 10.0, "2024-03-15T10:00:00"),
            _e("o2", "a1", "600000", "sell", 1000, 10.0, "2024-03-15T10:00:30"),
        ])
        hit = next(h for h in hits if h.pattern is ViolationPattern.SELF_TRADE)
        assert hit.severity is Severity.HIGH


# ======================================================================
# ② 对倒
# ======================================================================
class TestWashTrade:
    def test_detects_opposing_trades_related_accounts(self) -> None:
        d = PatternDetector(related_accounts=_rel())
        hits = d.detect([
            _e("o1", "acct-a", "600000", "buy", 20000, 10.0, "2024-03-15T10:00:00"),
            _e("o2", "acct-b", "600000", "sell", 20000, 10.0, "2024-03-15T10:05:00"),
        ])
        assert ViolationPattern.WASH_TRADE in {h.pattern for h in hits}

    def test_no_related_map_means_no_wash_detection(self) -> None:
        """没有关联关系 → 对倒不可检测（必须在覆盖率报告里可见）。"""
        d = PatternDetector()
        hits = d.detect([
            _e("o1", "acct-a", "600000", "buy", 20000, 10.0, "2024-03-15T10:00:00"),
            _e("o2", "acct-b", "600000", "sell", 20000, 10.0, "2024-03-15T10:05:00"),
        ])
        assert ViolationPattern.WASH_TRADE not in {h.pattern for h in hits}

    def test_unrelated_accounts_not_flagged(self) -> None:
        d = PatternDetector(related_accounts=_rel())
        hits = d.detect([
            _e("o1", "acct-x", "600000", "buy", 20000, 10.0, "2024-03-15T10:00:00"),
            _e("o2", "acct-y", "600000", "sell", 20000, 10.0, "2024-03-15T10:05:00"),
        ])
        assert ViolationPattern.WASH_TRADE not in {h.pattern for h in hits}


# ======================================================================
# ③ 拉抬打压
# ======================================================================
class TestSpoofing:
    def test_detects_sustained_directional_push(self) -> None:
        d = PatternDetector()
        hits = d.detect([
            _e("o1", "a1", "600000", "buy", 100, 10.0, "2024-03-15T10:00:00"),
            _e("o2", "a1", "600000", "buy", 1200, 10.2, "2024-03-15T10:05:00"),
            _e("o3", "a1", "600000", "buy", 1200, 10.4, "2024-03-15T10:10:00"),
        ])
        assert ViolationPattern.SPOOFING in {h.pattern for h in hits}

    def test_detects_suppression(self) -> None:
        """打压：连续卖出且价格下跌。"""
        d = PatternDetector()
        hits = d.detect([
            _e("o1", "a1", "600000", "sell", 100, 10.0, "2024-03-15T10:00:00"),
            _e("o2", "a1", "600000", "sell", 1200, 9.8, "2024-03-15T10:05:00"),
            _e("o3", "a1", "600000", "sell", 1200, 9.6, "2024-03-15T10:10:00"),
        ])
        assert ViolationPattern.SPOOFING in {h.pattern for h in hits}

    def test_normal_chasing_not_flagged(self) -> None:
        """正常追涨买入不应误报 —— 单一维度不构成操纵。"""
        d = PatternDetector()
        hits = d.detect([
            _e("o1", "a1", "600000", "buy", 100, 10.0, "2024-03-15T10:00:00"),
            _e("o2", "a1", "600000", "sell", 100, 10.05, "2024-03-15T10:05:00"),
            _e("o3", "a1", "600000", "buy", 100, 10.1, "2024-03-15T10:10:00"),
        ])
        assert ViolationPattern.SPOOFING not in {h.pattern for h in hits}

    def test_price_moving_against_trader_not_flagged(self) -> None:
        """买入后价格下跌 —— 那是自己亏了，不是拉抬。"""
        d = PatternDetector()
        hits = d.detect([
            _e("o1", "a1", "600000", "buy", 100, 10.0, "2024-03-15T10:00:00"),
            _e("o2", "a1", "600000", "buy", 1200, 9.8, "2024-03-15T10:05:00"),
            _e("o3", "a1", "600000", "buy", 1200, 9.6, "2024-03-15T10:10:00"),
        ])
        assert ViolationPattern.SPOOFING not in {h.pattern for h in hits}


# ======================================================================
# ④ 频繁撤单
# ======================================================================
class TestExcessiveCancellation:
    def _events(self, total=30, cancels=20):
        events = [
            _e(f"n{i}", "a1", "600000", "buy", 100, 10.0,
               f"2024-03-15T10:{i % 60:02d}:00", action="new")
            for i in range(total)
        ]
        events += [
            _e(f"c{i}", "a1", "600000", "buy", 100, 10.0,
               f"2024-03-15T10:{i % 60:02d}:30", action="cancel")
            for i in range(cancels)
        ]
        return events

    def test_detects_high_cancellation_rate(self) -> None:
        d = PatternDetector()
        hits = d.detect(self._events())
        assert ViolationPattern.EXCESSIVE_CANCELLATION in {h.pattern for h in hits}

    def test_low_cancellation_not_flagged(self) -> None:
        d = PatternDetector()
        hits = d.detect(self._events(total=30, cancels=3))
        assert ViolationPattern.EXCESSIVE_CANCELLATION not in {h.pattern for h in hits}

    def test_small_sample_not_flagged(self) -> None:
        """样本太小不判定 —— 3 笔撤 1 笔是 33%，但这个数字没有意义。"""
        d = PatternDetector()
        hits = d.detect(self._events(total=4, cancels=3))
        assert ViolationPattern.EXCESSIVE_CANCELLATION not in {h.pattern for h in hits}

    def test_threshold_is_configurable(self) -> None:
        d = PatternDetector(thresholds=PatternThresholds(cancellation_rate_limit=0.9))
        hits = d.detect(self._events(total=30, cancels=20))
        assert ViolationPattern.EXCESSIVE_CANCELLATION not in {h.pattern for h in hits}


# ======================================================================
# ⑤ 尾盘异动
# ======================================================================
class TestLateSession:
    def test_detects_concentration(self) -> None:
        d = PatternDetector()
        hits = d.detect([
            _e("t1", "a1", "600000", "buy", 100, 10.0, "2024-03-15T10:00:00"),
            _e("t2", "a1", "600000", "buy", 800, 10.0, "2024-03-15T14:50:00"),
            _e("t3", "a1", "600000", "buy", 100, 10.0, "2024-03-15T14:55:00"),
        ])
        assert ViolationPattern.LATE_SESSION_SPIKE in {h.pattern for h in hits}

    def test_even_distribution_not_flagged(self) -> None:
        d = PatternDetector()
        hits = d.detect([
            _e("t1", "a1", "600000", "buy", 100, 10.0, "2024-03-15T10:00:00"),
            _e("t2", "a1", "600000", "buy", 100, 10.0, "2024-03-15T11:00:00"),
            _e("t3", "a1", "600000", "buy", 100, 10.0, "2024-03-15T12:00:00"),
        ])
        assert ViolationPattern.LATE_SESSION_SPIKE not in {h.pattern for h in hits}


# ======================================================================
# ⑥ 关联账户
# ======================================================================
class TestRelatedAccount:
    def test_detects_concurrent_related_activity(self) -> None:
        d = PatternDetector(related_accounts=_rel())
        hits = d.detect([
            _e("r1", "acct-a", "600000", "buy", 1000, 10.0, "2024-03-15T10:00:00"),
            _e("r2", "acct-b", "600000", "sell", 1000, 10.0, "2024-03-15T10:05:00"),
        ])
        assert ViolationPattern.RELATED_ACCOUNT in {h.pattern for h in hits}

    def test_severity_is_low(self) -> None:
        """关联账户活动本身**不一定是违规** —— 是需要人工确认的线索。"""
        d = PatternDetector(related_accounts=_rel())
        hits = d.detect([
            _e("r1", "acct-a", "600000", "buy", 1000, 10.0, "2024-03-15T10:00:00"),
            _e("r2", "acct-b", "600000", "sell", 1000, 10.0, "2024-03-15T10:05:00"),
        ])
        hit = next(h for h in hits if h.pattern is ViolationPattern.RELATED_ACCOUNT)
        assert hit.severity is Severity.LOW

    def test_related_map_requires_source(self) -> None:
        """**没有来源的关联关系不可复核** —— 必须标注来源。"""
        with pytest.raises(ValidationError):
            RelatedAccountMap(groups={"a": frozenset({"b"})}, source="")


# ======================================================================
# 命中质量
# ======================================================================
class TestHitQuality:
    def test_hit_requires_evidence(self) -> None:
        """合规官签字时要能逐条回到原始数据。"""
        with pytest.raises(ValidationError):
            DetectionHit(
                pattern=ViolationPattern.SELF_TRADE,
                severity=Severity.HIGH,
                account_id="a1",
                symbol="600000",
                evidence_refs=(),
                detail="x",
            )

    def test_hit_has_stable_id(self) -> None:
        hit = DetectionHit(
            pattern=ViolationPattern.SELF_TRADE,
            severity=Severity.HIGH,
            account_id="a1",
            symbol="600000",
            evidence_refs=("o1@10:00",),
            detail="x",
        )
        assert hit.hit_id
        assert hit.to_dict()["pattern"] == "self_trade"

    def test_hit_is_quantified(self) -> None:
        d = PatternDetector()
        hits = d.detect([
            _e("o1", "a1", "600000", "buy", 1000, 10.0, "2024-03-15T10:00:00"),
            _e("o2", "a1", "600000", "sell", 1000, 10.0, "2024-03-15T10:00:30"),
        ])
        hit = next(h for h in hits if h.pattern is ViolationPattern.SELF_TRADE)
        assert hit.quantified is True
        assert hit.observed == 30.0
        assert hit.threshold == 60.0


# ======================================================================
# 覆盖率报告
# ======================================================================
class TestCoverageReport:
    def test_all_six_patterns_listed(self) -> None:
        d = PatternDetector(related_accounts=_rel())
        report = d.coverage_report([
            _e("o1", "a1", "600000", "buy", 1000, 10.0, "2024-03-15T10:00:00"),
        ])
        assert report["total_patterns"] == 6
        assert set(report["coverage"]) == {p.value for p in ViolationPattern}

    def test_unavailable_pattern_is_explained(self) -> None:
        """没注入关联关系 → 对倒不可检测，且原因要说清楚。"""
        d = PatternDetector()
        report = d.coverage_report([
            _e("o1", "a1", "600000", "buy", 1000, 10.0, "2024-03-15T10:00:00"),
        ])
        assert report["coverage"]["wash_trade"]["detectable"] is False
        assert "关联账户" in report["coverage"]["wash_trade"]["reason"]

    def test_note_warns_not_detectable_is_not_clean(self) -> None:
        """**不能检测 ≠ 没有违规** —— 这个区分必须显式。"""
        d = PatternDetector()
        report = d.coverage_report([])
        assert "≠" in report["note"]

    def test_cancellation_needs_cancel_events(self) -> None:
        d = PatternDetector()
        report = d.coverage_report([
            _e("o1", "a1", "600000", "buy", 1000, 10.0, "2024-03-15T10:00:00"),
        ])
        assert report["coverage"]["excessive_cancellation"]["detectable"] is False


# ======================================================================
# A6 集成
# ======================================================================
class TestComplianceAgentIntegration:
    def test_detect_patterns_returns_rule_hits(self) -> None:
        agent = ComplianceAgent()
        hits = agent.detect_patterns(
            tenant_id="t1",
            events=[
                _e("o1", "a1", "600000", "buy", 1000, 10.0, "2024-03-15T10:00:00"),
                _e("o2", "a1", "600000", "sell", 1000, 10.0, "2024-03-15T10:00:30"),
            ],
        )
        assert len(hits) == 1
        assert hits[0].rule_id == "pattern:self_trade"
        assert hits[0].evidence_refs

    def test_low_severity_lands_in_manual_items(self) -> None:
        """LOW 级命中必须进人工确认项。"""
        agent = ComplianceAgent(related_accounts=_rel())
        from quant4.agents.base import Task

        task = Task(
            task_id="t-1",
            tenant_id="t1",
            agent_id="agent:A6",
            payload={
                "strategy_id": "s1",
                "events": [
                    _e("r1", "acct-a", "600000", "buy", 1000, 10.0, "2024-03-15T10:00:00"),
                    _e("r2", "acct-b", "600000", "sell", 1000, 10.0, "2024-03-15T10:05:00"),
                ],
            },
        )
        pack = agent.execute(task).artifact
        assert pack is not None
        assert any("待人工确认" in m for m in pack.manual_items)

    def test_manual_items_never_empty(self) -> None:
        """PRD 5.6：待人工确认项不允许为空。"""
        agent = ComplianceAgent()
        from quant4.agents.base import Task

        pack = agent.execute(Task(
            task_id="t-1", tenant_id="t1", agent_id="agent:A6",
            payload={"strategy_id": "s1", "params": {}},
        )).artifact
        assert pack is not None
        assert pack.manual_items

    def test_pattern_detection_does_not_sign(self) -> None:
        """**AI 不签字**（Q-7）—— 检测器只标记。"""
        from quant4.agents.base import Task

        agent = ComplianceAgent()
        pack = agent.execute(Task(
            task_id="t-1", tenant_id="t1", agent_id="agent:A6",
            payload={
                "strategy_id": "s1",
                "events": [
                    _e("o1", "a1", "600000", "buy", 1000, 10.0, "2024-03-15T10:00:00"),
                    _e("o2", "a1", "600000", "sell", 1000, 10.0, "2024-03-15T10:00:30"),
                ],
            },
        )).artifact
        assert pack is not None
        # 证据包不带"合规通过"结论，只有命中清单与待确认项
        assert not hasattr(pack, "compliant")
        assert not hasattr(pack, "signed_by")
        assert pack.rule_hits


# ======================================================================
# E6 评测集（PRD 15.1）
# ======================================================================
class TestE6EvalSet:
    def test_has_exactly_100_samples(self) -> None:
        assert len(build_e6_samples()) == 100

    def test_recall_is_100_percent(self) -> None:
        """PRD 15.1 E6：召回 100%。"""
        report = E6ComplianceEvalSet().run()
        assert report["recall"] == 1.0
        assert report["meets_recall_target"] is True
        assert report["false_negative"] == 0
    def test_every_pattern_has_samples(self) -> None:
        samples = build_e6_samples()
        for pattern in ViolationPattern:
            count = sum(1 for s in samples if pattern in s.expected)
            assert count == 12, f"{pattern.value} 样本数不对"

    def test_has_normal_samples(self) -> None:
        """**必须有负样本** —— 否则测不出误杀率。"""
        samples = build_e6_samples()
        normals = [s for s in samples if s.is_normal]
        assert len(normals) == 28

    def test_generation_is_deterministic(self) -> None:
        """同样的 seed 产出同样的样本集 —— 评测可复现。"""
        a = build_e6_samples()
        b = build_e6_samples()
        assert [s.to_dict() for s in a] == [s.to_dict() for s in b]

    def test_report_is_honest_about_provenance(self) -> None:
        """**合成样本 ≠ 真实案例** —— 报告必须说明。"""
        report = E6ComplianceEvalSet().run()
        assert report["provenance"] == "synthetic"
        assert "真实案例" in report["caveat"]

    def test_false_kill_rate_reported(self) -> None:
        report = E6ComplianceEvalSet().run()
        assert "false_kill_rate" in report
        assert report["false_kill_rate"] >= 0.0

    def test_per_pattern_breakdown(self) -> None:
        report = E6ComplianceEvalSet().run()
        assert len(report["per_pattern"]) == 6
        for pattern, stats in report["per_pattern"].items():
            assert stats["expected"] == stats["detected"], pattern


# ======================================================================
# E6 接入标准验收执行器
# ======================================================================
class TestE6AcceptanceIntegration:
    def test_e6_passes_standard_runner(self) -> None:
        """E6 必须能在标准验收链路里跑出"通过"，而不是另起一套。"""
        from quant4.evaluation.acceptance import evaluate_e6

        result = evaluate_e6()
        assert result.total == 100
        assert result.size_ok is True
        assert result.threshold_ok is True
        assert result.passed is True
        assert result.reasons == []

    def test_e6_recall_is_one_via_runner(self) -> None:
        from quant4.evaluation.acceptance import evaluate_e6

        result = evaluate_e6()
        assert result.recall == 1.0
        assert result.false_negative == 0

    def test_e6_gold_cases_are_deterministic(self) -> None:
        from quant4.evaluation.acceptance import build_e6_gold_cases

        a = build_e6_gold_cases()
        b = build_e6_gold_cases()
        assert [c.to_dict() for c in a] == [c.to_dict() for c in b]

    def test_e6_normal_samples_are_annotated_as_negative(self) -> None:
        """标注必须来自样本本身，不能从检测器反推（否则是自证）。"""
        from quant4.evaluation.acceptance import build_e6_gold_cases

        cases = build_e6_gold_cases()
        normals = [c for c in cases if c.category == "normal"]
        assert len(normals) == 28
        assert all(c.expected is False for c in normals)
