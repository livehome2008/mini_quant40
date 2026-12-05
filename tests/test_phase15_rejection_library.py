"""驳回理由库结构化治理测试（PRD 6.9 + 18.4 + 18.5-B）。

核心命题：
- **"选了分类"不等于"结构化"** —— 必须有差距维度、差距数值、下一步；
- **非结构化的驳回不予入库** —— 这是结构化率的真正保证；
- **库必须能被消费** —— 检索、聚合、月度复盘。
"""

from __future__ import annotations

import pytest

from quant4.common.enums import GateCode, RejectReason
from quant4.errors import ValidationError
from quant4.harness.approval import ApprovalWorkflow
from quant4.harness.rejection_library import (
    GapMetric,
    RejectionLibrary,
)


def _record(lib: RejectionLibrary, **overrides):
    kwargs = {
        "approval_id": "apr1",
        "subject_id": "s1",
        "tenant_id": "t1",
        "gate_code": GateCode.G3_OVERFIT,
        "reason_code": RejectReason.OVERFITTING,
        "reason_text": "样本外衰减太快，DSR 未达 0.95 门槛",
        "approver": "director",
        "gap_metric": GapMetric.DSR,
        "gap_value": 0.82,
        "gap_threshold": 0.95,
        "next_action": "延长样本外窗口至 3 年后重跑",
    }
    kwargs.update(overrides)
    return lib.record(**kwargs)


class TestStructuredEntry:
    def test_valid_record_accepted(self) -> None:
        lib = RejectionLibrary()
        record = _record(lib)
        assert lib.records == (record,)

    def test_short_reason_text_rejected(self) -> None:
        """空泛的驳回会让研究员不再使用系统。"""
        lib = RejectionLibrary()
        with pytest.raises(ValidationError):
            _record(lib, reason_text="不行")

    def test_missing_next_action_rejected(self) -> None:
        """'怎么做能过'是研究员继续用系统的唯一理由。"""
        lib = RejectionLibrary()
        with pytest.raises(ValidationError):
            _record(lib, next_action="")

    def test_gap_metric_without_value_rejected(self) -> None:
        """'差在哪'没有'差多少'等于没写。"""
        lib = RejectionLibrary()
        with pytest.raises(ValidationError):
            _record(lib, gap_value=None)

    def test_gap_value_without_metric_rejected(self) -> None:
        lib = RejectionLibrary()
        with pytest.raises(ValidationError):
            _record(lib, gap_metric="")

    def test_record_id_is_deterministic(self) -> None:
        """同一内容 → 同一 id（幂等，重复提交不会产生两条）。"""
        a = RejectionLibrary()
        b = RejectionLibrary()
        assert _record(a).record_id == _record(b).record_id

    def test_structured_flag_requires_all_three(self) -> None:
        """**"选了分类"不等于"结构化"**。"""
        lib = RejectionLibrary()
        record = _record(lib)
        assert record.structured is True

        # 手工构造一个只有分类的记录
        from quant4.harness.rejection_library import RejectionRecord

        weak = RejectionRecord(
            record_id="r", approval_id="a", subject_id="s",
            tenant_id="t", gate_code="G3", reason_code="overfitting",
            reason_text="不行", approver="x",
        )
        assert weak.structured is False

    def test_gap_computed(self) -> None:
        lib = RejectionLibrary()
        record = _record(lib)
        assert record.gap == pytest.approx(0.13)


class TestGovernance:
    def test_structured_rate_is_one(self) -> None:
        lib = RejectionLibrary()
        for i in range(5):
            _record(lib, approval_id=f"apr{i}")
        assert lib.structured_rate() == 1.0

    def test_actionable_rate(self) -> None:
        lib = RejectionLibrary()
        _record(lib)
        assert lib.actionable_rate() == 1.0

    def test_quantified_rate(self) -> None:
        lib = RejectionLibrary()
        _record(lib)
        assert lib.quantified_rate() == 1.0

    def test_empty_library_is_healthy(self) -> None:
        """空库不算"不健康" —— 但健康报告会指出它是空的。"""
        lib = RejectionLibrary()
        report = lib.health_report()
        assert report["total_records"] == 0
        assert "驳回理由库为空" in report["problems"]

    def test_same_word_repetition_detected(self) -> None:
        """**变成空表**的具体形态：全是同义废话。"""
        lib = RejectionLibrary()
        for i in range(12):
            _record(
                lib, approval_id=f"a{i}",
                reason_text="不行 不行 不行 不行 不行 不行",
                gap_metric=GapMetric.IC,
                gap_value=0.01,
                gap_threshold=0.05,
                next_action="改改",
            )
        report = lib.health_report()
        assert report["healthy"] is False
        assert any("多样性" in p for p in report["problems"])

    def test_assert_healthy_raises(self) -> None:
        lib = RejectionLibrary()
        for i in range(12):
            _record(
                lib, approval_id=f"a{i}",
                reason_text="一样 一样 一样 一样",
                gap_metric=GapMetric.IC,
                gap_value=0.01, gap_threshold=0.05,
                next_action="改",
            )
        with pytest.raises(ValidationError):
            lib.assert_healthy()

    def test_reason_distribution(self) -> None:
        lib = RejectionLibrary()
        _record(lib, approval_id="a1", reason_code=RejectReason.OVERFITTING)
        _record(lib, approval_id="a2", reason_code=RejectReason.DATA_PROBLEM)
        _record(lib, approval_id="a3", reason_code=RejectReason.OVERFITTING)
        dist = lib.reason_distribution()
        assert dist["overfitting"] == 2
        assert dist["data_problem"] == 1

    def test_by_reason_filter(self) -> None:
        lib = RejectionLibrary()
        _record(lib, approval_id="a1", reason_code=RejectReason.OVERFITTING)
        _record(lib, approval_id="a2", reason_code=RejectReason.COMPLIANCE_RISK)
        assert len(lib.by_reason(RejectReason.OVERFITTING)) == 1

    def test_by_gate_filter(self) -> None:
        lib = RejectionLibrary()
        _record(lib, approval_id="a1", gate_code=GateCode.G3_OVERFIT)
        _record(lib, approval_id="a2", gate_code=GateCode.G5_COMPLIANCE)
        assert len(lib.by_gate(GateCode.G3_OVERFIT)) == 1


class TestPatternAggregation:
    def test_patterns_by_gap_metric(self) -> None:
        """**这是驳回理由库从'日志'变成'知识'的地方**。"""
        lib = RejectionLibrary()
        for i in range(3):
            _record(
                lib, approval_id=f"a{i}",
                gap_metric=GapMetric.DSR, gap_value=0.80, gap_threshold=0.95,
            )
        _record(
            lib, approval_id="b1",
            gap_metric=GapMetric.CAPACITY, gap_value=1e6, gap_threshold=2e6,
        )
        patterns = lib.patterns()
        assert patterns[0].dimension == "dsr"
        assert patterns[0].count == 3

    def test_pattern_avg_gap(self) -> None:
        lib = RejectionLibrary()
        _record(lib, approval_id="a1", gap_value=0.80, gap_threshold=0.95)
        _record(lib, approval_id="a2", gap_value=0.90, gap_threshold=0.95)
        pattern = lib.patterns()[0]
        assert pattern.avg_gap == pytest.approx(0.10, abs=1e-6)

    def test_pattern_collects_next_actions(self) -> None:
        lib = RejectionLibrary()
        _record(lib, approval_id="a1", next_action="延长样本外窗口")
        _record(lib, approval_id="a2", next_action="延长样本外窗口")
        pattern = lib.patterns()[0]
        assert "延长样本外窗口" in pattern.common_next_actions

    def test_patterns_sorted_by_count(self) -> None:
        lib = RejectionLibrary()
        for i in range(5):
            _record(lib, approval_id=f"a{i}", gap_metric=GapMetric.IC)
        _record(lib, approval_id="b1", gap_metric=GapMetric.CAPACITY)
        assert lib.patterns()[0].dimension == "ic"


class TestSearch:
    def test_search_finds_by_keyword(self) -> None:
        lib = RejectionLibrary()
        _record(lib, approval_id="a1")
        result = lib.search("DSR")
        assert len(result.records) == 1

    def test_search_finds_by_next_action(self) -> None:
        """**'怎么做能过'必须可检索** —— 那是最有用的知识。"""
        lib = RejectionLibrary()
        _record(lib, approval_id="a1", next_action="延长样本外窗口至 3 年")
        result = lib.search("延长样本外窗口")
        assert len(result.records) == 1

    def test_search_is_tenant_scoped(self) -> None:
        """驳回理由含策略细节 —— 必须按租户隔离（PRD 6.11）。"""
        lib = RejectionLibrary()
        _record(lib, approval_id="a1", tenant_id="t1")
        result = lib.search("DSR", tenant_id="t2")
        assert result.records == []

    def test_similar_found_by_signature(self) -> None:
        """**'这个想法以前有人试过吗'**（PRD 18.4 第 4 条）。"""
        lib = RejectionLibrary()
        _record(lib, approval_id="a1", factor_signature="sig_abc")
        result = lib.search("任意查询", factor_signature="sig_abc")
        assert result.similar_found is True

    def test_has_similar(self) -> None:
        lib = RejectionLibrary()
        _record(lib, approval_id="a1", factor_signature="sig_abc")
        assert lib.has_similar(factor_signature="sig_abc") is True
        assert lib.has_similar(factor_signature="sig_xyz") is False
        assert lib.has_similar(factor_signature="") is False

    def test_empty_query_returns_nothing(self) -> None:
        lib = RejectionLibrary()
        _record(lib, approval_id="a1")
        assert lib.search("").records == []


class TestMonthlyReview:
    def test_review_aggregates_by_reason(self) -> None:
        lib = RejectionLibrary()
        _record(lib, approval_id="a1", reason_code=RejectReason.OVERFITTING)
        _record(lib, approval_id="a2", reason_code=RejectReason.OVERFITTING)
        _record(lib, approval_id="a3", reason_code=RejectReason.DATA_PROBLEM)
        review = lib.monthly_review()
        assert review["total"] == 3
        assert review["by_reason"]["overfitting"] == 2

    def test_review_lists_top_next_actions(self) -> None:
        """**复盘会最需要的不是明细，是模式**。"""
        lib = RejectionLibrary()
        _record(lib, approval_id="a1", next_action="延长样本外窗口")
        _record(lib, approval_id="a2", next_action="延长样本外窗口")
        _record(lib, approval_id="a3", next_action="改用稳健标准误")
        review = lib.monthly_review()
        assert review["top_next_actions"][0]["action"] == "延长样本外窗口"
        assert review["top_next_actions"][0]["count"] == 2

    def test_review_includes_patterns(self) -> None:
        lib = RejectionLibrary()
        _record(lib, approval_id="a1")
        review = lib.monthly_review()
        assert review["patterns"]

    def test_review_window_excludes_old(self) -> None:
        lib = RejectionLibrary()
        _record(lib, approval_id="a1")
        # 用一个很久之后的时间点 → 窗口内没有记录
        review = lib.monthly_review(now="2099-01-01T00:00:00+00:00")
        assert review["total"] == 0


class TestApprovalIntegration:
    def test_structured_rejection_enters_library(self) -> None:
        lib = RejectionLibrary()
        wf = ApprovalWorkflow(structured_library=lib)
        task = wf.submit(
            subject_id="s1", tenant_id="t1",
            gate_code=GateCode.G3_OVERFIT, submitted_by="r1",
        )
        wf.reject(
            task.approval_id, "director",
            reason_code=RejectReason.OVERFITTING,
            reason_text="样本外衰减太快，DSR 未达 0.95",
            gap_metric=GapMetric.DSR, gap_value=0.82, gap_threshold=0.95,
            next_action="延长样本外窗口后重跑",
        )
        assert len(lib.records) == 1

    def test_unstructured_rejection_rejected_by_library(self) -> None:
        """**库层拒绝非结构化记录** —— 结构化率的真正保证。"""
        lib = RejectionLibrary()
        wf = ApprovalWorkflow(structured_library=lib)
        task = wf.submit(
            subject_id="s1", tenant_id="t1",
            gate_code=GateCode.G3_OVERFIT, submitted_by="r1",
        )
        wf.reject(
            task.approval_id, "director",
            reason_code=RejectReason.OVERFITTING,
            reason_text="不行，效果不好",
        )
        assert len(lib.records) == 0
        assert wf.rejected_from_library == 1

    def test_approval_chain_not_blocked_by_library(self) -> None:
        """**两层分工**：审批层保证流程走通，库层保证知识有用。"""
        lib = RejectionLibrary()
        wf = ApprovalWorkflow(structured_library=lib)
        task = wf.submit(
            subject_id="s1", tenant_id="t1",
            gate_code=GateCode.G3_OVERFIT, submitted_by="r1",
        )
        wf.reject(
            task.approval_id, "director",
            reason_code=RejectReason.OVERFITTING,
            reason_text="不行",
        )
        # 审批已经生效
        assert wf.get(task.approval_id).status.value == "rejected"

    def test_legacy_workflow_still_works(self) -> None:
        """没有结构化库时行为不变。"""
        wf = ApprovalWorkflow()
        task = wf.submit(
            subject_id="s1", tenant_id="t1",
            gate_code=GateCode.G3_OVERFIT, submitted_by="r1",
        )
        wf.reject(
            task.approval_id, "director",
            reason_code=RejectReason.OVERFITTING,
            reason_text="样本外衰减太快",
        )
        assert len(wf.rejection_library) == 1


class TestRetrievalIntegration:
    def test_retrieval_finds_structured_rejection(self) -> None:
        from quant4.agents.retrieval_agent import RetrievalAgent

        lib = RejectionLibrary()
        _record(lib, approval_id="a1", next_action="延长样本外窗口至 3 年")
        agent = RetrievalAgent()
        result = agent.retrieve_with_library(
            tenant_id="t1", query="延长样本外窗口", library=lib
        )
        assert result.chunks

    def test_retrieval_respects_tenant(self) -> None:
        from quant4.agents.retrieval_agent import RetrievalAgent

        lib = RejectionLibrary()
        _record(lib, approval_id="a1", tenant_id="t2")
        agent = RetrievalAgent()
        result = agent.retrieve_with_library(
            tenant_id="t1", query="样本外", library=lib
        )
        assert result.chunks == []
