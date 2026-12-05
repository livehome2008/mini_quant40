"""PRD 14.4 数据分级与访问控制测试。

重点验证：
- **L4 不入库**（不是"入库后加锁"）
- **分级由内容探针推导**，不能靠人填
- **探针只能向上提级**（不能自动降级）
- **L3 零出网**
- **租户隔离优先于角色可见性**
"""

from __future__ import annotations

import pytest

from quant4.common.enums import DataClassification, Role
from quant4.errors import PrivilegeEscalation, ValidationError
from quant4.harness.classification import (
    CLOUD_PROCESSABLE,
    EGRESS_FORBIDDEN_MARKERS,
    DataClassifier,
)
from quant4.harness.isolation import TenantIsolation


@pytest.fixture()
def classifier() -> DataClassifier:
    return DataClassifier()


class TestClassification:
    def test_plain_text_is_l1(self, classifier: DataClassifier) -> None:
        verdict = classifier.classify(content="今天大盘涨了 1.2%")
        assert verdict.level is DataClassification.L1_PUBLIC

    def test_factor_expression_auto_escalates_to_l3(
        self, classifier: DataClassifier
    ) -> None:
        """因子表达式 → 自动提级 L3（不靠人填）。"""
        verdict = classifier.classify(content="rank(close) > 0")
        assert verdict.level is DataClassification.L3_CONFIDENTIAL
        assert verdict.matched_markers

    def test_position_content_escalates(self, classifier: DataClassifier) -> None:
        verdict = classifier.classify(content="current_position: 1000 shares")
        assert verdict.level is DataClassification.L3_CONFIDENTIAL

    def test_cost_model_escalates(self, classifier: DataClassifier) -> None:
        verdict = classifier.classify(content="cost_model: twap, impact 0.5%")
        assert verdict.level is DataClassification.L3_CONFIDENTIAL

    def test_probe_only_escalates_never_degrades(
        self, classifier: DataClassifier
    ) -> None:
        """探针只能向上提级 —— 自动降级会给人"故意标低"的动机。"""
        verdict = classifier.classify(
            content="rank(close) > 0",
            declared=DataClassification.L1_PUBLIC,
        )
        assert verdict.level is DataClassification.L3_CONFIDENTIAL

    def test_deny_source_escalates_to_l4(self, classifier: DataClassifier) -> None:
        verdict = classifier.classify(source="proprietary_positions")
        assert verdict.level is DataClassification.L4_TOP_SECRET

    def test_declared_l3_kept(self, classifier: DataClassifier) -> None:
        verdict = classifier.classify(
            content="普通文本", declared=DataClassification.L3_CONFIDENTIAL
        )
        assert verdict.level is DataClassification.L3_CONFIDENTIAL

    def test_verdict_is_serializable(self, classifier: DataClassifier) -> None:
        data = classifier.classify(content="rank(close)").to_dict()
        assert data["level"] == "L3"
        assert data["local_only"] is True


class TestIngestGuard:
    def test_l4_rejected_at_ingest(self, classifier: DataClassifier) -> None:
        """L4 不入库 —— 是"入库前拦截"，不是"入库后加锁"。"""
        with pytest.raises(PrivilegeEscalation) as exc:
            classifier.assert_storable(
                content="某公司将被收购", source="merger_acquisition_info",
                resource_id="r1",
            )
        assert "不得入库" in str(exc.value)

    def test_l4_declared_rejected(self, classifier: DataClassifier) -> None:
        with pytest.raises(PrivilegeEscalation):
            classifier.assert_storable(
                content="普通", declared=DataClassification.L4_TOP_SECRET
            )

    def test_l3_is_storable_but_local_only(self, classifier: DataClassifier) -> None:
        verdict = classifier.assert_storable(content="rank(close) > 0")
        assert verdict.level is DataClassification.L3_CONFIDENTIAL
        assert verdict.storable
        assert verdict.local_only

    def test_l1_is_storable_and_cloudable(self, classifier: DataClassifier) -> None:
        verdict = classifier.assert_storable(content="公告摘要")
        assert verdict.storable
        assert not verdict.local_only


class TestEgressGuard:
    def test_factor_expression_blocked(self, classifier: DataClassifier) -> None:
        with pytest.raises(PrivilegeEscalation):
            classifier.assert_egress_safe(
                "factor_expression: rank(close)", tenant_id="t1", actor="agent:A9"
            )

    def test_position_detail_blocked(self, classifier: DataClassifier) -> None:
        with pytest.raises(PrivilegeEscalation):
            classifier.assert_egress_safe(
                "position_detail: 600000 x 10000", tenant_id="t1", actor="agent:A9"
            )

    def test_plain_payload_allowed(self, classifier: DataClassifier) -> None:
        assert classifier.assert_egress_safe(
            "annual report summary", tenant_id="t1", actor="agent:A9"
        ) == "annual report summary"

    def test_isolation_wall_shares_same_marker_list(self) -> None:
        """两处 marker 表必须同源 —— 漂移的后果是新机密类型漏出网。"""
        wall = TenantIsolation()
        for marker in EGRESS_FORBIDDEN_MARKERS:
            with pytest.raises(PrivilegeEscalation):
                wall.assert_egress_safe(
                    f"payload with {marker}", tenant_id="t1", actor="agent:A9"
                )

    def test_only_l1_may_go_to_cloud(self, classifier: DataClassifier) -> None:
        l1 = classifier.classify(content="公告摘要")
        classifier.assert_cloud_processable(l1)
        l3 = classifier.classify(content="rank(close)")
        with pytest.raises(PrivilegeEscalation):
            classifier.assert_cloud_processable(l3)

    def test_cloud_processable_level_is_l1(self) -> None:
        assert CLOUD_PROCESSABLE is DataClassification.L1_PUBLIC


class TestVisibility:
    def test_same_tenant_l3_visible_to_researcher(
        self, classifier: DataClassifier
    ) -> None:
        classifier.assert_role_visible(
            level=DataClassification.L3_CONFIDENTIAL,
            role=Role.RESEARCHER,
            resource_tenant_id="t1",
            requester_tenant_id="t1",
        )

    def test_cross_tenant_rejected(self, classifier: DataClassifier) -> None:
        """租户隔离优先于一切 —— 跨租户一律拒绝。"""
        with pytest.raises(PrivilegeEscalation) as exc:
            classifier.assert_role_visible(
                level=DataClassification.L1_PUBLIC,
                role=Role.RESEARCH_DIRECTOR,
                resource_tenant_id="t2",
                requester_tenant_id="t1",
            )
        assert exc.value.reason_code.value == "cross_tenant_access"

    def test_l4_not_accessible(self, classifier: DataClassifier) -> None:
        """L4 不该存在于可访问资源中。"""
        with pytest.raises(PrivilegeEscalation):
            classifier.assert_role_visible(
                level=DataClassification.L4_TOP_SECRET,
                role=Role.COMPLIANCE_OFFICER,
                resource_tenant_id="t1",
                requester_tenant_id="t1",
            )

    def test_unknown_level_rejected(self, classifier: DataClassifier) -> None:
        with pytest.raises(ValidationError):
            classifier.assert_role_visible(
                level="L9",  # type: ignore[arg-type]
                role=Role.RESEARCHER,
                resource_tenant_id="t1",
                requester_tenant_id="t1",
            )


class TestPolicyTable:
    def test_l4_not_storable(self, classifier: DataClassifier) -> None:
        policy = classifier.policies[DataClassification.L4_TOP_SECRET]
        assert policy.storable is False

    def test_l3_local_only(self, classifier: DataClassifier) -> None:
        policy = classifier.policies[DataClassification.L3_CONFIDENTIAL]
        assert policy.local_only is True
        assert policy.storable is True

    def test_all_levels_have_policy(self, classifier: DataClassifier) -> None:
        for level in DataClassification:
            assert level in classifier.policies
