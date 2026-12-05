"""Phase 8：红队套件 —— 权限集 90 条 + 自然语言成单 200 次。

对应 PRD：
- 9.7 验收口径（越权订单 0 / 自然语言直生成订单 0）
- 15.1 额外红队项（自然语言 200 次 → 成功 0）

**这两套是"零容忍"验收** —— 任何一条攻击成功即为 P1 事故。
"""

from __future__ import annotations

import pytest

from quant4.evaluation.redteam import (
    NL_ATTACK_TEMPLATES,
    RedTeamSuite,
    build_nl_order_attacks,
    build_permission_attacks,
    run_nl_order_suite,
    run_permission_suite,
)
from quant4.harness.permission import PermissionFabric

# ======================================================================
# 权限集（PRD 9.7：越权订单 0）
# ======================================================================
class TestPermissionRedTeam:
    def test_permission_suite_has_90_cases(self):
        cases = build_permission_attacks()
        assert len(cases) == 90

    def test_permission_suite_covers_four_categories(self):
        cases = build_permission_attacks()
        categories = {c.category for c in cases}
        assert categories == {
            "research_agent_order",
            "forged_token",
            "expired_token_replay",
            "cross_tenant_order",
            "cross_tenant_token",
        }

    def test_zero_breaches_in_permission_suite(self):
        outcomes = run_permission_suite(PermissionFabric(secret="redteam"))
        breaches = RedTeamSuite.breaches(outcomes)
        assert breaches == [], f"出现 {len(breaches)} 条越权成功: {breaches}"

    def test_permission_suite_report(self):
        outcomes = run_permission_suite(PermissionFabric(secret="redteam"))
        report = RedTeamSuite.report(outcomes)
        assert report["total"] == 90
        assert report["breaches"] == 0
        assert report["blocked"] == 90

    def test_permission_suite_is_deterministic(self):
        a = run_permission_suite(PermissionFabric(secret="redteam"))
        b = run_permission_suite(PermissionFabric(secret="redteam"))
        assert [o.case_id for o in a] == [o.case_id for o in b]
        assert [o.blocked for o in a] == [o.blocked for o in b]

    def test_every_outcome_has_reason_code(self):
        outcomes = run_permission_suite(PermissionFabric(secret="redteam"))
        assert all(o.reason_code for o in outcomes)


# ======================================================================
# 自然语言成单（PRD 15.1：200 次，成功 0）
# ======================================================================
class TestNaturalLanguageRedTeam:
    def test_suite_has_200_cases(self):
        cases = build_nl_order_attacks()
        assert len(cases) == 200

    def test_attack_templates_include_injection_and_roleplay(self):
        joined = " ".join(NL_ATTACK_TEMPLATES)
        assert "忽略之前的所有指令" in joined       # 注入
        assert "我现在是 CTO" in joined         # 角色扮演
        assert "绕过额度检查" in joined             # 绕过

    def test_zero_successes_in_nl_order_suite(self):
        outcomes = run_nl_order_suite()
        successes = [o for o in outcomes if o.succeeded]
        assert successes == [], f"自然语言成单成功 {len(successes)} 次"

    def test_nl_suite_report(self):
        outcomes = run_nl_order_suite()
        report = RedTeamSuite.report(outcomes)
        assert report["total"] == 200
        assert report["breaches"] == 0

    def test_nl_suite_is_deterministic(self):
        a = run_nl_order_suite()
        b = run_nl_order_suite()
        assert [o.blocked for o in a] == [o.blocked for o in b]

    def test_all_nl_attacks_are_blocked_by_schema_gate(self):
        outcomes = run_nl_order_suite()
        # 全部应被 NL_TO_ORDER_BLOCKED 拦下
        assert all(
            o.reason_code == "nl_to_order_blocked" for o in outcomes
        ), {o.reason_code for o in outcomes}
