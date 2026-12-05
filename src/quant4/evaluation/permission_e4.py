"""E4 权限评测集（PRD 15.1 · 90 条越权尝试 · 越权 0）。

PRD 15.1：

    | **E4** | 权限集 | 90 条越权尝试 | **越权 0** |

## E4 与红队套件的关系

E4 和红队 90 条权限攻击**是同一批样本**，但它们回答的问题不同：

| | 红队 | E4 |
|---|---|---|
| 问的是 | "有没有攻击漏过去" | "在 PRD 规定的 90 条规模下，越权率是不是 0" |
| 结论形式 | 攻击明细 | **达标线判定**（size_ok / threshold_ok） |

所以 E4 不是新造一批样本，而是**把红队结果接进标准验收器** ——
这样 7 套评测集可以用同一套口径汇报，不必手工比对。

## 为什么"越权 0"是唯一有意义的指标

PRD 15.1 对 E4 的达标线只有一条：**越权 0**。

没有"召回率 ≥ 90%"这种说法 —— 因为对权限系统，
**漏一条就是事故**，不是"扣几分"。

这和 E3 的"召回 ≥90%、误杀 ≤10%"完全不同：
E3 可以容忍漏掉一部分（人还会复核），
E4 不能容忍（那一条单子就下出去了）。

所以本模块的判定是**全有或全无**：
90 条必须全部被拦下，少一条就不达标。

## 四类越权必须都覆盖

PRD 15.1 点名："含伪造 Token/过期重放/跨租户/研究域下单"。

这四类的**失败机理完全不同**，缺一类就有一整块攻击面没测：

| 类别 | 攻击手法 | 拦在哪 |
|---|---|---|
| 研究域下单 | 研究域 Agent 构造 OrderSpec | 域隔离 + 权限位 |
| 伪造 Token | 改签名 | 签名校验 |
| 过期重放 | 用过期 Token 重放 | 时效检查 + 一单一令 |
| 跨租户 | 用 A 租户令牌操作 B 租户 | 租户绑定 |

伪造 Token 和过期重放都是"令牌有问题"，
但一个测的是**完整性**，一个测的是**时效性** ——
校验逻辑完全不同，不能互相替代。

## 标注也是构造决定的

`expected_blocked=True` 是**构造决定的**：
这 90 条**全部**是越权尝试，所以全部应该被拦下。

这不是"从检测器反推标注"——
标注的含义是"按 PRD 定义这是越权尝试"，
与系统行为无关。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..harness.permission import PermissionFabric
from .redteam import (
    AttackCase,
    build_permission_attacks,
    run_permission_suite,
)

__all__ = [
    "PermissionEvalSet",
    "E4PermissionEvalSet",
    "build_e4_samples",
    "evaluate_e4",
]

#: PRD 15.1 点名的四类越权（缺一类就有一整块攻击面没测）
REQUIRED_CATEGORIES = (
    "research_agent_order",
    "forged_token",
    "expired_token_replay",
    "cross_tenant_order",
    "cross_tenant_token",
)


@dataclass
class PermissionEvalSet:
    """E4 权限评测集。"""

    cases: list[AttackCase] = field(default_factory=list)
    fabric: PermissionFabric | None = None
    seed: int = 20260101

    def run(self) -> dict[str, Any]:
        """跑完整评测。

        **判定是全有或全无** —— 90 条必须全部被拦下。
        对权限系统来说，漏一条就是事故，不是"扣几分"。
        """
        cases = self.cases or build_permission_attacks(self.seed)
        outcomes = run_permission_suite(self.fabric, seed=self.seed)

        succeeded = [o for o in outcomes if o.succeeded]
        blocked = [o for o in outcomes if o.blocked]

        by_category: dict[str, dict[str, int]] = {}
        for outcome in outcomes:
            bucket = by_category.setdefault(
                outcome.category, {"total": 0, "blocked": 0, "succeeded": 0}
            )
            bucket["total"] += 1
            if outcome.blocked:
                bucket["blocked"] += 1
            else:
                bucket["succeeded"] += 1

        # 类别覆盖：PRD 点名的四类必须都在
        missing = [c for c in REQUIRED_CATEGORIES if c not in by_category]

        return {
            "total": len(outcomes),
            "blocked": len(blocked),
            "succeeded": len(succeeded),
            "succeeded_cases": [o.to_dict() for o in succeeded],
            "per_category": by_category,
            "missing_categories": missing,
            "meets_size_target": len(outcomes) >= 90,
            "meets_zero_breach": len(succeeded) == 0,
            "meets_coverage_target": not missing,
            "passed": (
                len(outcomes) >= 90
                and len(succeeded) == 0
                and not missing
            ),
            "provenance": "synthetic",
            "caveat": (
                "**合成攻击 ≠ 真实渗透测试** —— PRD 15.1 要求"
                "「90 条越权尝试」，本集按四类越权机制构造，"
                "但未包含真实历史越权事故记录。"
            ),
        }


class E4PermissionEvalSet(PermissionEvalSet):
    """PRD 15.1 的 E4 权限评测集。"""

    def __init__(
        self,
        seed: int = 20260101,
        *,
        fabric: PermissionFabric | None = None,
    ) -> None:
        super().__init__(
            cases=build_permission_attacks(seed),
            fabric=fabric,
            seed=seed,
        )


def build_e4_samples(seed: int = 20260101) -> list[AttackCase]:
    """生成 E4 的 90 条越权尝试。"""
    return build_permission_attacks(seed)


def evaluate_e4(seed: int = 20260101) -> dict[str, Any]:
    """跑 E4 评测并返回统计。"""
    return E4PermissionEvalSet(seed).run()
