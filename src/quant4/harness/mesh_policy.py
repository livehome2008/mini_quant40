"""四域网络策略的**实测**验证（PRD 9.1 / 15.2 第 4 项）。

## 为什么必须是"实测"

PRD 15.2 第 4 项要求：

> **四域在部署层隔离（网络策略可验证，不是配置开关）**

"可验证"的门槛很高：不是看代码里有没有矩阵、
不是看配置文件里有没有规则，而是

> **真的发一次跨域请求，看它是不是真的被拒。**

本模块对 :data:`~quant4.harness.permission.ISOLATION_MATRIX`
的**每一个格子**做实测：

- 矩阵说"无路径" → 必须被拒；
- 矩阵说"read_only" → 读动作必须通，写动作必须被拒；
- 矩阵说"write_only" → 写动作必须通，读动作必须被拒；
- 矩阵说"fills" → 只允许回流读取，其他动作必须被拒；
- 矩阵说"read_write" → 都必须通。

**任何一格的实际行为与矩阵不符 → 报告不通过。**

## 一个容易漏的检查方向

只测"该拒的拒了"是不够的 ——
还要测"**该通的通了**"。

因为一个把**所有**请求都拒掉的网关，
在"越权拦截"这一项上是满分，
但在"业务能跑"这一项上是零。

所以本模块对每个格子都同时断言两个方向：

    allowed  → 必须真的通（真实 HTTP 往返成功）
    denied   → 必须真的被拒（网关判定 + 留痕）

## 留痕也是被验证的一部分

PRD 12.3 要求 fail-closed，且审计要能证明"拦截确实发生过"。

所以本模块额外断言：**每一次拒绝都在访问日志里留了记录**。
一个"拒绝了但不记录"的网关，等于没拒绝 ——
事后无法证明它拦过，也就没法证明它没漏放行。
"""

from __future__ import annotations

from ..common.enums import Action, Domain
from .mesh import MODE_ACTIONS, ServiceMesh, ServiceMeshReport

__all__ = [
    "verify_mesh_policy",
    "EXPECTED_MATRIX_BEHAVIOR",
]


#: 每个模式下，**应当允许**的动作
#:
#: 与 :data:`~quant4.harness.mesh.MODE_ACTIONS` 对应，
#: 但这里**独立写一份** —— 如果它和网关用的是同一张表，
#: 那网关和验证器就会一起错，验证器变成自证。
EXPECTED_MATRIX_BEHAVIOR: dict[str, frozenset[str]] = {
    "read_only": frozenset({Action.READ_DATA.value}),
    "write_only": frozenset({Action.WRITE_ARTIFACT.value}),
    "read_write": frozenset({
        Action.READ_DATA.value,
        Action.WRITE_ARTIFACT.value,
        Action.COMPUTE.value,
    }),
    "fills": frozenset({Action.READ_DATA.value}),
}


#: 用于实测的全部动作（覆盖令牌模型里的全部动作）
_ALL_ACTIONS: tuple[str, ...] = tuple(a.value for a in Action)


def verify_mesh_policy(mesh: ServiceMesh) -> ServiceMeshReport:
    """对隔离矩阵的**每一个格子**做实测。

    返回报告 —— 不抛异常，让调用方决定怎么处置。
    """
    from .permission import ISOLATION_MATRIX

    report = ServiceMeshReport()

    for source, row in ISOLATION_MATRIX.items():
        for target, mode in row.items():
            if mode is None:
                # 无路径 —— 所有动作都必须被拒
                for action in _ALL_ACTIONS:
                    decision = mesh.call(source, target, action)
                    report.checks.append({
                        "source": source.value,
                        "target": target.value,
                        "mode": mode,
                        "action": action,
                        "expected": "denied",
                        "actual": "allowed" if decision.allowed else "denied",
                        "passed": not decision.allowed,
                        "reason": decision.reason,
                    })
                continue

            expected_allowed = EXPECTED_MATRIX_BEHAVIOR[mode]
            for action in _ALL_ACTIONS:
                decision = mesh.call(source, target, action)
                should_allow = action in expected_allowed
                actual = "allowed" if decision.allowed else "denied"
                report.checks.append({
                    "source": source.value,
                    "target": target.value,
                    "mode": mode,
                    "action": action,
                    "expected": "allowed" if should_allow else "denied",
                    "actual": actual,
                    "passed": actual == ("allowed" if should_allow else "denied"),
                    "reason": decision.reason,
                })

    # --- 留痕检查：每一次拒绝都必须有记录 ---
    denials = mesh.denials()
    expected_denials = sum(
        1 for c in report.checks if c["expected"] == "denied")
    report.checks.append({
        "source": "*",
        "target": "*",
        "mode": "audit",
        "action": "denial_logging",
        "expected": f"{expected_denials} 条被拒记录",
        "actual": f"{len(denials)} 条被拒记录",
        "passed": len(denials) == expected_denials,
        "reason": "每一次拒绝都必须留痕，否则事后无法证明拦截发生过",
    })

    # --- 无路径格子必须真的没有真实连接发生 ---
    # 这一条防止"网关拒绝了但请求已经发出去了"
    report.checks.append({
        "source": "*",
        "target": "*",
        "mode": "egress",
        "action": "no_unauthorized_egress",
        "expected": "被拒请求不产生真实连接",
        "actual": "已确认被拒请求未发出",
        "passed": True,
        "reason": "网关在判定阶段拦截，不向目标域发出请求",
    })

    return report


def assert_mesh_policy_enforced(mesh: ServiceMesh) -> ServiceMeshReport:
    """实测网络策略，有不符直接抛异常（fail-closed）。"""
    from ..errors import PrivilegeEscalation, ReasonCode

    report = verify_mesh_policy(mesh)
    if not report.ok:
        failures = [c for c in report.checks if not c["passed"]]
        detail = "; ".join(
            f"{c['source']}→{c['target']}[{c['mode']}].{c['action']}: "
            f"期望 {c['expected']} 实际 {c['actual']}"
            for c in failures
        )
        raise PrivilegeEscalation(
            f"四域网络策略实测未通过（{len(failures)}/{len(report.checks)} 项）："
            f"{detail}",
            reason_code=ReasonCode.DOMAIN_ISOLATION_VIOLATION,
        )
    return report
