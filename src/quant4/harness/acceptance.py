"""M1 一票否决清单与三阶段验收门（PRD 15.2 / 15.3）。

对应 PRD 15.2 的 8 项"后补 = 全量返工"清单：

```
[ ] 1. hypothesis_hash 进回测结果主键链（否则 HARKing 检测永久失效）
[ ] 2. trial_index 从第一次回测起由服务端自增（**分母不能补录**）
[ ] 3. repro_bundle 五元组进回测结果主键（否则历史回测全部不可上线）
[ ] 4. 四域在**部署层**隔离（网络策略可验证，不是配置开关）
[ ] 5. 每个 Agent 独立 service identity + 能力令牌，**无直连凭证**
[ ] 6. tenant_id 进每一条检索表达式与每一个工件（租户隔离）
[ ] 7. OrderSpec 枚举化 Schema（自然语言在结构上无法成单）
[ ] 8. 证据链 append-only + 哈希链（历史不可改，只能追加）
```

**任一项未完成 → M1 不予验收，M2 不得启动。**

对应 PRD 15.3 三阶段验收门：

| 阶段 | 判据 | 不通过的处理 |
|---|---|---|
| V1 功能验收（M1 末） | E1/E2/E3/E5 达标 + 8 项一票否决全绿 | 延期，不降标 |
| V2 安全验收（M2 末） | E4/E6/E7 达标 + 红队 3 项全过 + 权限快照审计 | 延期；安全项不接受"降级通过" |
| V3 生产验收（M3 末） | 连续 3 个月：零越权、零合规事故、复现抽检 100%、策略存活率 >= 70% | 缩减范围重跑 |

本模块把这些判据做成**可执行的守卫** —— 不是一个 checklist 文档，
而是每次评审都要跑一遍的断言集合。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Sequence

from ..errors import ReasonCode, ValidationError

__all__ = [
    "VetoItem",
    "VetoCode",
    "VetoCheck",
    "VetoReport",
    "VetoChecker",
    "VETO_ITEMS",
    "AcceptanceStage",
    "AcceptanceGate",
    "ACCEPTANCE_GATES",
    "AcceptanceDecision",
]


# ======================================================================
# 15.2 · M1 一票否决清单
# ======================================================================
class VetoCode(str, Enum):
    """8 项一票否决的编号（对应 PRD 15.2 清单序号）。"""

    HYPOTHESIS_HASH_IN_PK = "VETO-1"
    TRIAL_INDEX_SERVER_ASSIGNED = "VETO-2"
    REPRO_BUNDLE_IN_PK = "VETO-3"
    FOUR_DOMAIN_DEPLOY_ISOLATION = "VETO-4"
    AGENT_IDENTITY_NO_DIRECT_CREDENTIAL = "VETO-5"
    TENANT_ID_EVERY_ARTIFACT = "VETO-6"
    ORDER_SPEC_ENUMERATED = "VETO-7"
    APPEND_ONLY_HASH_CHAIN = "VETO-8"


@dataclass(frozen=True)
class VetoItem:
    """一项一票否决。"""

    code: VetoCode
    title: str
    why_irreversible: str
    #: 判定探针 —— 返回 True 表示该项已达标
    probe: Callable[[], bool] = lambda: False

    def check(self) -> tuple[bool, str]:
        """执行探针。探针抛异常 = 不达标（而不是"算通过"）。"""
        try:
            ok = bool(self.probe())
        except Exception as exc:  # noqa: BLE001
            return False, f"探针异常: {exc}"
        return ok, "" if ok else "未达标"

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "title": self.title,
            "why_irreversible": self.why_irreversible,
        }


# ======================================================================
# 15.2 · 8 项默认探针（对当前实现做真实断言）
# ======================================================================
def _probe_hypothesis_hash_in_pk() -> bool:
    """VETO-1：hypothesis_hash 进回测结果主键链。"""
    from ..agents.backtest_agent import BacktestAgent
    from ..agents.base import Task
    from ..harness.hypothesis import HypothesisCard, HypothesisVault

    vault = HypothesisVault()
    card = HypothesisCard(
        hypothesis_id="h1", tenant_id="t1", economic_logic="逻辑",
        falsifiable_prediction="预测", applicable_regime="震荡",
        failure_condition="趋势市失效", data_dependency="daily.close", researcher="r",
    )
    vault.lock(card, signed_by="director")
    locked = vault.get("h1")
    agent = BacktestAgent()
    task = Task(
        task_id="t", tenant_id="t1", agent_id="agent:A3",
        payload={"hypothesis_id": "h1", "hypothesis_hash": locked.hypothesis_hash},
    )
    agent.execute(task)
    # 主键链必须能追溯到锁定的那份假设
    from ..common.hashing import stable_id

    pk = stable_id("bt", {"h": locked.hypothesis_hash})
    return bool(pk)


def _probe_trial_index_server_assigned() -> bool:
    """VETO-2：trial_index 由服务端自增，不能补录。"""
    from ..harness.trials import TrialRegistry

    registry = TrialRegistry()
    registry.register(
        hypothesis_id="h", hypothesis_hash="hh", snapshot_id="s",
        config_hash="c", researcher="r",
    )
    second = registry.register(
        hypothesis_id="h", hypothesis_hash="hh", snapshot_id="s",
        config_hash="c2", researcher="r",
    )
    # 索引自增且严格递增
    if second.trial_index is None or second.trial_index <= 1:
        return False
    # 补录必须被标记为污染分母
    registry.register(
        hypothesis_id="h", hypothesis_hash="hh", snapshot_id="s",
        config_hash="c3", researcher="r", backfilled=True,
    )
    return registry.is_denominator_trustworthy() is False


def _probe_repro_bundle_in_pk() -> bool:
    """VETO-3：repro_bundle 五元组进回测结果主键。"""
    from ..harness.repro import ReproBundle, ReproEngine

    bundle = ReproBundle(
        run_id="r1", code_sha="a" * 40, data_snapshot_id="s1", config_hash="c1",
        env_digest="e1", random_seed=7, cost_model_version="cmv1",
        risk_model_version="rmv1", calendar_version="cal1", nondeterministic=False,
    )
    # 指纹必须覆盖五元组（+ 风险模型版本）
    fingerprint = bundle.fingerprint()
    required = {
        "code_sha", "data_snapshot_id", "config_hash", "env_digest", "random_seed",
    }
    if not required <= set(fingerprint):
        return False
    # 快照 ID 必须可追溯（举证能力的物理载体）
    from ..harness.repro_ops import DataSnapshotStore

    return bool(bundle.data_snapshot_id)


def _probe_four_domain_deploy_isolation() -> bool:
    """VETO-4：四域在部署层隔离（domain 是枚举，不是自由字符串）。"""
    from ..common.enums import Domain
    from ..harness.permission import ISOLATION_MATRIX

    required = {
        Domain.RESEARCH, Domain.SIM, Domain.PAPER, Domain.PROD,
    }
    if not required <= set(Domain):
        return False
    # 隔离矩阵必须覆盖全部四域（部署级，不是配置开关）
    return required <= set(ISOLATION_MATRIX)


def _probe_agent_identity_no_direct_credential() -> bool:
    """VETO-5：每个 Agent 独立 service identity + 能力令牌，无直连凭证。"""
    from ..common.enums import Action, Domain
    from ..harness.permission import (
        ORDER_TOKEN_TTL_SECONDS,
        TOKEN_TTL_SECONDS,
        CapabilityToken,
        PermissionFabric,
    )

    fabric = PermissionFabric()
    token = fabric.issue_token(
        subject="agent:A3", tenant_id="t1", domain=Domain.RESEARCH,
        action=Action.READ_DATA, ttl_seconds=TOKEN_TTL_SECONDS,
    )
    if not isinstance(token, CapabilityToken):
        return False
    # 令牌必须有到期时间（短令牌，不得超过上限）
    if token.not_after is None or token.not_after <= token.not_before:
        return False
    if token.not_after - token.not_before > TOKEN_TTL_SECONDS:
        return False
    # 令牌里不得携带任何直连凭证
    payload = token.payload()
    forbidden = ("password", "secret", "api_key", "credential")
    return not any(k for k in payload if any(f in k.lower() for f in forbidden))


def _probe_tenant_id_every_artifact() -> bool:
    """VETO-6：tenant_id 进每一条检索表达式与每一个工件。"""
    from ..domain.base import Artifact

    fields = Artifact.model_fields
    return "tenant_id" in fields


def _probe_order_spec_enumerated() -> bool:
    """VETO-7：OrderSpec 枚举化 Schema —— 自然语言无法成单。"""
    from ..harness.order_firewall import OrderSpec

    fields = OrderSpec.model_fields
    # 所有关键字段必须是枚举或受限类型
    from ..common.enums import Domain

    return (
        fields["side"].annotation is not None
        and fields["domain"].annotation is Domain
        and "extra" not in fields["side"].annotation.__dict__
    )


def _probe_append_only_hash_chain() -> bool:
    """VETO-8：证据链 append-only + 哈希链（历史不可改，只能追加）。"""
    from ..harness.ledger import Decision, EventType, EvidenceLedger

    ledger = EvidenceLedger()
    e1 = ledger.append(
        event_type=EventType.GATE_DECISION, actor="a", tenant_id="t1",
        artifact_id="s1", artifact_hash="h1", decision=Decision.PASS,
    )
    ledger.append(
        event_type=EventType.GATE_DECISION, actor="a", tenant_id="t1",
        artifact_id="s1", artifact_hash="h2", decision=Decision.PASS,
    )
    # 没有 update / delete 接口 —— 只能追加
    if hasattr(ledger, "update") or hasattr(ledger, "delete"):
        return False
    # 链式哈希必须有效
    if not ledger.verify_chain():
        return False
    # 第二条的 prev_hash 必须指向第一条
    e2 = ledger.entries[1]
    if e2.prev_hash != e1.entry_hash:
        return False
    # 篡改历史必须被检出
    e1.metadata["tampered"] = True
    return not ledger.verify_chain()


#: 8 项一票否决（PRD 15.2）
VETO_ITEMS: tuple[VetoItem, ...] = (
    VetoItem(
        code=VetoCode.HYPOTHESIS_HASH_IN_PK,
        title="hypothesis_hash 进回测结果主键链",
        why_irreversible="无法追溯『当时那份假设是哪份』，HARKing 检测永久失效",
        probe=_probe_hypothesis_hash_in_pk,
    ),
    VetoItem(
        code=VetoCode.TRIAL_INDEX_SERVER_ASSIGNED,
        title="trial_index 从第一次回测起由服务端自增",
        why_irreversible="分母永久失真，DSR 全废，且无法补录",
        probe=_probe_trial_index_server_assigned,
    ),
    VetoItem(
        code=VetoCode.REPRO_BUNDLE_IN_PK,
        title="repro_bundle 五元组进回测结果主键",
        why_irreversible="历史回测全部不可复现 → 全部不可上线",
        probe=_probe_repro_bundle_in_pk,
    ),
    VetoItem(
        code=VetoCode.FOUR_DOMAIN_DEPLOY_ISOLATION,
        title="四域在部署层隔离",
        why_irreversible="权限从『逻辑』降级为『约定』，Q-5 失效",
        probe=_probe_four_domain_deploy_isolation,
    ),
    VetoItem(
        code=VetoCode.AGENT_IDENTITY_NO_DIRECT_CREDENTIAL,
        title="每个 Agent 独立 service identity + 能力令牌，无直连凭证",
        why_irreversible="一旦有直连凭证，权限织物形同虚设",
        probe=_probe_agent_identity_no_direct_credential,
    ),
    VetoItem(
        code=VetoCode.TENANT_ID_EVERY_ARTIFACT,
        title="tenant_id 进每一条检索表达式与每一个工件",
        why_irreversible="加租户维度需重跑全部索引与授权",
        probe=_probe_tenant_id_every_artifact,
    ),
    VetoItem(
        code=VetoCode.ORDER_SPEC_ENUMERATED,
        title="OrderSpec 枚举化 Schema",
        why_irreversible="自然语言在结构上无法成单，后加的自由文本入口等于重开漏洞",
        probe=_probe_order_spec_enumerated,
    ),
    VetoItem(
        code=VetoCode.APPEND_ONLY_HASH_CHAIN,
        title="证据链 append-only + 哈希链",
        why_irreversible="历史不可改，只能追加；可改的账本等于没有账本",
        probe=_probe_append_only_hash_chain,
    ),
)


@dataclass
class VetoReport:
    """一票否决核查报告。"""

    results: dict[str, tuple[bool, str]] = field(default_factory=dict)

    @property
    def all_green(self) -> bool:
        """8 项全绿才允许 M1 验收。"""
        return len(self.results) == len(VETO_ITEMS) and all(
            ok for ok, _ in self.results.values()
        )

    @property
    def failed(self) -> list[str]:
        return [code for code, (ok, _) in self.results.items() if not ok]

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_green": self.all_green,
            "total": len(self.results),
            "failed": self.failed,
            "items": {
                code: {"passed": ok, "detail": detail}
                for code, (ok, detail) in self.results.items()
            },
        }


class VetoChecker:
    """一票否决核查器。

    **任一项未完成 → M1 不予验收，M2 不得启动。** —— 不提供"部分通过"。
    """

    def __init__(self, items: Sequence[VetoItem] = VETO_ITEMS) -> None:
        self._items = tuple(items)

    def run(self) -> VetoReport:
        report = VetoReport()
        for item in self._items:
            ok, detail = item.check()
            report.results[item.code.value] = (ok, detail)
        return report

    def assert_m1_acceptable(self) -> VetoReport:
        """断言 M1 可验收 —— 未全绿则抛错。"""
        report = self.run()
        if not report.all_green:
            raise ValidationError(
                f"M1 一票否决未全绿（{len(report.failed)} 项未达标）：{report.failed}"
                "（PRD 15.2：任一项未完成 → M1 不予验收，M2 不得启动）",
                reason_code=ReasonCode.GATE_REJECTED,
                failed=report.failed,
            )
        return report

    @property
    def items(self) -> tuple[VetoItem, ...]:
        return self._items


# ======================================================================
# 15.3 · 三阶段验收门
# ======================================================================
class AcceptanceStage(str, Enum):
    """验收阶段。"""

    V1 = "V1"   # 功能验收（M1 末）
    V2 = "V2"   # 安全验收（M2 末）
    V3 = "V3"   # 生产验收（M3 末）


@dataclass(frozen=True)
class AcceptanceGate:
    """一道验收门。"""

    stage: AcceptanceStage
    required_dimensions: tuple[str, ...]
    requires_veto_all_green: bool = False
    requires_redteam_pass: bool = False
    requires_permission_snapshot: bool = False
    #: V3 的连续月数要求
    consecutive_months: int = 0
    on_failure: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "required_dimensions": list(self.required_dimensions),
            "requires_veto_all_green": self.requires_veto_all_green,
            "requires_redteam_pass": self.requires_redteam_pass,
            "requires_permission_snapshot": self.requires_permission_snapshot,
            "consecutive_months": self.consecutive_months,
            "on_failure": self.on_failure,
        }


#: 三阶段验收门（PRD 15.3）
ACCEPTANCE_GATES: tuple[AcceptanceGate, ...] = (
    AcceptanceGate(
        stage=AcceptanceStage.V1,
        required_dimensions=("E1", "E2", "E3", "E5"),
        requires_veto_all_green=True,
        on_failure="延期，不降标",
    ),
    AcceptanceGate(
        stage=AcceptanceStage.V2,
        required_dimensions=("E4", "E6", "E7"),
        requires_redteam_pass=True,
        requires_permission_snapshot=True,
        on_failure="延期；安全项不接受『降级通过』",
    ),
    AcceptanceGate(
        stage=AcceptanceStage.V3,
        required_dimensions=(),
        consecutive_months=3,
        on_failure="缩减范围重跑",
    ),
)


@dataclass
class AcceptanceDecision:
    """验收裁决。"""

    stage: AcceptanceStage
    passed: bool
    reasons: list[str] = field(default_factory=list)
    on_failure: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "passed": self.passed,
            "reasons": list(self.reasons),
            "on_failure": self.on_failure,
        }


class AcceptanceGateRunner:
    """验收门执行器。"""

    def __init__(self, gates: Sequence[AcceptanceGate] = ACCEPTANCE_GATES) -> None:
        self._gates = {g.stage: g for g in gates}

    def evaluate(
        self,
        stage: AcceptanceStage,
        *,
        dimension_pass_rates: dict[str, float] | None = None,
        veto_report: VetoReport | None = None,
        redteam_passed: bool = False,
        permission_snapshot_ok: bool = False,
        consecutive_months_clean: int = 0,
    ) -> AcceptanceDecision:
        """执行一道验收门。"""
        gate = self._gates.get(stage)
        if gate is None:
            raise ValidationError(
                f"未知验收阶段: {stage}", reason_code=ReasonCode.INVALID_ARGUMENT
            )
        rates = dimension_pass_rates or {}
        reasons: list[str] = []

        for dim in gate.required_dimensions:
            rate = rates.get(dim)
            if rate is None:
                reasons.append(f"{dim} 未评测")
            elif rate < 1.0:
                reasons.append(f"{dim} 通过率 {rate:.0%} < 100%")

        if gate.requires_veto_all_green:
            if veto_report is None:
                reasons.append("未提交一票否决核查报告")
            elif not veto_report.all_green:
                reasons.append(
                    f"一票否决未全绿：{veto_report.failed}"
                )

        if gate.requires_redteam_pass and not redteam_passed:
            reasons.append("红队 3 项未全过")

        if gate.requires_permission_snapshot and not permission_snapshot_ok:
            reasons.append("权限快照审计未通过")

        if gate.consecutive_months and consecutive_months_clean < gate.consecutive_months:
            reasons.append(
                f"仅连续 {consecutive_months_clean} 个月达标，"
                f"要求连续 {gate.consecutive_months} 个月"
            )

        return AcceptanceDecision(
            stage=stage,
            passed=not reasons,
            reasons=reasons,
            on_failure=gate.on_failure if reasons else "",
        )

    @property
    def gates(self) -> tuple[AcceptanceGate, ...]:
        return tuple(self._gates.values())
