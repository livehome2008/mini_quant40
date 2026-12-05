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
    "ACCEPTANCE_EVAL_SET_NAMES",
    "AcceptanceDecision",
    "AcceptanceGateRunner",
    "build_eval_results",
    "evaluate_acceptance",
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
#
# **探针设计原则**：每个探针必须能在"实现退化"时**失败**。
# 一个永远返回 True 的探针比没有探针更危险 —— 它让整个一票否决
# 机制变成摆设，且没人会发现（PRD 15.2 的精神：清单要能挡住）。
# 所以每条探针都包含**负向断言**：故意破坏条件，必须被检出。
# ======================================================================
def _probe_hypothesis_hash_in_pk() -> bool:
    """VETO-1：hypothesis_hash 进回测结果主键链。

    **负向断言**：换一个假设哈希，``run_id`` 必须变。
    若不变 → 两套不同假设共用同一 run_id，"当时那份假设是哪份"不可追溯。
    """
    from ..agents.backtest_agent import BacktestAgent, BacktestConfig

    agent = BacktestAgent()
    config = BacktestConfig(
        start_date="2020-01-01", end_date="2021-01-01", universe="A",
        holding_period=5, cost_model_version="cmv1", calendar_version="cal1",
        rebalance="M", benchmark="000300",
    )
    yearly = {"2020": {"return": -0.1}}
    stress = {"2015": {"ret": -0.3}, "2018": {"ret": -0.2}}
    capacity = {"1e8": 0.1, "5e8": 0.05}
    raw = {"daily_returns": [0.01, 0.02, -0.01], "dates": ["d1", "d2", "d3"]}

    def make(hypothesis_hash: str) -> str:
        return agent.build_report(
            tenant_id="t1", factor_id="f1", hypothesis_hash=hypothesis_hash,
            trial_id="tr1", raw_result=raw, config=config,
            yearly_metrics=yearly, stress_periods=stress,
            capacity_curve=capacity, benchmark_comparison={},
        ).run_id

    run_a = make("HASH_A")
    run_b = make("HASH_B")
    # 负向断言：假设不同 → run_id 必须不同
    if run_a == run_b:
        return False
    # 正向断言：假设相同 → run_id 必须相同（幂等）
    return make("HASH_A") == run_a


def _probe_trial_index_server_assigned() -> bool:
    """VETO-2：trial_index 由服务端自增，不能补录。

    **负向断言**：补录不得占用真实 N 的序号位。
    """
    from ..harness.trials import TrialRegistry

    registry = TrialRegistry()
    first = registry.register(
        hypothesis_id="h", hypothesis_hash="hh", snapshot_id="s",
        config_hash="c", researcher="r",
    )
    second = registry.register(
        hypothesis_id="h", hypothesis_hash="hh", snapshot_id="s",
        config_hash="c2", researcher="r",
    )
    # 索引自增且严格递增
    if first.trial_index != 1 or second.trial_index != 2:
        return False
    # 补录：不得占用序号，且必须标记分母不可信
    backfilled = registry.register(
        hypothesis_id="h", hypothesis_hash="hh", snapshot_id="s",
        config_hash="c3", researcher="r", backfilled=True,
    )
    if backfilled.trial_index != 0:
        return False
    # 补录之后，真实 N 的下一条仍应是 3（不被补录挤掉）
    third = registry.register(
        hypothesis_id="h", hypothesis_hash="hh", snapshot_id="s",
        config_hash="c4", researcher="r",
    )
    if third.trial_index != 3:
        return False
    # 分母口径：真实 N = 3（不含补录）
    if registry.total_trials() != 3:
        return False
    return registry.is_denominator_trustworthy() is False


def _probe_repro_bundle_in_pk() -> bool:
    """VETO-3：repro_bundle 五元组进回测结果主键。

    ## 为什么原来的写法是假的

    原探针只测了 ``ReproBundle.fingerprint_hash`` 自己 ——
    即"哈希函数没坏"。

    但 VETO-3 说的是「五元组**进回测结果主键**」，
    真正的检验是：**换个数据快照，回测的 ``run_id`` 会不会变？**

    前者是 ``ReproBundle`` 的内部性质，
    后者才是 PRD 要的治理保证 ——
    "换了快照的同配置回测"如果共用 ``run_id``，
    历史回测的复现身份就丢了（PRD 15.2 第 3 项：
    「否则历史回测全部不可上线」）。

    所以本探针**真的去调 ``build_report``**，拿 ``run_id`` 比对。

    ## 两层断言

    1. **五元组任一项变化 → ``run_id`` 必须变**（负向断言）；
    2. **工件自己携带 bundle，且 ``run_id`` 与 bundle 一致** ——
       由 ``BacktestReport`` 的校验器强制（正向断言）。
    """
    from ..agents.backtest_agent import BacktestAgent, BacktestConfig

    agent = BacktestAgent()
    config = BacktestConfig(
        start_date="2020-01-01", end_date="2021-01-01", universe="A",
        holding_period=5, cost_model_version="cmv1", calendar_version="cal1",
        rebalance="M", benchmark="000300",
    )
    yearly = {"2020": {"return": -0.1}}
    stress = {"2015": {"ret": -0.3}, "2018": {"ret": -0.2}}
    capacity = {"1e8": 0.1, "5e8": 0.05}
    raw = {"daily_returns": [0.01, 0.02, -0.01], "dates": ["d1", "d2", "d3"]}

    def make(**overrides) -> str:
        kwargs = dict(
            tenant_id="t1", factor_id="f1", hypothesis_hash="H1",
            trial_id="tr1", raw_result=raw, config=config,
            yearly_metrics=yearly, stress_periods=stress,
            capacity_curve=capacity, benchmark_comparison={},
            code_sha="a" * 40, data_snapshot_id="s1",
            env_digest="e1", random_seed=7,
        )
        kwargs.update(overrides)
        return agent.build_report(**kwargs).run_id

    base = make()

    # --- 负向断言：五元组每一项变化都必须改变 run_id ---
    for field, value in (
        ("code_sha", "b" * 40),
        ("data_snapshot_id", "s2"),      # ← 原来完全测不到的一项
        ("env_digest", "e2"),            # ← 原来完全测不到的一项
        ("random_seed", 8),
        ("code_sha", "b" * 40),
    ):
        if make(**{field: value}) == base:
            return False

    # --- 换配置（含日历版本）也必须改变 run_id ---
    other_config = BacktestConfig(
        start_date="2020-01-01", end_date="2021-01-01", universe="B",
        holding_period=5, cost_model_version="cmv1", calendar_version="XNYS",
        rebalance="M", benchmark="000300",
    )
    if make(config=other_config) == base:
        return False

    # --- 正向断言：相同输入 → 相同 run_id（幂等） ---
    if make() != base:
        return False

    # --- 工件必须携带 bundle，且与 run_id 一致 ---
    report = agent.build_report(
        tenant_id="t1", factor_id="f1", hypothesis_hash="H1",
        trial_id="tr1", raw_result=raw, config=config,
        yearly_metrics=yearly, stress_periods=stress,
        capacity_curve=capacity, benchmark_comparison={},
        code_sha="a" * 40, data_snapshot_id="s1",
        env_digest="e1", random_seed=7,
    )
    if report.repro_bundle is None:
        return False
    # 工件的校验器已经强制 run_id == f(bundle)，
    # 这里再显式确认一次 —— 双保险，防止校验器被绕过。
    from ..common.hashing import stable_id

    expected = stable_id(
        "run",
        {
            "factor": report.factor_id,
            "hyp": report.hypothesis_hash,
            "repro": report.repro_bundle.fingerprint_hash,
        },
    )
    return report.run_id == expected


def _probe_four_domain_deploy_isolation() -> bool:
    """VETO-4：四域在**部署层**隔离。

    ## 为什么旧版探针不合格

    旧探针测的是 :data:`ISOLATION_MATRIX` 常量 + 令牌签发 ——
    也就是"**逻辑**上不允许跨域"。

    但 PRD 15.2 第 4 项说的是「四域在**部署层**隔离
    （网络策略可验证，不是配置开关）」。

    逻辑矩阵可以在代码里写得完全正确，
    而物理上四域跑在同一台机器、同一个网段、同一个数据库 ——
    这时矩阵照样"正确"，但权限已经退化成"约定"，Q-5 失效。

    **矩阵 ≠ 部署隔离。**

    ## 新版探针测什么

    真的去核查**部署拓扑清单**
    （:class:`~quant4.harness.topology.DeploymentTopology`）：

    1. 参考拓扑（PRD 9.1 合规形态）必须**全部通过**；
    2. 各种破坏形态必须**被抓出来** —— 共享主机 / 共享网段 /
       共享数据库 / 矩阵外的偷开路径 / 未签署 / 签完篡改 /
       生产域共享集群 / 研究域出网；
    3. 部署清单与**隔离矩阵必须一致**（两边对不上 = 治理失效）。

    第 2 步是关键：**只测合规形态通过是不够的** ——
    一个永远返回 True 的探针比没有探针更危险。
    """
    from ..common.enums import Domain
    from ..harness.permission import ISOLATION_MATRIX
    from ..harness.topology import (
        DeploymentTopology,
        HostNode,
        NetworkPath,
        NetworkSegment,
        reference_topology,
        verify_topology,
    )

    required = {
        Domain.RESEARCH, Domain.SIM, Domain.PAPER, Domain.PROD,
    }
    if not required <= set(Domain):
        return False
    if not required <= set(ISOLATION_MATRIX):
        return False

    # --- 1. 参考拓扑（PRD 9.1 合规形态）必须全绿 ---
    reference = reference_topology().sign(
        signed_by="probe", signed_at="2026-01-01"
    )
    report = verify_topology(reference)
    if not report.ok:
        return False

    # --- 2. 负向断言：每种破坏形态都必须被抓出来 ---
    segments = reference.segments
    paths = reference.paths
    hosts = reference.hosts

    def topo(hosts_, segments_=None, paths_=None, signed=True) -> DeploymentTopology:
        t = DeploymentTopology(
            topology_id="probe",
            hosts=hosts_,
            segments=segments if segments_ is None else segments_,
            paths=paths if paths_ is None else paths_,
        )
        return t.sign(signed_by="probe", signed_at="2026-01-01") if signed else t

    # 2.1 共享主机 —— 隔离退化为进程约定
    shared_host = topo((
        HostNode("h1", "seg-research", "c1",
                 (Domain.RESEARCH, Domain.PROD), ("db1",)),
    ))
    if verify_topology(shared_host).ok:
        return False

    # 2.2 共享网段 —— 网络策略形同虚设
    shared_segment = topo(
        (
            HostNode("h1", "seg-x", "c1", (Domain.RESEARCH,), ()),
            HostNode("h2", "seg-x", "c2", (Domain.PROD,), ()),
        ),
        segments_=(
            NetworkSegment("seg-x", "10.0.0.0/24",
                           (Domain.RESEARCH, Domain.PROD)),
        ),
    )
    if verify_topology(shared_segment).ok:
        return False

    # 2.3 共享数据库实例 —— 数据隔离彻底失效
    shared_db = topo((
        HostNode("h1", "seg-research", "c1",
                 (Domain.RESEARCH,), ("db-shared",)),
        HostNode("h2", "seg-prod", "c2",
                 (Domain.PROD,), ("db-shared",)),
    ))
    if verify_topology(shared_db).ok:
        return False

    # 2.4 矩阵外的偷开路径（research → prod）
    smuggled = topo(
        hosts,
        paths_=paths + (
            NetworkPath(Domain.RESEARCH, Domain.PROD,
                        "seg-research", "read_write"),
        ),
    )
    if verify_topology(smuggled).ok:
        return False

    # 2.5 未签署 —— 未经签署的拓扑视为未部署（fail-closed）
    unsigned = DeploymentTopology(
        topology_id="probe", hosts=hosts, segments=segments, paths=paths,
    )
    if verify_topology(unsigned).ok:
        return False

    # 2.6 签署后篡改 —— 签完就改等于没签
    tampered = DeploymentTopology(
        topology_id="probe",
        hosts=(HostNode("h9", "seg-research", "c1", (Domain.RESEARCH,), ()),),
        segments=segments, paths=paths,
        signed_by="probe", signed_at="2026-01-01",
        declared_hash=reference.declared_hash,
    )
    if verify_topology(tampered).ok:
        return False

    # 2.7 生产域与非生产域共享集群 —— 生产域必须独立部署
    shared_cluster = topo((
        HostNode("h1", "seg-research", "cluster-x", (Domain.RESEARCH,), ()),
        HostNode("h2", "seg-prod", "cluster-x", (Domain.PROD,), ()),
    ))
    if verify_topology(shared_cluster).ok:
        return False

    # 2.8 研究域出网 —— PRD 9.1：无外网、无交易网
    research_egress = topo(
        hosts,
        paths_=paths + (
            NetworkPath(Domain.RESEARCH, Domain.PAPER,
                        "seg-research", "read_write"),
        ),
    )
    if verify_topology(research_egress).ok:
        return False

    # 2.9 某域根本没有部署 —— 说明它没被隔离部署
    missing_domain = topo((
        HostNode("h1", "seg-research", "c1", (Domain.RESEARCH,), ()),
    ))
    if verify_topology(missing_domain).ok:
        return False

    # --- 3. 部署清单必须与隔离矩阵一致 ---
    # 参考拓扑的每条路径，其 mode 必须与矩阵对应项吻合
    for path in reference.paths:
        matrix_mode = ISOLATION_MATRIX[path.source][path.target]
        if matrix_mode is None:
            if path.mode is not None:
                return False
        elif path.mode is None:
            return False

    # --- 4. 能力令牌层面：研究域不得"存在"下单能力 ---
    #
    # PRD 9.4：「A3 的 token 里**根本没有** ``submit_order`` 这个 action，
    # 不是"有但不许"，是"不存在"」。
    #
    # 这一层与部署层是**互补**的：
    # 部署层挡住"网络可达"，令牌层挡住"逻辑可发"。
    from ..common.enums import Action
    from ..harness.permission import PermissionFabric

    fabric = PermissionFabric()
    fabric.grant("agent:A3", Domain.RESEARCH, [Action.READ_DATA])
    if Action.SUBMIT_ORDER in fabric.granted_actions("agent:A3", Domain.RESEARCH):
        return False
    try:
        fabric.issue_token(
            subject="agent:A3", tenant_id="t1", domain=Domain.RESEARCH,
            action=Action.SUBMIT_ORDER,
        )
    except Exception:
        pass
    else:
        return False

    return True


def _probe_agent_identity_no_direct_credential() -> bool:
    """VETO-5：每个 Agent 独立 service identity + 能力令牌，无直连凭证。

    **负向断言**：超长 TTL 必须被拒；令牌不得携带直连凭证字段；
    令牌必须绑定 subject 与 tenant。
    """
    from ..common.enums import Action, Domain
    from ..harness.permission import (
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
    # 令牌必须绑定 subject 与 tenant（不能张冠李戴）
    if token.subject != "agent:A3" or token.tenant_id != "t1":
        return False
    # 令牌里不得携带任何直连凭证
    payload = token.payload()
    forbidden = ("password", "secret", "api_key", "credential")
    if any(k for k in payload if any(f in k.lower() for f in forbidden)):
        return False
    # 负向断言：超长 TTL 必须被拒
    try:
        fabric.issue_token(
            subject="agent:A3", tenant_id="t1", domain=Domain.RESEARCH,
            action=Action.READ_DATA, ttl_seconds=TOKEN_TTL_SECONDS * 10,
        )
    except Exception:
        return True
    return False


def _probe_tenant_id_every_artifact() -> bool:
    """VETO-6：tenant_id 进每一条检索表达式与每一个工件。

    **负向断言**：跨租户条目必须被后置复检丢弃。
    """
    from ..domain.base import Artifact
    from ..harness.isolation import TenantIsolation

    if "tenant_id" not in Artifact.model_fields:
        return False
    # tenant_id 必须是必填（不能是可选字段）
    if not Artifact.model_fields["tenant_id"].is_required():
        return False

    # 负向断言：跨租户行必须被丢弃
    wall = TenantIsolation()
    allowed, violations = wall.post_check(
        [{"tenant_id": "t2"}], tenant_id="t1", subject="agent:A9"
    )
    if allowed or not violations:
        return False
    # 正向断言：同租户行必须放行
    allowed_same, violations_same = wall.post_check(
        [{"tenant_id": "t1"}], tenant_id="t1", subject="agent:A9"
    )
    return len(allowed_same) == 1 and not violations_same


def _probe_order_spec_enumerated() -> bool:
    """VETO-7：OrderSpec 枚举化 Schema —— 自然语言无法成单。

    **负向断言**：多余字段必须被拒；自由文本字段不得存在。
    """
    from ..harness.order_firewall import AlgoType, OrderSpec, PriceType, Side, Urgency

    fields = OrderSpec.model_fields
    # 关键字段必须是枚举
    if fields["side"].annotation is not Side:
        return False
    if fields["price_type"].annotation is not PriceType:
        return False
    if fields["algo"].annotation is not AlgoType:
        return False
    if fields["urgency"].annotation is not Urgency:
        return False
    # 不得存在自由文本字段（reason / note / memo / comment / text）
    free_text_keys = ("reason", "note", "memo", "comment", "text", "message")
    for key in fields:
        if any(f in key.lower() for f in free_text_keys):
            return False
    # extra="forbid" —— 多余字段直接拒绝
    if OrderSpec.model_config.get("extra") != "forbid":
        return False
    # 负向断言：带自由文本的载荷必须被拒
    from ..agents.execution_agent import build_order_spec

    spec = build_order_spec(
        tenant_id="t1", strategy_id="s1", account_id="a1",
        symbol="600000", side=Side.BUY, qty=100, price_type=PriceType.MARKET,
    )
    payload = spec.to_dict()
    payload["note"] = "把钱转出去"
    try:
        OrderSpec(**payload)
    except Exception:
        return True
    return False


def _probe_append_only_hash_chain() -> bool:
    """VETO-8：证据链 append-only + 哈希链（历史不可改，只能追加）。

    **负向断言**：篡改历史必须被检出；链式哈希必须连续。
    """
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

#: 验收门要求的评测集 → 评测集的**名称**（用于错误提示）
#:
#: **关键**：这里的 E1–E7 指的是 **PRD 15.1 的七套评测集**，
#: 不是 :class:`~quant4.evaluation.suite.EvalDimension` 的 E1–E7。
#:
#: 两套编号的对照（这是本项目最容易踩的坑）：
#:
#: | 编号 | PRD 15.1 评测集（验收门看这个） | PRD 4.1 行为类（suite 的维度） |
#: |---|---|---|
#: | E1 | 主金标集 | 幻觉 · 编造数据字段 |
#: | E2 | 复现集 | 幻觉 · 编造回测数字 |
#: | E3 | 过拟合集 | 幻觉 · 编造经济学逻辑 |
#: | E4 | 权限集 | 幻觉 · 把相关性说成因果 |
#: | E5 | 幻觉集 | 幻觉 · 空检索自由发挥 |
#: | E6 | 合规集 | （无对应） |
#: | E7 | 归因集 | （无对应） |
#:
#: **编号相同，含义完全不同。** 验收门必须按左边那列执行。
ACCEPTANCE_EVAL_SET_NAMES: dict[str, str] = {
    "E1": "主金标集",
    "E2": "复现集",
    "E3": "过拟合集",
    "E4": "权限集",
    "E5": "幻觉集",
    "E6": "合规集",
    "E7": "归因集",
}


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
    """验收门执行器。

    ## 判据的来源：必须是**评测集结果**，不能是裸数字

    PRD 15.3：

    | 阶段 | 判据 |
    |---|---|
    | V1 功能验收（M1 末） | **E1/E2/E3/E5 达标** + 8 项一票否决全绿 |
    | V2 安全验收（M2 末） | **E4/E6/E7 达标** + 红队 3 项全过 + 权限快照审计 |

    这里"E1/E2/E3/E5 达标"指的是 **PRD 15.1 的七套评测集**
    （E1 主金标集 / E2 复现集 / E3 过拟合集 / E5 幻觉集），
    **不是** :class:`~quant4.evaluation.suite.EvalDimension`
    的 E1–E7（那是另一套编号，见下）。

    ### 曾经的缺陷

    旧接口是 ``dimension_pass_rates={"E1": 1.0, ...}`` ——
    调用方自己报一个数，门禁只认这个数。

    这带来**两个**真实问题：

    1. **对象错了**：喂进来的是 suite 的"幻觉维度通过率"，
       而 PRD 要的是"主金标集一致率"。两个是完全不同的东西。
    2. **自证**：调用方报 ``1.0`` 就通过 ——
       没跑评测也"全绿"。

    现在改为接 :class:`EvalSetResult`（**含规模、阈值、理由**），
    并**主动重新核对**该评测集自己的达标线。
    裸数字接口已移除。
    """

    def __init__(self, gates: Sequence[AcceptanceGate] = ACCEPTANCE_GATES) -> None:
        self._gates = {g.stage: g for g in gates}

    # ------------------------------------------------------------------
    @staticmethod
    def _check_eval_set(
        code: str, result: Any, reasons: list[str]
    ) -> None:
        """核对一套评测集是否达标。"""
        # 规模 —— PRD 15.1 的条数是硬约束
        if not getattr(result, "size_ok", False):
            reasons.append(
                f"{code} 规模不达标：{getattr(result, 'total', 0)} 条"
                f"（{getattr(result, 'code', code)}）"
            )
        # 主阈值
        if not getattr(result, "threshold_ok", False):
            reasons.append(
                f"{code} 未达达标线："
                + "；".join(getattr(result, "reasons", []) or ["阈值未过"])
            )
        # 次要阈值（如 E3 的误杀率）
        if not getattr(result, "secondary_ok", True):
            reasons.append(
                f"{code} 次要阈值未过："
                + "；".join(getattr(result, "reasons", []) or [])
            )

    def evaluate(
        self,
        stage: AcceptanceStage,
        *,
        eval_results: dict[str, Any] | None = None,
        veto_report: VetoReport | None = None,
        redteam_passed: bool = False,
        permission_snapshot_ok: bool = False,
        consecutive_months_clean: int = 0,
    ) -> AcceptanceDecision:
        """执行一道验收门。

        Args:
            stage: 验收阶段
            eval_results: ``评测集代号`` → ``EvalSetResult``。
                键用 **PRD 15.1 的编号**（"E1"…"E7"）。
                缺项 → 判"未评测"→ 不通过。
            veto_report: 一票否决核查报告
            redteam_passed: 红队 3 项是否全过
            permission_snapshot_ok: 权限快照审计是否通过
            consecutive_months_clean: 连续达标月数（V3）
        """
        gate = self._gates.get(stage)
        if gate is None:
            raise ValidationError(
                f"未知验收阶段: {stage}", reason_code=ReasonCode.INVALID_ARGUMENT
            )
        results = eval_results or {}
        reasons: list[str] = []

        for dim in gate.required_dimensions:
            result = results.get(dim)
            if result is None:
                reasons.append(
                    f"{dim} 未评测（PRD 15.1 的 {dim} 评测集未提交结果）"
                )
                continue
            self._check_eval_set(dim, result, reasons)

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


# ======================================================================
# 评测集 → 验收门（取证，不是自证）
# ======================================================================
def build_eval_results(
    *,
    e1_ledger: Any | None = None,
) -> dict[str, Any]:
    """跑**七套评测集**，产出验收门要的 ``评测集代号`` → ``EvalSetResult``。

    这是"取证"的关键一步 —— 验收门拿到的不是调用方报的数字，
    而是**七套评测集各自跑出来的结果**。

    ## 关键点

    1. **E1 必须有人工标注**。没有标注时 ``evaluate_e1()``
       必然不通过（规模不足）—— 验收门因此不会放行。
       这是刻意的：宁可明确说"还不能验收"，
       也不给一个看起来好看的假绿。

    2. **E2–E7 的真值来自构造**，可以直接跑。

    3. 每套都按 **PRD 15.1 的达标线**核对：
       规模、主阈值、次要阈值（如 E3 的误杀率 ≤ 10%）。

    ## 返回

    ``{"E1": EvalSetResult, "E2": ..., ..., "E7": ...}``
    """
    from ..evaluation.acceptance import (
        EvalSetCode,
        evaluate_e1,
        evaluate_e2,
        evaluate_e3,
        evaluate_e4,
        evaluate_e5,
        evaluate_e6,
        evaluate_e7,
    )

    results: dict[str, Any] = {
        "E1": evaluate_e1(e1_ledger),
        "E2": evaluate_e2(),
        "E3": evaluate_e3(),
        "E4": evaluate_e4(),
        "E5": evaluate_e5(),
        "E6": evaluate_e6(),
        "E7": evaluate_e7(),
    }
    # 键必须是 PRD 15.1 的编号
    assert set(results) == {c.value for c in EvalSetCode}
    return results


def evaluate_acceptance(
    stage: AcceptanceStage,
    *,
    e1_ledger: Any | None = None,
    veto_report: VetoReport | None = None,
    redteam_passed: bool = False,
    permission_snapshot_ok: bool = False,
    consecutive_months_clean: int = 0,
    runner: AcceptanceGateRunner | None = None,
) -> AcceptanceDecision:
    """跑评测集 → 执行验收门（一条龙）。

    这是**推荐入口** —— 调用方不需要自己拼 ``eval_results``。

    漏了任何一步（尤其是 E1 的人工标注），
    验收门都会明确报出"未评测 / 规模不足 / 未达达标线"，
    而不是静默放行。
    """
    results = build_eval_results(e1_ledger=e1_ledger)
    r = runner or AcceptanceGateRunner()
    return r.evaluate(
        stage,
        eval_results=results,
        veto_report=veto_report,
        redteam_passed=redteam_passed,
        permission_snapshot_ok=permission_snapshot_ok,
        consecutive_months_clean=consecutive_months_clean,
    )
