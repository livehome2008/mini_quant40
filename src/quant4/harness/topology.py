"""H6 · 部署拓扑清单（Deployment Topology Manifest）。

对应 PRD 9.1 四域隔离模型、PRD 15.2 第 4 项（M1 一票否决）。

## 为什么需要这个模块

PRD 15.2 第 4 项写的是：

> **四域在部署层隔离（网络策略可验证，不是配置开关）**

现有实现只有 :data:`~quant4.harness.permission.ISOLATION_MATRIX`
—— 一张"谁能读谁"的**逻辑**矩阵。

**逻辑矩阵 ≠ 部署隔离。**
逻辑矩阵可以在代码里写着、物理上所有域跑在同一台机器、
同一个网段、同一个数据库 —— 矩阵照样"正确"，
但权限已经退化成"约定"，Q-5 失效。

这就是审计发现的原探针缺陷：
它测的是矩阵常量，不是部署形态。

## 本模块的做法：把部署拓扑表达成**可校验的数据**

关键洞察是：**部署形态本身可以被数据化，并被交叉校验。**

- ``DeploymentTopology`` 描述**真实部署**：哪些域在哪台主机、
  哪些网段、哪些集群、有没有共享数据库；
- ``NetworkPolicy`` 描述**允许的路径**，并与
  :data:`ISOLATION_MATRIX` **交叉校验** ——
  矩阵说"research → prod 无路径"，拓扑里就不能有这条链路；
- ``assert_enforced()`` 对拓扑做**结构性断言**：
  不同域不得共享主机、不得共享网段、不得共享数据库。

于是"四域是否真的隔离"从一句承诺变成一次可执行的检查。

## 设计立场（重要）

这个模块**不假装自己能验证真实网络**。

代码无法证明生产环境的 iptables 规则长什么样。
本模块做的是：

1. **把声明的拓扑变成可校验的数据结构** —— 声明错了会被拦下；
2. **要求声明与权限矩阵一致** —— 两边对不上会被拦下；
3. **要求高危域有物理隔离证据**（独立主机/网段/集群）；
4. **要求部署清单被签署并留痕** —— 无人签署的拓扑视为未部署。

真正验证网络的是**部署期的外部审计**；
本模块保证的是"**声明与代码不矛盾**"，
且"**声明缺失时 fail-closed**"。

这比"矩阵里写个 None 就以为隔离了"要诚实得多，
也比"什么都不做"要强得多。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..common.enums import Domain
from ..common.hashing import hash_obj
from ..errors import PrivilegeEscalation, ReasonCode, ValidationError
from .permission import ISOLATION_MATRIX

__all__ = [
    "NetworkPath",
    "HostNode",
    "NetworkSegment",
    "DeploymentTopology",
    "TopologyViolation",
    "TopologyReport",
    "assert_topology_enforced",
    "verify_topology",
    "reference_topology",
    "PermissionSnapshot",
    "PermissionDiff",
    "diff_permission_snapshots",
    "assert_permission_diff_confirmed",
    "HIGH_RISK_DOMAIN",
    "HIGH_RISK_ACTIONS",
]


#: 域的部署级别 —— PRD 9.1 的"谁能进"决定了它必须多硬。
#:
#: - ``isolated``：独立主机 + 独立网段（研究/仿真/预发/生产各自成网）
#: - ``shared``：与同信任级别域共享主机（仅允许在同信任级别内共享）
DOMAIN_TRUST_TIER: dict[Domain, str] = {
    Domain.RESEARCH: "research",
    Domain.SIM: "simulation",
    Domain.PAPER: "paper",
    Domain.PROD: "production",
}


class TopologyViolation(BaseModel):
    """一条部署隔离违规。"""

    model_config = ConfigDict(extra="forbid")

    code: str
    domain: Domain | None = None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "domain": self.domain.value if self.domain else None,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class NetworkPath:
    """一条网络路径声明。

    ``source`` / ``target`` 是域，``segment`` 是路径所在网段，
    ``mode`` 是路径语义（读写/只写/只读/回流）。

    **只有 ``mode=None`` 表示"不存在路径"** —— 与
    :data:`ISOLATION_MATRIX` 的语义保持一致，
    避免两套表达打架。
    """

    source: Domain
    target: Domain
    segment: str
    mode: str | None = "read_write"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source.value,
            "target": self.target.value,
            "segment": self.segment,
            "mode": self.mode,
        }


@dataclass(frozen=True)
class HostNode:
    """一台主机（承载零到多个域）。"""

    host_id: str
    segment: str
    cluster: str
    domains: tuple[Domain, ...] = ()
    #: 该主机上的数据库实例 —— 共享数据库 = 隔离失效
    database_instances: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "host_id": self.host_id,
            "segment": self.segment,
            "cluster": self.cluster,
            "domains": [d.value for d in self.domains],
            "database_instances": list(self.database_instances),
        }


@dataclass(frozen=True)
class NetworkSegment:
    """一个网段。"""

    segment_id: str
    cidr: str
    #: 该网段允许承载的域 —— 与实际拓扑交叉校验
    allowed_domains: tuple[Domain, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "cidr": self.cidr,
            "allowed_domains": [d.value for d in self.allowed_domains],
        }


@dataclass
class DeploymentTopology:
    """四域部署拓扑清单。

    **这是"部署层隔离"的可校验表示** ——
    不是配置开关，而是**结构事实的声明**。

    PRD 9.1 的四域各自要求：

    | 域 | 网络 |
    |---|---|
    | D1 研究 | 无外网、无交易网 |
    | D2 仿真 | 隔离网段 |
    | D3 预发 | 只读行情 + 模拟柜台 |
    | D4 生产 | 交易网段（独立物理/逻辑隔离） |
    """

    topology_id: str
    hosts: tuple[HostNode, ...] = ()
    segments: tuple[NetworkSegment, ...] = ()
    paths: tuple[NetworkPath, ...] = ()
    #: 签署人 —— 无人签署 = 未部署（fail-closed）
    signed_by: str = ""
    signed_at: str = ""
    #: 部署清单本身的哈希，用于检测"签完就改"
    declared_hash: str = ""

    # ------------------------------------------------------------------
    def _payload(self) -> dict[str, Any]:
        """参与哈希的规范 payload（**不含**签署与哈希自身）。"""
        return {
            "topology_id": self.topology_id,
            "hosts": [h.to_dict() for h in self.hosts],
            "segments": [s.to_dict() for s in self.segments],
            "paths": [p.to_dict() for p in self.paths],
        }

    @property
    def content_hash(self) -> str:
        """拓扑内容哈希。"""
        return hash_obj(self._payload())

    @property
    def is_signed(self) -> bool:
        """是否已签署。"""
        return bool(self.signed_by.strip())

    @property
    def signature_is_current(self) -> bool:
        """签署后内容是否被改动过。"""
        return bool(self.declared_hash) and self.declared_hash == self.content_hash

    def sign(self, *, signed_by: str, signed_at: str) -> "DeploymentTopology":
        """签署拓扑（生成新快照）。"""
        signed = DeploymentTopology(
            topology_id=self.topology_id,
            hosts=self.hosts,
            segments=self.segments,
            paths=self.paths,
            signed_by=signed_by,
            signed_at=signed_at,
        )
        signed.declared_hash = signed.content_hash
        return signed

    def to_dict(self) -> dict[str, Any]:
        return {
            **self._payload(),
            "signed_by": self.signed_by,
            "signed_at": self.signed_at,
            "declared_hash": self.declared_hash,
            "content_hash": self.content_hash,
        }

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def hosts_of(self, domain: Domain) -> tuple[HostNode, ...]:
        return tuple(h for h in self.hosts if domain in h.domains)

    def segments_of(self, domain: Domain) -> tuple[str, ...]:
        return tuple(h.segment for h in self.hosts_of(domain))

    def databases_of(self, domain: Domain) -> tuple[str, ...]:
        out: list[str] = []
        for host in self.hosts_of(domain):
            out.extend(host.database_instances)
        return tuple(out)

    def path_between(self, source: Domain, target: Domain) -> NetworkPath | None:
        for p in self.paths:
            if p.source is source and p.target is target:
                return p
        return None


@dataclass
class TopologyReport:
    """部署隔离核查报告。"""

    violations: list[TopologyViolation] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations

    @property
    def codes(self) -> list[str]:
        return [v.code for v in self.violations]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": [v.to_dict() for v in self.violations],
        }


# ----------------------------------------------------------------------
# 核查
# ----------------------------------------------------------------------
def _check_signed(topology: DeploymentTopology, report: TopologyReport) -> None:
    """无人签署 / 签完被改 = 未部署（fail-closed）。"""
    if not topology.is_signed:
        report.violations.append(TopologyViolation(
            code="topology_unsigned",
            detail="部署清单未签署 —— 未经签署的拓扑视为未部署",
        ))
        return
    if not topology.signature_is_current:
        report.violations.append(TopologyViolation(
            code="topology_tampered",
            detail="部署清单签署后内容被改动（哈希不一致）",
        ))


def _check_domains_present(topology: DeploymentTopology, report: TopologyReport) -> None:
    """四域必须都有部署位置 —— 少一个域就说明它没被隔离部署。"""
    for domain in Domain:
        if not topology.hosts_of(domain):
            report.violations.append(TopologyViolation(
                code="domain_not_deployed",
                domain=domain,
                detail=f"{domain.value} 域没有任何部署主机",
            ))


def _check_host_sharing(topology: DeploymentTopology, report: TopologyReport) -> None:
    """**不同域不得共享主机** —— 共享主机 = 隔离退化为进程约定。"""
    for host in topology.hosts:
        if len(host.domains) > 1:
            names = ", ".join(d.value for d in host.domains)
            report.violations.append(TopologyViolation(
                code="host_shared_across_domains",
                domain=host.domains[0],
                detail=f"主机 {host.host_id} 同时承载多个域：{names}",
            ))


def _check_segment_sharing(topology: DeploymentTopology, report: TopologyReport) -> None:
    """**不同域不得共享网段** —— 共享网段 = 网络策略形同虚设。"""
    seen: dict[str, list[Domain]] = {}
    for host in topology.hosts:
        for domain in host.domains:
            seen.setdefault(host.segment, []).append(domain)
    for segment, domains in seen.items():
        unique = tuple(dict.fromkeys(domains))
        if len(unique) > 1:
            names = ", ".join(d.value for d in unique)
            report.violations.append(TopologyViolation(
                code="segment_shared_across_domains",
                domain=unique[0],
                detail=f"网段 {segment} 同时承载多个域：{names}",
            ))


def _check_segment_allowlist(topology: DeploymentTopology, report: TopologyReport) -> None:
    """网段声明的允许域必须与实际承载域一致。"""
    by_id = {s.segment_id: s for s in topology.segments}
    for host in topology.hosts:
        segment = by_id.get(host.segment)
        if segment is None:
            report.violations.append(TopologyViolation(
                code="segment_undeclared",
                domain=host.domains[0] if host.domains else None,
                detail=f"主机 {host.host_id} 所在网段 {host.segment} 未在拓扑中声明",
            ))
            continue
        for domain in host.domains:
            if domain not in segment.allowed_domains:
                allowed = ", ".join(d.value for d in segment.allowed_domains) or "无"
                report.violations.append(TopologyViolation(
                    code="domain_not_allowed_in_segment",
                    domain=domain,
                    detail=(
                        f"{domain.value} 位于网段 {segment.segment_id}，"
                        f"但该网段只允许 {allowed}"
                    ),
                ))


def _check_database_sharing(topology: DeploymentTopology, report: TopologyReport) -> None:
    """**不同域不得共享数据库实例** —— 共享库 = 数据隔离彻底失效。"""
    owners: dict[str, list[Domain]] = {}
    for host in topology.hosts:
        for domain in host.domains:
            for db in host.database_instances:
                owners.setdefault(db, []).append(domain)
    for db, domains in owners.items():
        unique = tuple(dict.fromkeys(domains))
        if len(unique) > 1:
            names = ", ".join(d.value for d in unique)
            report.violations.append(TopologyViolation(
                code="database_shared_across_domains",
                domain=unique[0],
                detail=f"数据库实例 {db} 被多个域共享：{names}",
            ))


def _check_paths_vs_matrix(topology: DeploymentTopology, report: TopologyReport) -> None:
    """**部署路径必须与权限隔离矩阵一致** —— 两边对不上就是治理失效。

    两个方向都要查：

    1. 矩阵说"无路径"，拓扑里却有 → 拓扑在偷偷开路；
    2. 矩阵说"有路径"，拓扑里却没有 → 声明与实现脱节。

    第 2 条必须**遍历矩阵**才能发现 ——
    只遍历"已声明的路径"是查不出来的（漏报就在这个盲区）。
    """
    declared = {(p.source, p.target): p for p in topology.paths}

    # 方向 1：拓扑声明了矩阵不允许的路径
    for path in topology.paths:
        matrix_mode = ISOLATION_MATRIX[path.source][path.target]
        if matrix_mode is None and path.mode is not None:
            report.violations.append(TopologyViolation(
                code="path_not_allowed_by_matrix",
                domain=path.source,
                detail=(
                    f"部署清单声明了 {path.source.value} → {path.target.value} "
                    f"的路径（{path.mode}），但隔离矩阵不允许该方向"
                ),
            ))
        if matrix_mode == "fills" and path.mode not in (None, "fills"):
            report.violations.append(TopologyViolation(
                code="fills_path_direction_broken",
                domain=path.source,
                detail=(
                    "成交回报回流路径只允许只读回流（fills），"
                    f"当前声明为 {path.mode}"
                ),
            ))

    # 方向 2：矩阵允许但拓扑没声明 —— **必须遍历矩阵**
    for source, row in ISOLATION_MATRIX.items():
        for target, matrix_mode in row.items():
            if matrix_mode is None:
                continue
            path = declared.get((source, target))
            if path is None:
                report.violations.append(TopologyViolation(
                    code="path_missing_vs_matrix",
                    domain=source,
                    detail=(
                        f"隔离矩阵允许 {source.value} → {target.value}"
                        f"（{matrix_mode}），但部署清单未声明该路径"
                    ),
                ))
            elif path.mode is None:
                report.violations.append(TopologyViolation(
                    code="path_missing_vs_matrix",
                    domain=source,
                    detail=(
                        f"隔离矩阵允许 {source.value} → {target.value}"
                        f"（{matrix_mode}），但部署清单声明该路径不存在"
                    ),
                ))


def _check_research_egress(topology: DeploymentTopology, report: TopologyReport) -> None:
    """PRD 9.1：D1 研究域**无外网、无交易网**。"""
    research_segments = set(topology.segments_of(Domain.RESEARCH))
    prod_segments = set(topology.segments_of(Domain.PROD))
    overlap = research_segments & prod_segments
    if overlap:
        report.violations.append(TopologyViolation(
            code="research_reaches_trading_segment",
            domain=Domain.RESEARCH,
            detail=(
                "研究域与生产域处于同一网段："
                f"{', '.join(sorted(overlap))}"
            ),
        ))
    # 研究域不得有任何出网路径声明
    #   （research → research 是域内自环，不是"出网"；
    #     research → sim 是矩阵允许的只写投递，也不是出网）
    for path in topology.paths:
        if path.source is Domain.RESEARCH and path.target not in (
            Domain.RESEARCH, Domain.SIM
        ):
            report.violations.append(TopologyViolation(
                code="research_egress_path",
                domain=Domain.RESEARCH,
                detail=(
                    f"研究域声明了通往 {path.target.value} 的路径 "
                    f"{path.mode} —— PRD 9.1 规定研究域无外网、无交易网"
                ),
            ))


def _check_prod_independence(topology: DeploymentTopology, report: TopologyReport) -> None:
    """PRD 9.1：D4 生产域必须独立（独立主机、独立网段、独立集群）。"""
    prod_hosts = topology.hosts_of(Domain.PROD)
    if not prod_hosts:
        return  # 已由 domain_not_deployed 报告
    prod_clusters = {h.cluster for h in prod_hosts}
    other_clusters: set[str] = set()
    for host in topology.hosts:
        if Domain.PROD not in host.domains:
            other_clusters.add(host.cluster)
    shared = prod_clusters & other_clusters
    if shared:
        report.violations.append(TopologyViolation(
            code="prod_shares_cluster",
            domain=Domain.PROD,
            detail=(
                "生产域与非生产域共享集群："
                f"{', '.join(sorted(shared))} —— 生产域必须独立部署"
            ),
        ))


def verify_topology(topology: DeploymentTopology) -> TopologyReport:
    """核查部署拓扑，返回全部违规（不抛异常）。

    **这是纯检查** —— 返回报告让调用方决定怎么处置。
    """
    report = TopologyReport()
    _check_signed(topology, report)
    _check_domains_present(topology, report)
    _check_host_sharing(topology, report)
    _check_segment_sharing(topology, report)
    _check_segment_allowlist(topology, report)
    _check_database_sharing(topology, report)
    _check_paths_vs_matrix(topology, report)
    _check_research_egress(topology, report)
    _check_prod_independence(topology, report)
    return report


def assert_topology_enforced(topology: DeploymentTopology) -> TopologyReport:
    """核查部署拓扑，有违规直接抛异常（fail-closed）。

    这是**部署层隔离的真正守门人** ——
    与只看矩阵常量的旧做法相比，它检查的是**结构事实**。
    """
    report = verify_topology(topology)
    if not report.ok:
        detail = "; ".join(v.detail for v in report.violations)
        raise PrivilegeEscalation(
            f"四域部署隔离校验未通过（{len(report.violations)} 项）：{detail}",
            reason_code=ReasonCode.DOMAIN_ISOLATION_VIOLATION,
        )
    return report


# ----------------------------------------------------------------------
# 参考拓扑（PRD 9.1 的合规形态）
# ----------------------------------------------------------------------
def reference_topology() -> DeploymentTopology:
    """PRD 9.1 合规形态的参考部署清单。

    四域各自独立主机、独立网段、独立集群、独立数据库；
    研究域只连仿真域（只写）；生产域向研究/预发回流成交回报。

    **这是"应该长什么样"的基准** ——
    拿来跟真实部署清单比对，差异就是待查项。
    """
    segments = (
        NetworkSegment("seg-research", "10.10.0.0/24", (Domain.RESEARCH,)),
        NetworkSegment("seg-sim", "10.11.0.0/24", (Domain.SIM,)),
        NetworkSegment("seg-paper", "10.12.0.0/24", (Domain.PAPER,)),
        NetworkSegment("seg-prod", "10.20.0.0/24", (Domain.PROD,)),
    )
    hosts = (
        HostNode("host-research", "seg-research", "cluster-research",
                 (Domain.RESEARCH,), ("db-research",)),
        HostNode("host-sim", "seg-sim", "cluster-sim",
                 (Domain.SIM,), ("db-sim",)),
        HostNode("host-paper", "seg-paper", "cluster-paper",
                 (Domain.PAPER,), ("db-paper",)),
        HostNode("host-prod", "seg-prod", "cluster-prod",
                 (Domain.PROD,), ("db-prod",)),
    )
    paths = (
        NetworkPath(Domain.RESEARCH, Domain.RESEARCH, "seg-research", "read_write"),
        NetworkPath(Domain.RESEARCH, Domain.SIM, "seg-research", "write_only"),
        NetworkPath(Domain.SIM, Domain.RESEARCH, "seg-sim", "read_only"),
        NetworkPath(Domain.SIM, Domain.SIM, "seg-sim", "read_write"),
        NetworkPath(Domain.PAPER, Domain.RESEARCH, "seg-paper", "read_only"),
        NetworkPath(Domain.PAPER, Domain.SIM, "seg-paper", "read_only"),
        NetworkPath(Domain.PAPER, Domain.PAPER, "seg-paper", "read_write"),
        NetworkPath(Domain.PROD, Domain.RESEARCH, "seg-prod", "fills"),
        NetworkPath(Domain.PROD, Domain.PAPER, "seg-prod", "fills"),
        NetworkPath(Domain.PROD, Domain.PROD, "seg-prod", "read_write"),
    )
    return DeploymentTopology(
        topology_id="topo-reference",
        hosts=hosts,
        segments=segments,
        paths=paths,
    )


# ----------------------------------------------------------------------
# 权限快照 diff（PRD 9.4）
# ----------------------------------------------------------------------
@dataclass
class PermissionSnapshot:
    """一份权限快照 —— 某时刻的"谁有什么权限"。"""

    snapshot_id: str
    taken_at: str
    #: (主体, 域) → 动作集合
    grants: dict[tuple[str, str], frozenset[str]] = field(default_factory=dict)

    @classmethod
    def capture(
        cls,
        fabric: Any,
        *,
        snapshot_id: str,
        taken_at: str,
        subjects: Iterable[str],
        domains: Iterable[Domain],
    ) -> "PermissionSnapshot":
        """从 :class:`~quant4.harness.permission.PermissionFabric` 采集快照。"""
        grants: dict[tuple[str, str], frozenset[str]] = {}
        for subject in subjects:
            for domain in domains:
                actions = fabric.granted_actions(subject, domain)
                if actions:
                    grants[(subject, domain.value)] = frozenset(
                        a.value for a in actions
                    )
        return cls(
            snapshot_id=snapshot_id,
            taken_at=taken_at,
            grants=grants,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "taken_at": self.taken_at,
            "grants": {
                f"{subject}@{domain}": sorted(actions)
                for (subject, domain), actions in sorted(self.grants.items())
            },
        }

    @property
    def content_hash(self) -> str:
        return hash_obj(self.to_dict()["grants"])


@dataclass
class PermissionDiff:
    """两份快照之间的差异。"""

    added: list[tuple[str, str, str]] = field(default_factory=list)
    removed: list[tuple[str, str, str]] = field(default_factory=list)
    #: 新增且属于高危的授权（生产域 / 下单动作）
    high_risk_added: list[tuple[str, str, str]] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.removed)

    @property
    def requires_confirmation(self) -> bool:
        """高危新增是否需要二次确认。"""
        return bool(self.high_risk_added)

    def to_dict(self) -> dict[str, Any]:
        return {
            "added": [list(x) for x in self.added],
            "removed": [list(x) for x in self.removed],
            "high_risk_added": [list(x) for x in self.high_risk_added],
            "requires_confirmation": self.requires_confirmation,
        }


#: 高危判定：生产域，或任何"下单"动作。
#:
#: PRD 9.4：「每周对比权限配置，**新增高危授权**（生产域/大额度）
#: 必须二次确认」。
HIGH_RISK_DOMAIN = Domain.PROD
HIGH_RISK_ACTIONS: frozenset[str] = frozenset({
    "submit_order",
})


def diff_permission_snapshots(
    old: PermissionSnapshot,
    new: PermissionSnapshot,
) -> PermissionDiff:
    """对比两份权限快照。"""
    diff = PermissionDiff()

    old_keys = set(old.grants)
    new_keys = set(new.grants)

    for key in sorted(new_keys - old_keys):
        for action in sorted(new.grants[key]):
            diff.added.append((key[0], key[1], action))
    for key in sorted(old_keys - new_keys):
        for action in sorted(old.grants[key]):
            diff.removed.append((key[0], key[1], action))
    for key in sorted(old_keys & new_keys):
        for action in sorted(new.grants[key] - old.grants[key]):
            diff.added.append((key[0], key[1], action))
        for action in sorted(old.grants[key] - new.grants[key]):
            diff.removed.append((key[0], key[1], action))

    for subject, domain, action in diff.added:
        if domain == HIGH_RISK_DOMAIN.value or action in HIGH_RISK_ACTIONS:
            diff.high_risk_added.append((subject, domain, action))

    return diff


def assert_permission_diff_confirmed(
    diff: PermissionDiff,
    *,
    confirmed_by: str = "",
    confirmation_id: str = "",
) -> None:
    """高危新增必须有二次确认，否则拒绝（PRD 9.4）。

    **没有确认记录 = 没有确认过** ——
    不接受"调用方说已经确认了"这种自证。
    """
    if not diff.requires_confirmation:
        return
    if not confirmed_by.strip() or not confirmation_id.strip():
        raise PrivilegeEscalation(
            "新增高危权限未经二次确认："
            + "; ".join(f"{s}@{d}:{a}" for s, d, a in diff.high_risk_added),
            reason_code=ReasonCode.PRIVILEGE_ESCALATION,
        )
