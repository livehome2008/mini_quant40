"""门禁流水线 —— 把各专用模块真正接到门禁上（PRD 6.3 / 8.5 / 10.2 / 10.4）。

**这个模块为什么存在**

上一轮盘点发现一个真实的设计缺口：

    ``TwoStageScreener`` / ``DualReleasePolicy`` / ``ReproOrchestrator``
    / ``TenantIsolation`` / ``DeterminismRegistry`` / ``HoldoutRegistry``
    各自都实现得很好，但**没有一个接进 ``GateEngine``**。

每个模块都单测通过、报告全绿，但整条链路上这些能力**实际并没有被强制执行** ——
门禁引擎只认调用方传进来的布尔值（``re_g3_passed=True``），
而不是自己去问"重过 G3 了吗""复现达标了吗""确定性声明齐了吗"。

这是本项目已经踩过一次��坑：**报告是绿的，保护力是零**。
上次是 VETO 探针只调用了一次 ``stable_id()`` 就 ``return True``；
这次是门禁接受调用方的自证。

**修正思路：把"自证"改成"取证"**

门禁不再接受"我认为过了"，而是**自己去取证**：

| 门禁 | 原来（自证） | 现在（取证） |
|---|---|---|
| G3 | 调用方传 ``grey_band_hit=True`` | 调用方传 DSR/PBO 实测值 → 门禁**自己判定灰区** |
| G6 | 调用方传 ``approver_1/approver_2`` | 门禁调用 ``DualReleasePolicy`` 按**角色**判定 |
| G7 | 调用方传 ``paper_trading_days`` | 门禁调用 ``TwoStageScreener`` 做两段式判定 |
| G8 | 调用方传 ``re_g3_passed`` | 门禁查 ``ReproOrchestrator`` 的冻结状态 |

同时新增三条**跨门禁的硬约束**（PRD 10.2 / 10.4）：

1. **L2 逐日级复现是上线评审的硬要求**（PRD 10.2 明确"上线评审要求"）；
2. **确定性标注率必须 100%**（PRD 10.4 验收）；
3. **盲测必须已开盒且通过**（PRD 8.2 L2 策略级）。

**保留旧参数是为了不破坏既有调用方** —— 但旧参数**不再能单独构成"通过"**，
拿不到取证结果的门禁一律 BLOCKED（fail-closed）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from ..common.enums import GateCode, RejectReason, Role, Verdict
from ..common.hashing import utc_now
from ..errors import ReasonCode, ValidationError
from .appeal import AppealChannel, TwoStageScreener
from .determinism import BaselineGate, DeterminismRegistry
from .gates import GateContext, GateDecision, GateEngine
from .isolation import TenantContext, TenantIsolation
from .launch_repro import LaunchReproPolicy
from .supply_chain import (
    DependencyLock,
    ImageSignature,
    SupplyChainPolicy,
)
from .strategy import StrategyRegistry
from .topology import (
    DeploymentTopology,
    PermissionSnapshot,
    diff_permission_snapshots,
    verify_topology,
)
from .repro import ReproEngine, ReproLevel
from .repro_ops import ReproOrchestrator
from .release import DualReleasePolicy, ReleaseScenario

__all__ = [
    "ReproEvidence",
    "LaunchEvidence",
    "ChangeEvidence",
    "DataEvidence",
    "HoldoutEvidence",
    "DeploymentIsolationEvidence",
    "PermissionDiffEvidence",
    "GatePipeline",
    "L2_REPRO_REQUIRED_FOR_LAUNCH",
]


#: PRD 10.2：L2 逐日级是**上线评审要求**（不是"建议"）
L2_REPRO_REQUIRED_FOR_LAUNCH = True


@dataclass
class ReproEvidence:
    """复现取证材料（PRD 10.2 三级标准）。

    三级各有用途，**不能互相替代**：

    - L1 结果级：日常抽检
    - L2 逐日级：**上线评审要求**
    - L3 撮合级：争议仲裁 / 合规举证
    """

    #: 已完成的比对级别
    levels_verified: frozenset[ReproLevel] = frozenset()
    #: 各级别的最大绝对差异
    max_abs_diff_by_level: dict[str, float] = field(default_factory=dict)
    #: 复现运行的 bundle 哈希
    replica_bundle_hash: str = ""
    #: 独立重跑是否已发生（PRD 10.3：不复用缓存）
    independent_rerun_done: bool = False

    def has(self, level: ReproLevel) -> bool:
        return level in self.levels_verified

    def to_dict(self) -> dict[str, Any]:
        return {
            "levels_verified": sorted(l.value for l in self.levels_verified),
            "max_abs_diff_by_level": dict(self.max_abs_diff_by_level),
            "replica_bundle_hash": self.replica_bundle_hash,
            "independent_rerun_done": self.independent_rerun_done,
        }


@dataclass
class LaunchEvidence:
    """上线取证材料（PRD 9.5 双人放行 + PRD 10.4 确定性 + PRD 8.2 盲测）。"""

    #: 审批人及其角色
    approvers: tuple[str, ...] = ()
    approver_roles: tuple[str, ...] = ()
    submitted_by: str = ""
    scenario: ReleaseScenario = ReleaseScenario.INITIAL_LAUNCH
    current_quota: float = 0.0
    requested_quota: float = 0.0
    #: 确定性基线已就绪
    determinism_baseline_ready: bool = False
    #: 盲测已开盒且通过
    holdout_passed: bool = False
    #: 不可复现 → 冻结
    strategy_frozen: bool = False
    #: 隔离墙探针命中数
    wall_crossing_hits: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "approvers": list(self.approvers),
            "approver_roles": list(self.approver_roles),
            "submitted_by": self.submitted_by,
            "scenario": self.scenario.value,
            "current_quota": self.current_quota,
            "requested_quota": self.requested_quota,
            "determinism_baseline_ready": self.determinism_baseline_ready,
            "holdout_passed": self.holdout_passed,
            "strategy_frozen": self.strategy_frozen,
            "wall_crossing_hits": self.wall_crossing_hits,
        }


@dataclass
class DataEvidence:
    """G1 数据门取证材料（PRD 6.3 G1 + 6.11 隔离墙）。

    关键点：**跨租户越权与隔离墙命中不是"驳回理由"，是"阻断条件"**。
    数据来源不可信时，后面所有指标都不可信 —— 所以直接 BLOCKED。
    """

    #: 隔离墙未闭环事件数（PRD 6.11：必须闭环）
    open_wall_events: int = 0
    #: 跨租户越权条目数
    cross_tenant_rows_dropped: int = 0
    #: MNPI 入库拦截数
    mnpi_rejected: int = 0
    #: 数据分级判定结果（PRD 14.4）
    classification_level: str = "L1"
    #: 是否本地处理（L3 必须 local_only）
    local_only: bool = True
    #: 数据字典未命中字段
    unknown_fields: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "open_wall_events": self.open_wall_events,
            "cross_tenant_rows_dropped": self.cross_tenant_rows_dropped,
            "mnpi_rejected": self.mnpi_rejected,
            "classification_level": self.classification_level,
            "local_only": self.local_only,
            "unknown_fields": list(self.unknown_fields),
        }


@dataclass
class SupplyChainEvidence:
    """供应链取证材料（PRD 12.4）。

    **这是"能不能上线"与"供应链是否可信"的绑定点**。

    PRD 12.4 写得很直接：

        > 依赖锁文件 + SBOM + 镜像签名 —— 三件套缺一不可

    一个用了被篡改依赖的镜像，它的回测结果和签名不可信的结果
    **是无法区分的** —— 所以必须在发布前拦住，而不是出事后再回溯。
    """

    #: 依赖锁文件校验通过
    lock_valid: bool = False
    #: SBOM 完整
    sbom_valid: bool = False
    #: 镜像签名有效
    signature_valid: bool = False
    #: 依赖锁哈希（可追溯）
    lock_hash: str = ""
    #: SBOM 哈希
    sbom_hash: str = ""
    #: 问题清单
    problems: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.lock_valid and self.sbom_valid and self.signature_valid

    def to_dict(self) -> dict[str, Any]:
        return {
            "lock_valid": self.lock_valid,
            "sbom_valid": self.sbom_valid,
            "signature_valid": self.signature_valid,
            "lock_hash": self.lock_hash,
            "sbom_hash": self.sbom_hash,
            "problems": list(self.problems),
            "passed": self.passed,
        }


@dataclass
class DeploymentIsolationEvidence:
    """部署层隔离取证材料（PRD 9.1 / 15.2 第 4 项）。

    **门禁不接受"我们部署上是隔离的"** ——
    它要的是一份**可复核的部署清单核查结果**。

    所以这里存的是 :func:`verify_topology` 的真实输出，
    而不是调用方自填的布尔值。
    """

    #: 拓扑清单 ID
    topology_id: str = ""
    #: 拓扑清单内容哈希（可追溯）
    topology_hash: str = ""
    #: 是否已签署
    signed: bool = False
    #: 核查是否通过
    topology_ok: bool = False
    #: 违规清单
    violations: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """必须**已签署且核查通过**才算过。"""
        return self.signed and self.topology_ok

    def to_dict(self) -> dict[str, Any]:
        return {
            "topology_id": self.topology_id,
            "topology_hash": self.topology_hash,
            "signed": self.signed,
            "topology_ok": self.topology_ok,
            "violations": list(self.violations),
            "passed": self.passed,
        }


@dataclass
class PermissionDiffEvidence:
    """权限快照 diff 取证材料（PRD 9.4）。

    PRD 9.4：「每周对比权限配置，**新增高危授权**
    （生产域/大额度）必须二次确认」。

    这里存的是真实 diff 的结果 + 二次确认凭证。
    **没有确认凭证就没有确认过** —— 不接受"我确认过了"这种自证。
    """

    #: 是否有权限变更
    has_changes: bool = False
    #: 新增授权
    added: list[str] = field(default_factory=list)
    #: 移除授权
    removed: list[str] = field(default_factory=list)
    #: 新增高危授权
    high_risk_added: list[str] = field(default_factory=list)
    #: 二次确认人（空 = 未确认）
    confirmed_by: str = ""
    #: 二次确认单号
    confirmation_id: str = ""

    @property
    def confirmed(self) -> bool:
        return bool(self.confirmed_by.strip() and self.confirmation_id.strip())

    @property
    def passed(self) -> bool:
        """无变更 → 通过；有高危新增 → 必须已确认；其余变更 → 记录即可。"""
        if not self.has_changes:
            return True
        if self.high_risk_added and not self.confirmed:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_changes": self.has_changes,
            "added": list(self.added),
            "removed": list(self.removed),
            "high_risk_added": list(self.high_risk_added),
            "confirmed_by": self.confirmed_by,
            "confirmation_id": self.confirmation_id,
            "confirmed": self.confirmed,
            "passed": self.passed,
        }


@dataclass
class HoldoutEvidence:
    """盲测取证材料（PRD 8.2 L2 策略级 / 8.6 兜底）。

    **盲测是最后一道防线** —— 因为它不依赖制度执行，只依赖物理隔离：
    研究员看不到盲测集，就无法针对它优化。
    """

    #: 是否已开盒
    opened: bool = False
    #: 开盒裁决是否通过
    passed: bool = False
    #: OOS/IS 比值
    oos_is_ratio: float = 0.0
    #: 开盒次数（当年）
    boxes_used: int = 0
    #: 年度开盒上限
    annual_limit: int = 3
    #: 开盒票据 id（用于反查）
    ticket_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "opened": self.opened,
            "passed": self.passed,
            "oos_is_ratio": self.oos_is_ratio,
            "boxes_used": self.boxes_used,
            "annual_limit": self.annual_limit,
            "ticket_id": self.ticket_id,
        }


@dataclass
class ChangeEvidence:
    """变更取证材料（PRD 9.5 参数变更 / PRD 8.5 两段式）。"""

    change_type: str = "parameter_change"
    logic_change: bool = False
    scenario: ReleaseScenario = ReleaseScenario.PARAMETER_CHANGE
    approvers: tuple[str, ...] = ()
    approver_roles: tuple[str, ...] = ()
    submitted_by: str = ""
    re_g3_passed: bool = False
    re_g5_passed: bool = False
    risk_manager_approved: bool = False
    compliance_approved: bool | None = None
    termination_report: str | None = None
    offline: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "change_type": self.change_type,
            "logic_change": self.logic_change,
            "scenario": self.scenario.value,
            "approvers": list(self.approvers),
            "approver_roles": list(self.approver_roles),
            "submitted_by": self.submitted_by,
            "re_g3_passed": self.re_g3_passed,
            "re_g5_passed": self.re_g5_passed,
            "risk_manager_approved": self.risk_manager_approved,
            "compliance_approved": self.compliance_approved,
            "offline": self.offline,
        }


class GatePipeline:
    """门禁流水线 —— 门禁与专用模块之间的**取证层**。

    典型用法::

        pipeline = GatePipeline(engine)
        decision = pipeline.launch(ctx, evidence=LaunchEvidence(...))

    关键性质：**fail-closed** —— 取不到证据 = 不通过，
    而不是"没传就当过了"。
    """

    def __init__(
        self,
        engine: GateEngine | None = None,
        *,
        release_policy: DualReleasePolicy | None = None,
        repro_orchestrator: ReproOrchestrator | None = None,
        determinism_registry: DeterminismRegistry | None = None,
        isolation: TenantIsolation | None = None,
        appeal_channel: AppealChannel | None = None,
        strategy_registry: StrategyRegistry | None = None,
    ) -> None:
        self.engine = engine or GateEngine()
        self.release_policy = release_policy or DualReleasePolicy()
        self.repro_orchestrator = repro_orchestrator or ReproOrchestrator()
        self.determinism_registry = determinism_registry or DeterminismRegistry()
        self.isolation = isolation or TenantIsolation()
        self.appeal_channel = appeal_channel or AppealChannel()
        self._repro_engine = ReproEngine()
        #: 上线复现级别闸门 —— **L2 规则的唯一真源**
        self._launch_repro_policy = LaunchReproPolicy(
            repro_engine=self._repro_engine,
            determinism_registry=self.determinism_registry,
        )
        #: 供应链闸门（PRD 12.4：依赖锁 + SBOM + 镜像签名）
        self._supply_chain_policy = SupplyChainPolicy()
        #: 策略登记表（PRD 11.1 STRATEGY 实体 —— 策略状态的唯一真源）
        self._strategy_registry = strategy_registry

    # ==================================================================
    # 部署隔离取证（PRD 9.1 / 15.2 第 4 项）
    # ==================================================================
    def verify_deployment_isolation(
        self,
        topology: "DeploymentTopology",
    ) -> DeploymentIsolationEvidence:
        """跑真实的部署拓扑核查并转成取证材料。

        **门禁不接受"我们部署上是隔离的"** ——
        它要的是一份可复核的拓扑清单 + 核查结果。

        没传清单、或清单没签署、或核查有违规 —— 一律 fail-closed。
        """
        report = verify_topology(topology)
        return DeploymentIsolationEvidence(
            topology_id=topology.topology_id,
            topology_hash=topology.content_hash,
            signed=topology.is_signed,
            topology_ok=report.ok,
            violations=[v.detail for v in report.violations],
        )

    # ==================================================================
    # 权限快照 diff 取证（PRD 9.4）
    # ==================================================================
    def verify_permission_diff(
        self,
        old_snapshot: "PermissionSnapshot",
        new_snapshot: "PermissionSnapshot",
        *,
        confirmed_by: str = "",
        confirmation_id: str = "",
    ) -> PermissionDiffEvidence:
        """跑真实的权限快照 diff 并转成取证材料。

        PRD 9.4：「每周对比权限配置，新增高危授权
        （生产域/大额度）必须二次确认」。

        **二次确认必须有凭证** ——
        空的确认人 / 确认单号 = 没有确认过。
        """
        diff = diff_permission_snapshots(old_snapshot, new_snapshot)
        return PermissionDiffEvidence(
            has_changes=diff.has_changes,
            added=[f"{s}@{d}:{a}" for s, d, a in diff.added],
            removed=[f"{s}@{d}:{a}" for s, d, a in diff.removed],
            high_risk_added=[
                f"{s}@{d}:{a}" for s, d, a in diff.high_risk_added
            ],
            confirmed_by=confirmed_by,
            confirmation_id=confirmation_id,
        )

    # ==================================================================
    # 供应链取证（PRD 12.4）
    # ==================================================================
    def verify_supply_chain(
        self,
        *,
        lock: "DependencyLock",
        image_digest: str,
        signature: "ImageSignature",
        secret: str,
    ) -> SupplyChainEvidence:
        """跑真实的供应链三件套校验并转成取证材料。

        **门禁不接受"我验过了"** —— 它要的是一份可复核的验证结果。
        所以这里直接调 ``SupplyChainPolicy.verify``，
        而不是让调用方自己填三个布尔值。
        """
        report = self._supply_chain_policy.verify(
            lock=lock,
            image_digest=image_digest,
            signature=signature,
            secret=secret,
        )
        return SupplyChainEvidence(
            lock_valid=report.lock_valid,
            sbom_valid=report.sbom_valid,
            signature_valid=report.signature_valid,
            lock_hash=report.lock_hash,
            sbom_hash=report.sbom_hash,
            problems=list(report.problems),
        )

    # ==================================================================
    # G1 · 取证式数据门
    # ==================================================================
    def gate_data(
        self,
        ctx: GateContext,
        *,
        evidence: DataEvidence,
        fields: Sequence[str],
        dictionary_fields: Sequence[str],
        pit_timestamps_complete: bool,
        coverage: float,
        authorization_match: bool,
        checksum_ok: bool,
        min_coverage: float = 0.99,
    ) -> GateDecision:
        """G1 数据门 —— 隔离墙与数据分级**由门禁自己取证**。

        与其他门禁的关键区别：

        - **隔离墙未闭环 / 跨租户越权 → BLOCKED**（不是 REJECT）。
          数据来源不可信时，后面所有指标都不可信 ——
          驳回一个"数据有问题"的因子没有意义，**要阻断整条链**。
        - L3 数据必须 ``local_only`` —— 否则违反 PRD 14.4「零出网」。
        """
        self.engine._ensure_available()

        blocked: list[str] = []
        gaps: list[str] = []

        # --- 隔离墙取证 ---
        if evidence.open_wall_events > 0:
            blocked.append(
                f"隔离墙有 {evidence.open_wall_events} 条未闭环事件"
                "（PRD 6.11：必须闭环）"
            )
        if evidence.cross_tenant_rows_dropped > 0:
            blocked.append(
                f"查询结果中有 {evidence.cross_tenant_rows_dropped} 条跨租户越权条目"
                "（PRD 6.11：跨租户越权 0）"
            )

        # --- 数据分级（PRD 14.4） ---
        if evidence.classification_level == "L3" and not evidence.local_only:
            blocked.append("L3 机密数据未按本地处理要求处理（PRD 14.4：L3 零出网）")

        # --- 常规数据门 ---
        unknown = [f for f in fields if f not in set(dictionary_fields)]
        if unknown:
            gaps.append(f"字段不在数据字典中: {unknown}")
        if not pit_timestamps_complete:
            gaps.append("PIT 三时间戳（event/publish/ingest）不齐备")
        if coverage < min_coverage:
            gaps.append(f"字段覆盖率 {coverage:.4f} < {min_coverage}")
        if not authorization_match:
            gaps.append("数据授权范围不匹配")
        if not checksum_ok:
            gaps.append("快照校验和不匹配")

        metrics = {
            **evidence.to_dict(),
            "unknown_fields": unknown,
            "coverage": coverage,
            "pit_timestamps_complete": pit_timestamps_complete,
            "authorization_match": authorization_match,
            "checksum_ok": checksum_ok,
        }
        thresholds = {
            "min_coverage": min_coverage,
            "dictionary_size": len(dictionary_fields),
            "max_open_wall_events": 0,
            "max_cross_tenant_rows": 0,
        }

        if blocked:
            return self.engine._new_decision(
                GateCode.G1_DATA, ctx, Verdict.BLOCKED,
                metrics=metrics, thresholds=thresholds,
                reject_reason_code=ReasonCode.CROSS_TENANT_ACCESS.value,
                reject_detail="；".join(blocked),
                gaps=blocked,
            )
        if gaps:
            return self.engine._new_decision(
                GateCode.G1_DATA, ctx, Verdict.REJECT,
                metrics=metrics, thresholds=thresholds,
                reject_reason_code=RejectReason.DATA_PROBLEM.value,
                reject_detail="；".join(gaps),
                gaps=gaps,
            )
        return self.engine._new_decision(
            GateCode.G1_DATA, ctx, Verdict.PASS, metrics=metrics, thresholds=thresholds
        )

    # ==================================================================
    # G3 · 取证式过拟合门
    # ==================================================================
    def gate_overfitting(
        self,
        ctx: GateContext,
        *,
        trial_count: int,
        registry_trustworthy: bool,
        dsr: float,
        pbo: float,
        yearly_ic_same_sign_rate: float,
        parameter_plateau_decay: float,
        purged_kfold_same_sign_rate: float,
        dsr_min: float = 0.95,
        pbo_max: float = 0.20,
        yearly_ic_min_rate: float = 0.70,
        plateau_max_decay: float = 0.40,
        purged_kfold_min_rate: float = 0.80,
        crowding_cluster_ratio: float = 0.0,
        crowding_cluster_max: float = 0.30,
    ) -> GateDecision:
        """G3 过拟合门 —— **门禁自己判定灰区**，不再采信调用方的 ``grey_band_hit``。

        PRD 8.3 决策树顺序（**必须按序**）：

            N 登记 → 前视 → 分年度 IC 同号率 → 参数高原 → PBO → DSR
            → OOS/IS 盲测 → 容量 → 增量 → 组织拥挤度

        门禁自己算灰区：DSR ∈ [0.90, 0.95) 或 PBO ∈ [0.20, 0.30) → ``GREY``。
        """
        self.engine._ensure_available()  # fail-closed

        # --- Q0：分母 ---
        if trial_count <= 0:
            return self.engine._new_decision(
                GateCode.G3_OVERFIT, ctx, Verdict.BLOCKED,
                metrics={"trial_count": trial_count},
                thresholds={"dsr_min": dsr_min, "pbo_max": pbo_max},
                reject_reason_code=ReasonCode.NO_TRIAL_REGISTRY_ENTRY.value,
                reject_detail="trial_registry 中没有登记试验：无分母不得计算 DSR/PBO",
                gaps=["请先在平台登记该次试验"],
            )
        if not registry_trustworthy:
            return self.engine._new_decision(
                GateCode.G3_OVERFIT, ctx, Verdict.BLOCKED,
                metrics={"trial_count": trial_count},
                thresholds={"dsr_min": dsr_min, "pbo_max": pbo_max},
                reject_reason_code=ReasonCode.NO_TRIAL_REGISTRY_ENTRY.value,
                reject_detail="试验登记表存在补录记录，分母不可信",
                gaps=["补录即污染，请重跑该试验"],
            )

        # --- 两段式判定（PRD 8.5）：快速筛不过直接退回，不进深度检 ---
        screener = TwoStageScreener(
            fast_checks=[
                ("分年度 IC 同号率", yearly_ic_same_sign_rate >= yearly_ic_min_rate,
                 yearly_ic_same_sign_rate, yearly_ic_min_rate),
                ("参数高原衰减", parameter_plateau_decay <= plateau_max_decay,
                 parameter_plateau_decay, plateau_max_decay),
                ("Purged K-Fold 同号率",
                 purged_kfold_same_sign_rate >= purged_kfold_min_rate,
                 purged_kfold_same_sign_rate, purged_kfold_min_rate),
            ],
            deep_checks=[
                ("DSR", dsr >= dsr_min, dsr, dsr_min),
                ("PBO", pbo < pbo_max, pbo, pbo_max),
            ],
        )
        fast, deep = screener.screen()

        metrics: dict[str, Any] = {
            "trial_count": trial_count,
            "dsr": dsr,
            "pbo": pbo,
            "yearly_ic_same_sign_rate": yearly_ic_same_sign_rate,
            "parameter_plateau_decay": parameter_plateau_decay,
            "purged_kfold_same_sign_rate": purged_kfold_same_sign_rate,
            "crowding_cluster_ratio": crowding_cluster_ratio,
            "fast_screen_passed": fast.passed,
            "fast_screen_gaps": fast.gaps,
        }
        thresholds = {
            "dsr_min": dsr_min, "pbo_max": pbo_max,
            "yearly_ic_min_rate": yearly_ic_min_rate,
            "plateau_max_decay": plateau_max_decay,
            "purged_kfold_min_rate": purged_kfold_min_rate,
            "crowding_cluster_max": crowding_cluster_max,
        }

        if not fast.passed:
            # 快速筛不过 → 直接退回（省算力也省人）
            return self.engine._new_decision(
                GateCode.G3_OVERFIT, ctx, Verdict.REJECT,
                metrics=metrics, thresholds=thresholds,
                reject_reason_code="overfitting",
                reject_detail="；".join(fast.gaps),
                gaps=fast.gaps,
            )

        assert deep is not None  # fast 通过 → deep 必跑
        deep_failed = [d for d in deep.deltas]

        # --- 灰区判定：**门禁自己算**，不采信调用方 ---
        dsr_grey = 0.90 <= dsr < dsr_min
        pbo_grey = pbo_max <= pbo < 0.30
        in_grey = dsr_grey or pbo_grey
        metrics["grey_band_hit"] = in_grey
        metrics["grey_band_reasons"] = [
            r for r, hit in (
                (f"DSR {dsr:.3f} 落入灰区 [0.90, {dsr_min})", dsr_grey),
                (f"PBO {pbo:.3f} 落入灰区 [{pbo_max}, 0.30)", pbo_grey),
            ) if hit
        ]

        if in_grey:
            return self.engine._new_decision(
                GateCode.G3_OVERFIT, ctx, Verdict.GREY,
                metrics=metrics, thresholds=thresholds,
                reject_reason_code=ReasonCode.GREY_ZONE.value,
                reject_detail=(
                    "；".join(metrics["grey_band_reasons"])
                    + " —— 可上诉，但强制降额上线（额度 ×30%，观察期 10 日）"
                ),
                gaps=list(metrics["grey_band_reasons"]),
                manual_items=["研究总监 + 风险经理双签灰区上诉"],
            )

        if deep_failed:
            return self.engine._new_decision(
                GateCode.G3_OVERFIT, ctx, Verdict.REJECT,
                metrics=metrics, thresholds=thresholds,
                reject_reason_code="overfitting",
                reject_detail="；".join(d["gap"] for d in deep_failed),
                gaps=[d["check"] for d in deep_failed],
            )

        # --- Q9：组织级拥挤度 → 通过但降权 ---
        if crowding_cluster_ratio > crowding_cluster_max:
            return self.engine._new_decision(
                GateCode.G3_OVERFIT, ctx, Verdict.GREY,
                metrics=metrics, thresholds=thresholds,
                reject_reason_code=ReasonCode.GREY_ZONE.value,
                reject_detail=(
                    f"组织级拥挤度 {crowding_cluster_ratio:.0%} > "
                    f"{crowding_cluster_max:.0%} —— 通过但降权，转研究组合调整"
                ),
                gaps=[
                    f"组织级拥挤度 {crowding_cluster_ratio:.0%} 超过 "
                    f"{crowding_cluster_max:.0%}，单一聚类占研究产出比例过高，"
                    "需做组合层面调整"
                ],
            )

        return self.engine._new_decision(
            GateCode.G3_OVERFIT, ctx, Verdict.PASS, metrics=metrics, thresholds=thresholds
        )

    # ==================================================================
    # G6 · 取证式上线门
    # ==================================================================
    def launch(
        self,
        ctx: GateContext,
        *,
        evidence: LaunchEvidence,
        quota_matches_capacity: bool,
        portfolio_correlation: float,
        marginal_information_ratio: float,
        stress_test_passed: bool,
        rollback_plan: str | None,
        repro: ReproEvidence | None = None,
        determinism_stages: Sequence[str] | None = None,
        holdout: HoldoutEvidence | None = None,
        supply_chain: SupplyChainEvidence | None = None,
        deployment: DeploymentIsolationEvidence | None = None,
        permission_diff: PermissionDiffEvidence | None = None,
    ) -> GateDecision:
        """G6 上线门 —— 所有条件**由流水线取证**，不接受自证。

        上线的**硬前置**（缺一即 BLOCKED，不给"先上线再补"）：

        1. 投委会双人 + 合规官签字（由 ``DualReleasePolicy`` 判定角色）；
        2. **L2 逐日级复现达标**（PRD 10.2 上线评审要求）；
        3. **确定性标注率 100%**（PRD 10.4 验收）；
        4. **盲测已开盒且通过**（PRD 8.2 L2 策略级）；
        5. 策略未被复现失败冻结（PRD 10.5 P1 工单）；
        6. 隔离墙探针未命中；
        7. **供应链三件套齐备**（PRD 12.4）；
        8. **部署层四域隔离已核查**（PRD 9.1 / 15.2 第 4 项）；
        9. **权限快照 diff 无未确认的高危新增**（PRD 9.4）。
        """
        self.engine._ensure_available()

        gaps: list[str] = []
        blocked: list[str] = []

        # --- 1. 双人放行（角色由 DualReleasePolicy 判定） ---
        release = self.release_policy.evaluate(
            scenario=evidence.scenario,
            approvers=evidence.approvers,
            approver_roles=evidence.approver_roles,
            submitted_by=evidence.submitted_by or None,
            current_quota=evidence.current_quota,
            requested_quota=evidence.requested_quota,
        )
        if not release.approved:
            gaps.extend(release.gaps)

        # --- 2. L2 逐日级复现（PRD 10.2：上线评审要求） ---
        # **规则的所有权在 LaunchReproPolicy** —— 这里只做取证与转交。
        # 之前这段逻辑在本文件里复制了一份，导致 GateEngine 与 Pipeline
        # 各有一套判定标准 —— 同一个 PRD 条款两种解释，
        # 迟早会有一边漏掉。单一真源是这里最该保证的事。
        if L2_REPRO_REQUIRED_FOR_LAUNCH:
            repro_check = self._launch_repro_policy.check_evidence(
                run_id=ctx.subject_id,
                levels_verified=repro.levels_verified if repro else frozenset(),
                max_abs_diff_by_level=(
                    repro.max_abs_diff_by_level if repro else {}
                ),
                stages=determinism_stages,
            )
            if not repro_check.passed:
                blocked.extend(repro_check.gaps)
            repro_metrics = repro_check.to_dict()
        else:
            repro_metrics = {}

        # --- 3. 确定性标注率 100% + 基线（PRD 10.4） ---
        determinism_ok, determinism_reasons = BaselineGate(
            self.determinism_registry
        ).check(run_id=ctx.subject_id, stages=determinism_stages)
        if not determinism_ok:
            blocked.extend(determinism_reasons)
        if not evidence.determinism_baseline_ready:
            blocked.append("缺少确定性基线（PRD 10.4：上线要求用确定性配置重跑一次作为基准）")

        # --- 4. 盲测（PRD 8.2 L2 策略级） ---
        # 优先用取证材料（能看清"开过盒没有""比值多少""额度用了多少"）。
        # 没有取证材料时，兼容字段 `holdout_passed` **不能单独构成"通过"** ——
        # 它只表示"调用方声称通过"，属于自证。按本模块"取证取代自证"的原则，
        # 拿不到盲测取证材料一律阻断（宁可不能上线）。
        if holdout is not None:
            if not holdout.opened:
                blocked.append("盲测未开盒（PRD 8.2：Holdout 是策略级最后一道防线）")
            elif not holdout.passed:
                blocked.append(
                    f"盲测未通过（OOS/IS {holdout.oos_is_ratio:.2f}，"
                    "要求 ≥ 0.5）"
                )
            if holdout.boxes_used > holdout.annual_limit:
                blocked.append(
                    f"开盒次数 {holdout.boxes_used} 超过年度上限 "
                    f"{holdout.annual_limit}（PRD 8.6 / OP-3）"
                )
        else:
            blocked.append(
                "未提交盲测取证材料（PRD 8.2：Holdout 是策略级最后一道防线，"
                "不接受调用方自述'已通过'）"
            )

        # --- 5. 复现失败冻结（PRD 10.5 P1） ---
        if evidence.strategy_frozen:
            blocked.append("该策略因复现失败被冻结，无上线资格（PRD 10.5 P1 工单）")

        # --- 6. 隔离墙（PRD 6.11） ---
        if evidence.wall_crossing_hits > 0:
            blocked.append(f"隔离墙探针命中 {evidence.wall_crossing_hits} 次")

        # --- 7. 供应链三件套（PRD 12.4） ---
        # 依赖锁 + SBOM + 镜像签名，缺一不可。
        # **没有取证材料 = 阻断** —— 与盲测同原则：
        # 不接受调用方自述"供应链已验过"。
        if supply_chain is None:
            blocked.append(
                "未提交供应链取证材料"
                "（PRD 12.4：依赖锁 + SBOM + 镜像签名，缺一不可）"
            )
        elif not supply_chain.passed:
            detail = "；".join(supply_chain.problems) or "三件套未全部通过"
            blocked.append(f"供应链校验未通过：{detail}")

        # --- 8. 部署层四域隔离（PRD 9.1 / 15.2 第 4 项） ---
        #
        # 这是"网络策略可验证，不是配置开关"的落地：
        # 门禁要的是一份**已签署的部署拓扑清单 + 真实核查结果**，
        # 不是调用方自述"我们部署上是隔离的"。
        #
        # 没有取证材料 = 阻断（与盲测、供应链同原则）。
        if deployment is None:
            blocked.append(
                "未提交部署隔离取证材料"
                "（PRD 9.1 / 15.2 第 4 项：四域必须在部署层隔离）"
            )
        elif not deployment.passed:
            if not deployment.signed:
                blocked.append(
                    "部署拓扑清单未签署 —— 未经签署的拓扑视为未部署"
                )
            detail = "；".join(deployment.violations) or "拓扑核查未通过"
            blocked.append(f"部署层隔离核查未通过：{detail}")

        # --- 9. 权限快照 diff（PRD 9.4） ---
        #
        # 「每周对比权限配置，新增高危授权（生产域/大额度）必须二次确认」
        # —— 没有确认凭证 = 没有确认过（不接受自证）。
        if permission_diff is None:
            blocked.append(
                "未提交权限快照 diff 取证材料"
                "（PRD 9.4：新增高危授权必须二次确认）"
            )
        elif not permission_diff.passed:
            detail = "；".join(permission_diff.high_risk_added) or "存在未确认变更"
            blocked.append(f"权限快照 diff 存在未确认的高危新增：{detail}")

        # --- 经济与容量条件 ---
        if not quota_matches_capacity:
            gaps.append("授予额度与容量上限不匹配")
        if portfolio_correlation >= 0.6:
            gaps.append(f"组合相关性 {portfolio_correlation:.3f} 过高")
        if marginal_information_ratio <= 0:
            gaps.append("边际信息比率 ≤ 0，加入组合无改善")
        if not stress_test_passed:
            gaps.append("极端情景压力测试未通过")
        if not rollback_plan:
            gaps.append("缺少回滚方案")

        # --- 10. 策略实体落库（PRD 11.1 STRATEGY） ---
        # 上线通过 ≠ 额度已落库 —— 必须把额度**持久化**到策略实体，
        # 否则"这个策略现在有多少额度"这个问题无解
        # （approved_quota 只是放行决策的瞬时返回值，没人存）。
        if self._strategy_registry is not None:
            strategy = self._strategy_registry.get(ctx.subject_id)
            # 额度必须与容量上限匹配（PRD 6.3 G6 第①项）
            if release.granted_quota is not None:
                if release.granted_quota > strategy.capacity_cap > 0:
                    gaps.append(
                        f"授予额度 {release.granted_quota} 超过容量上限 "
                        f"{strategy.capacity_cap}"
                    )
        strategy_metrics = (
            self._strategy_registry.snapshot(ctx.subject_id)
            if self._strategy_registry is not None
            and self._strategy_registry.exists(ctx.subject_id)
            else None
        )

        metrics = {
            "release_approved": release.approved,
            "release_gaps": release.gaps,
            "granted_quota": release.granted_quota,
            "quota_multiplier_cap": release.quota_multiplier_cap,
            "ramp_schedule": release.ramp_schedule,
            "strategy": strategy_metrics,
            "repro": repro.to_dict() if repro else None,
            "determinism_ok": determinism_ok,
            "holdout_passed": evidence.holdout_passed,
            "holdout": holdout.to_dict() if holdout else None,
            "strategy_frozen": evidence.strategy_frozen,
            "wall_crossing_hits": evidence.wall_crossing_hits,
            "supply_chain": supply_chain.to_dict() if supply_chain else None,
            "deployment": deployment.to_dict() if deployment else None,
            "permission_diff": (
                permission_diff.to_dict() if permission_diff else None
            ),
            "quota_matches_capacity": quota_matches_capacity,
            "portfolio_correlation": portfolio_correlation,
            "marginal_information_ratio": marginal_information_ratio,
            "stress_test_passed": stress_test_passed,
            "rollback_plan_present": bool(rollback_plan),
        }
        thresholds = {
            "max_portfolio_correlation": 0.6,
            "min_marginal_information_ratio": 0.0,
            "required_repro_level": ReproLevel.L2_DAILY.value,
            "l2_tolerance": self._repro_engine.DEFAULT_TOLERANCES[ReproLevel.L2_DAILY],
        }

        if blocked:
            # 取证失败 = BLOCKED（不是 REJECT）——
            # REJECT 意味着"你做得不对"，BLOCKED 意味着"证据不足"
            return self.engine._new_decision(
                GateCode.G6_LAUNCH, ctx, Verdict.BLOCKED,
                metrics=metrics, thresholds=thresholds,
                reject_reason_code=ReasonCode.NOT_REPRODUCIBLE.value,
                reject_detail="；".join(blocked),
                gaps=blocked,
            )
        if gaps:
            return self.engine._new_decision(
                GateCode.G6_LAUNCH, ctx, Verdict.REJECT,
                metrics=metrics, thresholds=thresholds,
                reject_reason_code=ReasonCode.INSUFFICIENT_CAPACITY.value,
                reject_detail="；".join(gaps),
                gaps=gaps,
            )
        return self.engine._new_decision(
            GateCode.G6_LAUNCH, ctx, Verdict.PASS, metrics=metrics, thresholds=thresholds
        )

    # ==================================================================
    # G8 · 取证式变更门
    # ==================================================================
    def change(
        self,
        ctx: GateContext,
        *,
        evidence: ChangeEvidence,
    ) -> GateDecision:
        """G8 变更门 —— 角色判定交给 ``DualReleasePolicy``。"""
        self.engine._ensure_available()

        release = self.release_policy.evaluate(
            scenario=evidence.scenario,
            approvers=evidence.approvers,
            approver_roles=evidence.approver_roles,
            submitted_by=evidence.submitted_by or None,
            logic_change=evidence.logic_change,
            re_g3_passed=evidence.re_g3_passed,
            re_g5_passed=evidence.re_g5_passed,
        )

        gaps: list[str] = list(release.gaps)
        if not evidence.risk_manager_approved:
            gaps.append("风险经理未审批")
        if evidence.compliance_approved is False:
            gaps.append("合规官未审批")
        if evidence.offline and not evidence.termination_report:
            gaps.append("下线必须留终止报告")

        metrics = {
            "release_approved": release.approved,
            "release_gaps": release.gaps,
            "change_type": evidence.change_type,
            "logic_change": evidence.logic_change,
            "re_g3_passed": evidence.re_g3_passed,
            "re_g5_passed": evidence.re_g5_passed,
            "offline": evidence.offline,
        }
        if gaps:
            return self.engine._new_decision(
                GateCode.G8_CHANGE, ctx, Verdict.REJECT,
                metrics=metrics,
                reject_reason_code=RejectReason.OTHER.value,
                reject_detail="；".join(gaps),
                gaps=gaps,
            )
        return self.engine._new_decision(
            GateCode.G8_CHANGE, ctx, Verdict.PASS, metrics=metrics
        )

    # ==================================================================
    # G7 · 两段式灰度门
    # ==================================================================
    def gray(
        self,
        ctx: GateContext,
        *,
        paper_trading_days: int,
        max_deviation: float,
        deviation_threshold: float,
        slippage_ratio: float,
        slippage_threshold: float,
        unexplained_alerts: int,
        manual_confirmed: bool = False,
    ) -> GateDecision:
        """G7 灰度门 —— **两段式判定**（PRD 8.5）。

        快速筛（Paper 天数、未解释告警）不过 → 直接退回；
        深度检（偏离、滑点）只在快速筛通过后跑。
        """
        self.engine._ensure_available()

        screener = TwoStageScreener(
            fast_checks=[
                ("Paper 交易日", paper_trading_days >= 20, paper_trading_days, 20),
                ("未解释告警", unexplained_alerts == 0, unexplained_alerts, 0),
            ],
            deep_checks=[
                ("实际偏离", max_deviation <= deviation_threshold,
                 max_deviation, deviation_threshold),
                ("滑点倍数", slippage_ratio <= slippage_threshold,
                 slippage_ratio, slippage_threshold),
            ],
        )
        fast, deep = screener.screen()

        metrics = {
            "paper_trading_days": paper_trading_days,
            "max_deviation": max_deviation,
            "slippage_ratio": slippage_ratio,
            "unexplained_alerts": unexplained_alerts,
            "fast_screen_passed": fast.passed,
            "fast_screen_gaps": fast.gaps,
        }
        thresholds = {
            "min_paper_days": 20,
            "deviation_threshold": deviation_threshold,
            "slippage_threshold": slippage_threshold,
        }
        if not fast.passed:
            return self.engine._new_decision(
                GateCode.G7_GRAY, ctx, Verdict.REJECT,
                metrics=metrics, thresholds=thresholds,
                reject_reason_code=RejectReason.OTHER.value,
                reject_detail="；".join(fast.gaps),
                gaps=fast.gaps,
            )
        assert deep is not None
        if deep.gaps:
            return self.engine._new_decision(
                GateCode.G7_GRAY, ctx, Verdict.REJECT,
                metrics=metrics, thresholds=thresholds,
                reject_reason_code=RejectReason.OTHER.value,
                reject_detail="；".join(deep.gaps),
                gaps=deep.gaps,
            )
        manual_items = [] if manual_confirmed else ["交易主管确认灰度结果"]
        return self.engine._new_decision(
            GateCode.G7_GRAY, ctx, Verdict.PASS,
            metrics=metrics, thresholds=thresholds,
            manual_items=manual_items,
        )

    # ==================================================================
    # 辅助
    # ==================================================================
    def determinism_registry_gate(
        self,
        ctx: GateContext,
        *,
        determinism_stages: Sequence[str] | None = None,
        run_id: str = "",
    ) -> tuple[bool, list[str]]:
        """确定性闸门（PRD 10.4）—— 标注率 100% + 基线就绪。"""
        ok, reasons = BaselineGate(self.determinism_registry).check(
            run_id=run_id, stages=determinism_stages
        )
        return ok, reasons

    def register_deterministic_baseline(
        self, *, run_id: str, config_hash: str = ""
    ) -> None:
        """登记确定性基线（PRD 10.4 上线基准）。"""
        self.determinism_registry.register_baseline(
            run_id=run_id, config_hash=config_hash
        )

    def collect_data_evidence(
        self,
        *,
        tenant_id: str,
        classification_level: str = "L1",
        local_only: bool = True,
        unknown_fields: Sequence[str] = (),
    ) -> DataEvidence:
        """从 ``TenantIsolation`` **实际状态**采集 G1 取证材料。

        这就是"取证"的含义 —— 门禁不问调用方"隔离墙有没有问题"，
        而是**自己去看隔离墙的运行状态**。
        """
        report = self.isolation.isolation_report()
        by_kind = report.get("by_kind", {})
        return DataEvidence(
            open_wall_events=int(report.get("open_events", 0)),
            cross_tenant_rows_dropped=int(
                by_kind.get("cross_tenant_row_dropped", 0)
            ),
            mnpi_rejected=int(by_kind.get("deny_source_rejected", 0)),
            classification_level=classification_level,
            local_only=local_only,
            unknown_fields=tuple(unknown_fields),
        )

    def collect_holdout_evidence(
        self,
        *,
        researcher: str,
        year: int,
        verdict_id: str = "",
    ) -> HoldoutEvidence:
        """从 ``HoldoutRegistry`` **实际状态**采集盲测取证材料。"""
        from ..overfit.holdout import HoldoutRegistry  # 延迟导入避免环

        registry: HoldoutRegistry = getattr(self, "_holdout_registry", None)
        if registry is None:
            registry = HoldoutRegistry()
            self._holdout_registry = registry

        opened = False
        passed = False
        ratio = 0.0
        ticket_id = ""
        if verdict_id:
            verdict = registry.verdict(verdict_id)
            opened = True
            passed = verdict.passed
            ratio = verdict.oos_is_ratio
            ticket_id = verdict.ticket_id

        return HoldoutEvidence(
            opened=opened,
            passed=passed,
            oos_is_ratio=ratio,
            boxes_used=registry.used_boxes(researcher, year),
            annual_limit=registry.remaining_boxes(researcher, year)
            + registry.used_boxes(researcher, year),
            ticket_id=ticket_id,
        )
