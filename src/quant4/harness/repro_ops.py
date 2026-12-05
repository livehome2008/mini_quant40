"""H3 扩展 · 复现执行与失败处置（PRD 10.3 / 10.5 / 10.6）。

对应 PRD 第 10 章剩余的三块未落地部分：

1. **三方重跑机制**（PRD 10.3）
   | 谁 | 目的 | 频率 |
   |---|---|---|
   | 研究员本地 | 自查 | 随时 |
   | 平台调度 | 日常抽检 | 每日随机 5 份 |
   | 合规/审计独立重跑 | 举证 | 上线前 1 次 + 争议时 |

   "独立重跑"的含义：在**独立的计算环境**用**只读快照**重跑，不复用任何缓存。

2. **复现失败处置 SOP**（PRD 10.5）
   差异 < 1e-8 → 标注 ``tolerance_ok``；1e-8 ~ 1e-4 → P2 工单；
   > 1e-4 → P1 工单 + 冻结该策略评审资格 + 五步定位。

3. **数据快照管理**（PRD 10.6）
   不可变（WORM）、冷热分层、变更血缘、PIT 一致性测试。

**硬规则**：`unreproducible` 的策略**不得上线**（不是"降级上线"）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Sequence

from ..common.hashing import hash_obj, new_id, utc_now
from ..errors import ReasonCode, ValidationError

__all__ = [
    "RerunRole",
    "RerunRequest",
    "RerunOutcome",
    "ReproFailureTriage",
    "FiveStepDiagnosis",
    "FiveStep",
    "ReproOrchestrator",
    "SnapshotTier",
    "DataSnapshotStore",
    "SnapshotManifest",
]


# ======================================================================
# 三方重跑（PRD 10.3）
# ======================================================================
class RerunRole(str, Enum):
    """重跑主体（三方 —— 相互独立）。"""

    RESEARCHER_LOCAL = "researcher_local"
    PLATFORM_SCHEDULED = "platform_scheduled"
    COMPLIANCE_INDEPENDENT = "compliance_independent"


#: 独立重跑必须满足的条件（PRD 10.3："不复用任何缓存"）
INDEPENDENT_RERUN_ENV: dict[str, bool] = {
    "separate_cluster": True,
    "separate_account": True,
    "read_only_snapshot": True,
    "no_cache_reuse": True,
}


@dataclass(frozen=True)
class RerunRequest:
    """一次重跑请求。"""

    request_id: str
    run_id: str
    repro_bundle_hash: str
    role: RerunRole
    environment: str
    snapshot_id: str
    requested_at: str = field(default_factory=lambda: utc_now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "run_id": self.run_id,
            "repro_bundle_hash": self.repro_bundle_hash,
            "role": self.role.value,
            "environment": self.environment,
            "snapshot_id": self.snapshot_id,
            "requested_at": self.requested_at,
        }


@dataclass
class RerunOutcome:
    """一次重跑的结果。"""

    request_id: str
    run_id: str
    role: RerunRole
    consistent: bool
    max_abs_diff: float
    level: str
    classification: str
    reason_code: str | None = None
    mismatched_items: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "run_id": self.run_id,
            "role": self.role.value,
            "consistent": self.consistent,
            "max_abs_diff": self.max_abs_diff,
            "level": self.level,
            "classification": self.classification,
            "reason_code": self.reason_code,
            "mismatched_items": list(self.mismatched_items),
        }


# ======================================================================
# 复现失败处置（PRD 10.5）
# ======================================================================
class FiveStep(str, Enum):
    """五步定位顺序（PRD 10.5）。

    顺序固定：**数据快照 → 代码 → 配置 → 环境 → 外部模型**。
    """

    DATA_SNAPSHOT = "data_snapshot"
    CODE = "code"
    CONFIG = "config"
    ENVIRONMENT = "environment"
    EXTERNAL_MODEL = "external_model"


@dataclass
class ReproFailureTriage:
    """复现失败分诊。"""

    run_id: str
    classification: str          # tolerance_ok / P2 / P1
    max_abs_diff: float
    ticket_id: str
    frozen_for_review: bool
    root_cause_step: FiveStep | None = None
    resolution: str = ""
    affected_runs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "classification": self.classification,
            "max_abs_diff": self.max_abs_diff,
            "ticket_id": self.ticket_id,
            "frozen_for_review": self.frozen_for_review,
            "root_cause_step": self.root_cause_step.value if self.root_cause_step else None,
            "resolution": self.resolution,
            "affected_runs": list(self.affected_runs),
        }


@dataclass(frozen=True)
class FiveStepDiagnosis:
    """五步定位结论。"""

    step: FiveStep
    found: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step.value,
            "found": self.found,
            "detail": self.detail,
        }


# ======================================================================
# 数据快照管理（PRD 10.6）
# ======================================================================
class SnapshotTier(str, Enum):
    """冷热分层（PRD 10.6）。"""

    HOT = "hot"        # 近 3 月
    WARM = "warm"      # 3 月 – 3 年
    COLD = "cold"      # 3 年以上（压缩 + 索引保留）


@dataclass(frozen=True)
class SnapshotManifest:
    """快照清单（不可变）。"""

    snapshot_id: str
    tenant_id: str
    as_of: str
    dataset_version: str
    checksum: str
    generated_from: tuple[str, ...]
    cleaning_rules: tuple[str, ...]
    rule_version: str
    tier: SnapshotTier = SnapshotTier.HOT
    created_at: str = field(default_factory=lambda: utc_now().isoformat())
    deleted: bool = False

    def manifest_hash(self) -> str:
        return hash_obj(
            {
                "snapshot_id": self.snapshot_id,
                "checksum": self.checksum,
                "generated_from": list(self.generated_from),
                "cleaning_rules": list(self.cleaning_rules),
                "rule_version": self.rule_version,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "tenant_id": self.tenant_id,
            "as_of": self.as_of,
            "dataset_version": self.dataset_version,
            "checksum": self.checksum,
            "generated_from": list(self.generated_from),
            "cleaning_rules": list(self.cleaning_rules),
            "rule_version": self.rule_version,
            "tier": self.tier.value,
            "created_at": self.created_at,
            "deleted": self.deleted,
        }


class DataSnapshotStore:
    """WORM 快照存储（PRD 10.6）。

    - **不可变**：无 ``update`` 方法；删除需**双人 + 法务确认**；
    - **血缘**：记录"由哪些源文件生成、用什么清洗规则"，规则变更即新版本；
    - **PIT 校验**：快照必须通过"PIT 一致性测试"。
    """

    def __init__(self) -> None:
        self._manifests: dict[str, SnapshotManifest] = {}
        self._deletion_requests: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    def put(self, manifest: SnapshotManifest) -> SnapshotManifest:
        """写入快照（一次写入多次读）。"""
        if manifest.snapshot_id in self._manifests:
            raise ValidationError(
                f"快照已存在，WORM 不允许覆盖: {manifest.snapshot_id}",
                reason_code=ReasonCode.SNAPSHOT_IMMUTABLE,
            )
        self._manifests[manifest.snapshot_id] = manifest
        return manifest

    def get(self, snapshot_id: str) -> SnapshotManifest:
        manifest = self._manifests.get(snapshot_id)
        if manifest is None:
            raise ValidationError(
                f"快照不存在: {snapshot_id}", reason_code=ReasonCode.NOT_FOUND
            )
        return manifest

    def request_deletion(
        self, *, snapshot_id: str, requester: str, legal_confirmed: bool, co_approvers: Sequence[str]
    ) -> dict[str, Any]:
        """删除需双人 + 法务确认（PRD 10.6）。"""
        gaps: list[str] = []
        if not legal_confirmed:
            gaps.append("需法务确认")
        if len(set(co_approvers)) < 2:
            gaps.append("需两名不同审批人")
        if gaps:
            raise ValidationError(
                "删除快照的授权不完整: " + "；".join(gaps),
                reason_code=ReasonCode.SNAPSHOT_IMMUTABLE,
            )
        record = {
            "request_id": new_id("snapdel"),
            "snapshot_id": snapshot_id,
            "requester": requester,
            "co_approvers": list(co_approvers),
            "legal_confirmed": legal_confirmed,
            "timestamp": utc_now().isoformat(),
        }
        self._deletion_requests.append(record)
        return record

    # ------------------------------------------------------------------
    def pit_consistency_check(
        self,
        *,
        snapshot_id: str,
        as_of: str,
        realtime_features: dict[str, float],
        snapshot_features: dict[str, float],
        tolerance: float = 1e-9,
    ) -> bool:
        """PIT 一致性测试。

        "用 as_of=T 的快照算出的特征，与 T 日实时算的一致"（PRD 10.6）。
        """
        self.get(snapshot_id)
        keys = set(realtime_features) | set(snapshot_features)
        if not keys:
            return False
        for key in keys:
            a = realtime_features.get(key)
            b = snapshot_features.get(key)
            if a is None or b is None:
                return False
            if abs(a - b) > tolerance:
                return False
        return True

    def lineage(self, snapshot_id: str) -> dict[str, Any]:
        """快照血缘：源文件 + 清洗规则 + 规则版本。"""
        manifest = self.get(snapshot_id)
        return {
            "snapshot_id": manifest.snapshot_id,
            "generated_from": list(manifest.generated_from),
            "cleaning_rules": list(manifest.cleaning_rules),
            "rule_version": manifest.rule_version,
        }

    def retier(self, *, snapshot_id: str, tier: SnapshotTier) -> SnapshotManifest:
        """调整冷热层级（**不改变内容** —— 只改存储位置）。"""
        manifest = self.get(snapshot_id)
        updated = SnapshotManifest(
            snapshot_id=manifest.snapshot_id,
            tenant_id=manifest.tenant_id,
            as_of=manifest.as_of,
            dataset_version=manifest.dataset_version,
            checksum=manifest.checksum,
            generated_from=manifest.generated_from,
            cleaning_rules=manifest.cleaning_rules,
            rule_version=manifest.rule_version,
            tier=tier,
            created_at=manifest.created_at,
        )
        self._manifests[snapshot_id] = updated
        return updated

    @property
    def manifests(self) -> tuple[SnapshotManifest, ...]:
        return tuple(self._manifests.values())

    @property
    def deletion_requests(self) -> list[dict[str, Any]]:
        return list(self._deletion_requests)


# ======================================================================
# 重跑编排
# ======================================================================
class ReproOrchestrator:
    """三方重跑编排 + 失败处置（PRD 10.3 / 10.5）。

    **独立重跑的前置条件是硬性的**：独立集群 + 独立账号 + 只读快照 +
    不复用缓存 —— 任一不满足则**不允许**标记为"合规独立重跑"。
    """

    def __init__(self) -> None:
        self._requests: dict[str, RerunRequest] = {}
        self._outcomes: dict[str, RerunOutcome] = {}
        self._triages: list[ReproFailureTriage] = []
        self._frozen_runs: set[str] = set()

    # ------------------------------------------------------------------
    def request_rerun(
        self,
        *,
        run_id: str,
        repro_bundle_hash: str,
        role: RerunRole,
        environment: str,
        snapshot_id: str,
    ) -> RerunRequest:
        request = RerunRequest(
            request_id=new_id("rerun"),
            run_id=run_id,
            repro_bundle_hash=repro_bundle_hash,
            role=role,
            environment=environment,
            snapshot_id=snapshot_id,
        )
        self._requests[request.request_id] = request
        return request

    def assert_independent(self, request: RerunRequest, environment_flags: dict[str, bool]) -> None:
        """合规独立重跑的前置条件校验。"""
        if request.role is not RerunRole.COMPLIANCE_INDEPENDENT:
            return
        missing = [
            key for key, required in INDEPENDENT_RERUN_ENV.items()
            if not environment_flags.get(key, False)
        ]
        if missing:
            raise ValidationError(
                f"独立重跑环境不合规，缺失: {missing}",
                reason_code=ReasonCode.INVALID_ARGUMENT,
                missing=missing,
            )

    def record_outcome(
        self,
        *,
        request_id: str,
        consistent: bool,
        max_abs_diff: float,
        level: str,
        mismatched_items: Sequence[str] = (),
    ) -> RerunOutcome:
        request = self._requests.get(request_id)
        if request is None:
            raise ValidationError(
                f"重跑请求不存在: {request_id}", reason_code=ReasonCode.NOT_FOUND
            )
        classification = self.classify(max_abs_diff) if not consistent else "OK"
        outcome = RerunOutcome(
            request_id=request_id,
            run_id=request.run_id,
            role=request.role,
            consistent=consistent,
            max_abs_diff=max_abs_diff,
            level=level,
            classification=classification,
            reason_code=None if consistent else ReasonCode.NOT_REPRODUCIBLE,
            mismatched_items=list(mismatched_items),
        )
        self._outcomes[request_id] = outcome
        return outcome

    # ------------------------------------------------------------------
    @staticmethod
    def classify(max_abs_diff: float) -> str:
        """按差异量级分类（PRD 10.5）。"""
        if max_abs_diff < 1e-8:
            return "tolerance_ok"
        if max_abs_diff < 1e-4:
            return "P2"
        return "P1"

    def triage(self, *, run_id: str, max_abs_diff: float) -> ReproFailureTriage:
        """失败分诊 → 生成工单 + 冻结评审资格。"""
        classification = self.classify(max_abs_diff)
        triage = ReproFailureTriage(
            run_id=run_id,
            classification=classification,
            max_abs_diff=max_abs_diff,
            ticket_id=new_id("P1" if classification == "P1" else "P2"),
            # P1 才冻结评审资格（PRD 10.5）
            frozen_for_review=classification == "P1",
        )
        self._triages.append(triage)
        if classification == "P1":
            self._frozen_runs.add(run_id)
        return triage

    def diagnose(
        self,
        *,
        triage: ReproFailureTriage,
        checks: dict[FiveStep, FiveStepDiagnosis],
    ) -> ReproFailureTriage:
        """五步定位：按固定顺序找到第一个根因。"""
        for step in FiveStep:
            result = checks.get(step)
            if result is not None and result.found:
                triage.root_cause_step = step
                triage.resolution = result.detail
                return triage
        triage.resolution = "未找到根因 → 标记 unreproducible，该策略不得上线"
        return triage

    def mark_unreproducible(self, *, run_id: str) -> ReproFailureTriage:
        """标记 unreproducible（PRD 10.5 关键规则：不得上线）。"""
        triage = ReproFailureTriage(
            run_id=run_id,
            classification="P1",
            max_abs_diff=float("inf"),
            ticket_id=new_id("P1"),
            frozen_for_review=True,
            resolution="标记 unreproducible：不可复现 = 不可举证 = 不得上线",
        )
        self._triages.append(triage)
        self._frozen_runs.add(run_id)
        return triage

    # ------------------------------------------------------------------
    def is_frozen(self, run_id: str) -> bool:
        """该 run 是否被冻结评审资格。"""
        return run_id in self._frozen_runs

    def assert_launchable(self, run_id: str) -> None:
        """上线前校验 —— 不可复现的策略**不得上线**。"""
        if self.is_frozen(run_id):
            raise ValidationError(
                f"策略 {run_id} 被标记为不可复现，不得上线",
                reason_code=ReasonCode.REPRO_UNREPRODUCIBLE,
                run_id=run_id,
            )

    @property
    def triages(self) -> tuple[ReproFailureTriage, ...]:
        return tuple(self._triages)

    @property
    def outcomes(self) -> tuple[RerunOutcome, ...]:
        return tuple(self._outcomes.values())

    def sampling_rate(self, *, total_bundles: int, sample_size: int = 5) -> float:
        """每日随机抽检比例（PRD 10.3：每日随机 5 份）。"""
        if total_bundles <= 0:
            return 0.0
        return sample_size / total_bundles

    def consistency_report(self) -> dict[str, Any]:
        """复现抽检一致率（PRD 15.4 护栏 2：100%）。"""
        outcomes = list(self._outcomes.values())
        if not outcomes:
            return {"total": 0, "consistent": 0, "rate": 1.0, "unreproducible": 0}
        consistent = sum(1 for o in outcomes if o.consistent)
        return {
            "total": len(outcomes),
            "consistent": consistent,
            "rate": consistent / len(outcomes),
            "unreproducible": len(self._frozen_runs),
        }
