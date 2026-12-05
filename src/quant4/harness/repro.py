"""H3 · 复现引擎（Repro Engine）。

对应 PRD 第 10 章：
- **五元组指纹**：``code_sha`` / ``data_snapshot_id`` / ``config_hash`` /
  ``env_digest`` / ``random_seed``；
- **隐藏的第六元**：``cost_model_version`` 与 ``risk_model_version`` 必须单独登记；
- **三级复现标准**：L1 结果级 / L2 逐日级 / L3 撮合级；
- **非确定性显式声明**：``nondeterministic=true`` + 容差区间，不允许"假装确定"。

本模块只做**确定性**的指纹计算与一致性比对；
实际的重跑由上层服务调度。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from pydantic import Field, field_validator

from ..common.hashing import hash_obj
from ..common.utils import mean
from ..domain.base import Artifact
from ..errors import ReasonCode, ValidationError

__all__ = [
    "ReproLevel",
    "ReproBundle",
    "ReproEngine",
    "ReproComparison",
]


class ReproLevel(str, Enum):
    """复现级别（PRD 10.2）。"""

    L1_RESULT = "L1"   # 绩效指标一致，容差 1e-6（相对）
    L2_DAILY = "L2"     # 逐日收益序列一致，容差 1e-8 —— 上线要求
    L3_MATCH = "L3"     # 每笔成交完全一致 —— 争议仲裁


@dataclass(frozen=True)
class ReproBundle:
    """复现五元组 + 外部模型版本。

    对应 PRD 11.1 的 ``REPRO_BUNDLE`` 实体与 M1 一票否决第 3 项。
    """

    run_id: str
    code_sha: str
    data_snapshot_id: str
    config_hash: str
    env_digest: str
    random_seed: int
    cost_model_version: str
    risk_model_version: str
    calendar_version: str
    nondeterministic: bool = False
    tolerance: float = 1e-8
    nondeterminism_reasons: tuple[str, ...] = ()

    def fingerprint(self) -> dict[str, Any]:
        """完整指纹字典（含第六元）。"""
        return {
            "code_sha": self.code_sha,
            "data_snapshot_id": self.data_snapshot_id,
            "config_hash": self.config_hash,
            "env_digest": self.env_digest,
            "random_seed": self.random_seed,
            "cost_model_version": self.cost_model_version,
            "risk_model_version": self.risk_model_version,
            "calendar_version": self.calendar_version,
        }

    @property
    def fingerprint_hash(self) -> str:
        """指纹的确定性哈希 —— 五元组任一项变化都会改变它。"""
        return hash_obj(self.fingerprint())

    def bundle_hash(self) -> str:
        """整个 bundle 的哈希（用于反查是否被偷换）。"""
        return hash_obj(
            {
                "run_id": self.run_id,
                **self.fingerprint(),
                "nondeterministic": self.nondeterministic,
                "tolerance": self.tolerance,
                "nondeterminism_reasons": list(self.nondeterminism_reasons),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "run_id": self.run_id,
            **self.fingerprint(),
            "nondeterministic": self.nondeterministic,
            "tolerance": self.tolerance,
            "nondeterminism_reasons": list(self.nondeterminism_reasons),
        }
        payload["bundle_hash"] = self.bundle_hash()
        return payload


class ReproBundleArtifact(Artifact):
    """落证据链的 repro_bundle 工件。"""

    run_id: str
    code_sha: str
    data_snapshot_id: str
    config_hash: str
    env_digest: str
    random_seed: int
    cost_model_version: str
    risk_model_version: str
    calendar_version: str
    nondeterministic: bool = False
    tolerance: float = 1e-8
    nondeterminism_reasons: list[str] = Field(default_factory=list)

    @field_validator("tolerance")
    @classmethod
    def _tolerance_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("tolerance 必须为正")
        return v


@dataclass
class ReproComparison:
    """复现比对结果。"""

    level: ReproLevel
    consistent: bool
    max_abs_diff: float
    mismatched_items: list[str] = field(default_factory=list)
    within_tolerance: bool = True
    reason_code: ReasonCode | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level.value,
            "consistent": self.consistent,
            "max_abs_diff": self.max_abs_diff,
            "mismatched_items": list(self.mismatched_items),
            "within_tolerance": self.within_tolerance,
            "reason_code": self.reason_code.value if self.reason_code else None,
            "detail": dict(self.detail),
        }


class ReproEngine:
    """复现引擎：指纹构建 + 三级一致性比对。"""

    #: 各级别的默认容差（PRD 10.2）
    DEFAULT_TOLERANCES = {
        ReproLevel.L1_RESULT: 1e-6,
        ReproLevel.L2_DAILY: 1e-8,
        ReproLevel.L3_MATCH: 0.0,
    }

    def __init__(self, tolerances: dict[ReproLevel, float] | None = None) -> None:
        self._tolerances = dict(self.DEFAULT_TOLERANCES)
        if tolerances:
            self._tolerances.update(tolerances)

    # ------------------------------------------------------------------
    # 指纹
    # ------------------------------------------------------------------
    def build_config_hash(self, config: dict[str, Any]) -> str:
        """计算 ``config_hash``。

        PRD 10.1 常见坑：漏记日历版本 / 复权方式 / 中性化方式 → 结果漂移。
        因此这里对关键键做**存在性校验**，缺键直接报错而不是静默放行。
        """
        required = ("start_date", "end_date", "rebalance", "holding_period")
        missing = [k for k in required if k not in config]
        if missing:
            raise ValidationError(
                f"config 缺少必需字段: {missing}",
                reason_code=ReasonCode.MISSING_REQUIRED_FIELD,
            )
        return hash_obj(config)

    def build_bundle(
        self,
        *,
        run_id: str,
        code_sha: str,
        data_snapshot_id: str,
        config: dict[str, Any],
        env_digest: str,
        random_seed: int,
        cost_model_version: str,
        risk_model_version: str,
        calendar_version: str,
        nondeterministic: bool = False,
        nondeterminism_reasons: Sequence[str] = (),
    ) -> ReproBundle:
        """构建复现五元组 bundle。"""
        if nondeterministic and not nondeterminism_reasons:
            raise ValidationError(
                "声明 nondeterministic=true 时必须给出非确定性来源",
                reason_code=ReasonCode.NONDETERMINISTIC_UNDECLARED,
            )
        if not env_digest or ":" not in env_digest:
            # PRD 10.1：env_digest 必须是镜像 digest，不是 tag
            raise ValidationError(
                "env_digest 必须是镜像 digest（含 @sha256:），不能是 tag",
                reason_code=ReasonCode.NONDETERMINISTIC_UNDECLARED,
            )
        return ReproBundle(
            run_id=run_id,
            code_sha=code_sha,
            data_snapshot_id=data_snapshot_id,
            config_hash=self.build_config_hash(config),
            env_digest=env_digest,
            random_seed=random_seed,
            cost_model_version=cost_model_version,
            risk_model_version=risk_model_version,
            calendar_version=calendar_version,
            nondeterministic=nondeterministic,
            tolerance=self._tolerances[ReproLevel.L2_DAILY],
            nondeterminism_reasons=tuple(nondeterminism_reasons),
        )

    # ------------------------------------------------------------------
    # 比对
    # ------------------------------------------------------------------
    def compare_fingerprints(
        self, original: ReproBundle, replica: ReproBundle
    ) -> ReproComparison:
        """比对两次运行的复现指纹是否完全一致。"""
        mismatched: list[str] = []
        for key, value in original.fingerprint().items():
            if getattr(replica, key) != value:
                mismatched.append(key)
        consistent = not mismatched
        return ReproComparison(
            level=ReproLevel.L1_RESULT,
            consistent=consistent,
            max_abs_diff=0.0 if consistent else 1.0,
            mismatched_items=mismatched,
            within_tolerance=consistent,
            reason_code=None if consistent else ReasonCode.NOT_REPRODUCIBLE,
            detail={"comparison": "fingerprint"},
        )

    def compare_results(
        self,
        original: dict[str, float],
        replica: dict[str, float],
        *,
        level: ReproLevel = ReproLevel.L1_RESULT,
        nondeterministic: bool = False,
    ) -> ReproComparison:
        """L1 结果级比对：绩效指标相对误差 ≤ 容差。"""
        tolerance = self._tolerances[level]
        if nondeterministic:
            tolerance = max(tolerance, 1e-3)  # 非确定性宽容差由 bundle 声明
        keys = set(original) | set(replica)
        mismatched: list[str] = []
        max_diff = 0.0
        for key in sorted(keys):
            a = original.get(key)
            b = replica.get(key)
            if a is None or b is None:
                mismatched.append(key)
                max_diff = max(max_diff, 1.0)
                continue
            denom = max(abs(a), 1e-12)
            rel = abs(a - b) / denom
            max_diff = max(max_diff, rel)
            if rel > tolerance:
                mismatched.append(key)
        consistent = not mismatched
        return ReproComparison(
            level=level,
            consistent=consistent,
            max_abs_diff=max_diff,
            mismatched_items=mismatched,
            within_tolerance=consistent,
            reason_code=None if consistent else ReasonCode.NOT_REPRODUCIBLE,
            detail={"tolerance": tolerance, "nondeterministic": nondeterministic},
        )

    def compare_daily_series(
        self,
        original: Sequence[float],
        replica: Sequence[float],
        *,
        nondeterministic: bool = False,
    ) -> ReproComparison:
        """L2 逐日级比对：每日收益逐点差异 ≤ 1e-8。"""
        tolerance = self._tolerances[ReproLevel.L2_DAILY]
        if nondeterministic:
            tolerance = max(tolerance, 1e-3)
        mismatched: list[str] = []
        max_diff = 0.0
        if len(original) != len(replica):
            return ReproComparison(
                level=ReproLevel.L2_DAILY,
                consistent=False,
                max_abs_diff=float("inf"),
                mismatched_items=["length"],
                within_tolerance=False,
                reason_code=ReasonCode.NOT_REPRODUCIBLE,
                detail={"expected_len": len(original), "actual_len": len(replica)},
            )
        for idx, (a, b) in enumerate(zip(original, replica)):
            diff = abs(a - b)
            max_diff = max(max_diff, diff)
            if diff > tolerance:
                mismatched.append(str(idx))
        consistent = not mismatched
        return ReproComparison(
            level=ReproLevel.L2_DAILY,
            consistent=consistent,
            max_abs_diff=max_diff,
            mismatched_items=mismatched[:100],
            within_tolerance=consistent,
            reason_code=None if consistent else ReasonCode.NOT_REPRODUCIBLE,
            detail={"tolerance": tolerance, "nondeterministic": nondeterministic},
        )

    def compare_fills(
        self,
        original: Sequence[dict[str, Any]],
        replica: Sequence[dict[str, Any]],
        *,
        nondeterministic: bool = False,
    ) -> ReproComparison:
        """L3 撮合级比对：每笔成交完全一致。"""
        if len(original) != len(replica):
            return ReproComparison(
                level=ReproLevel.L3_MATCH,
                consistent=False,
                max_abs_diff=float("inf"),
                mismatched_items=["length"],
                within_tolerance=False,
                reason_code=ReasonCode.NOT_REPRODUCIBLE,
                detail={"expected_len": len(original), "actual_len": len(replica)},
            )
        mismatched: list[str] = []
        for idx, (a, b) in enumerate(zip(original, replica)):
            if a != b:
                mismatched.append(str(idx))
        consistent = not mismatched
        return ReproComparison(
            level=ReproLevel.L3_MATCH,
            consistent=consistent,
            max_abs_diff=0.0 if consistent else 1.0,
            mismatched_items=mismatched[:100],
            within_tolerance=consistent,
            reason_code=None if consistent else ReasonCode.NOT_REPRODUCIBLE,
            detail={"nondeterministic": nondeterministic, "fills": len(original)},
        )

    # ------------------------------------------------------------------
    # 复现失败处置（PRD 10.5）
    # ------------------------------------------------------------------
    @staticmethod
    def classify_failure(max_diff: float) -> str:
        """按差异量级分类复现失败（PRD 10.5 决策树）。"""
        if max_diff < 1e-8:
            return "tolerance_ok"
        if max_diff < 1e-4:
            return "P2"
        return "P1"

    @staticmethod
    def average(values: Sequence[float]) -> float:
        return mean(values)
