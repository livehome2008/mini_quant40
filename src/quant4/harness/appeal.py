"""H2 扩展 · 灰区上诉通道与误杀控制（PRD 8.5）。

对应 PRD 8.5 的四件套：

| 机制 | 说明 |
|---|---|
| **两段式判定** | 快速筛（秒级：字段/前视/基础统计）→ 深度检（分钟级：PBO/DSR/容量）。快速筛不过直接退回，省算力也省人 |
| **灰区上诉** | DSR 0.90–0.95、PBO 0.20–0.30 判为 ``GREY``：不通过但可上诉，需**研究总监 + 风险经理双签**，并**强制降额上线（额度 × 30%）+ 缩短观察期（10 日）** |
| **误杀度量** | 每月抽 30 条 ``REJECT`` 样本做人工复核，统计"本应通过"的比例。**误杀率 > 10% 即触发门禁参数复盘** |
| **理由透明** | 驳回必须给出"哪一项不达标、差多少、需要做到多少" |

**为什么必须有这一层**：一个只会说"不"的门禁，最终会被绕过。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from ..common.hashing import new_id, utc_now
from ..errors import ReasonCode, ValidationError

__all__ = [
    "ScreenStage",
    "ScreenResult",
    "TwoStageScreener",
    "AppealCase",
    "AppealStatus",
    "AppealDecision",
    "AppealChannel",
    "FalseKillReview",
    "FalseKillTracker",
    "GREY_QUOTA_MULTIPLIER",
    "GREY_OBSERVATION_DAYS",
    "FALSE_KILL_THRESHOLD",
    "FALSE_KILL_SAMPLE_SIZE",
]

#: 灰区上訴后的额度乘数（PRD 8.5：额度 × 30%）
GREY_QUOTA_MULTIPLIER = 0.30

#: 灰区上訴后的观察期（PRD 8.5：10 日）
GREY_OBSERVATION_DAYS = 10

#: 误杀率阈值（PRD 8.5：> 10% 触发门禁参数复盘）
FALSE_KILL_THRESHOLD = 0.10

#: 每月人工复核抽样量（PRD 8.5：30 条）
FALSE_KILL_SAMPLE_SIZE = 30


# ======================================================================
# 两段式判定
# ======================================================================
class ScreenStage(str, Enum):
    """判定阶段。"""

    FAST = "fast"      # 快速筛：秒级
    DEEP = "deep"      # 深度检：分钟级


@dataclass
class ScreenResult:
    """一段筛检的结果。"""

    stage: ScreenStage
    passed: bool
    gaps: list[str] = field(default_factory=list)
    #: 逐项"差多少、要做多少"（PRD 8.5 理由透明）
    deltas: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "passed": self.passed,
            "gaps": list(self.gaps),
            "deltas": list(self.deltas),
        }


class TwoStageScreener:
    """两段式筛检器。

    **快速筛不过 → 直接退回，不进深度检** —— 省算力也省人。
    """

    def __init__(
        self,
        *,
        fast_checks: Sequence[tuple[str, bool, Any, Any]] = (),
        deep_checks: Sequence[tuple[str, bool, Any, Any]] = (),
    ) -> None:
        # 每项检查：(名称, 是否通过, 实际值, 阈值)
        self._fast = list(fast_checks)
        self._deep = list(deep_checks)

    @staticmethod
    def _run_stage(
        stage: ScreenStage, checks: Sequence[tuple[str, bool, Any, Any]]
    ) -> ScreenResult:
        gaps: list[str] = []
        deltas: list[dict[str, Any]] = []
        for name, passed, actual, limit in checks:
            if passed:
                continue
            gaps.append(f"{name} 不达标")
            deltas.append({
                "check": name,
                "actual": actual,
                "required": limit,
                "gap": _gap_text(actual, limit),
            })
        return ScreenResult(
            stage=stage,
            passed=not gaps,
            gaps=gaps,
            deltas=deltas,
        )

    def fast_screen(self) -> ScreenResult:
        return self._run_stage(ScreenStage.FAST, self._fast)

    def deep_screen(self) -> ScreenResult:
        return self._run_stage(ScreenStage.DEEP, self._deep)

    def screen(self) -> tuple[ScreenResult, ScreenResult | None]:
        """两段式判定。

        返回 ``(快速筛结果, 深度检结果或 None)`` —— 快速筛不过时深度检为 ``None``。
        """
        fast = self.fast_screen()
        if not fast.passed:
            return fast, None
        return fast, self.deep_screen()


def _gap_text(actual: Any, limit: Any) -> str:
    """生成"差多少、要做多少"的可读描述（PRD 8.5）。"""
    try:
        a = float(actual)
        l = float(limit)
    except (TypeError, ValueError):
        return f"当前 {actual}，需要 {limit}"
    return f"当前 {a:.4f}，需要达到 {l:.4f}（差 {l - a:+.4f}）"


# ======================================================================
# 灰区上诉
# ======================================================================
class AppealStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


@dataclass
class AppealCase:
    """一条灰区上诉。"""

    appeal_id: str
    subject_id: str
    tenant_id: str
    gate_code: str
    dsr: float
    pbo: float
    dsr_grey_low: float = 0.90
    dsr_min: float = 0.95
    pbo_max: float = 0.20
    pbo_grey_high: float = 0.30
    created_at: str = field(default_factory=lambda: utc_now().isoformat())
    evidence_refs: list[str] = field(default_factory=list)

    def in_grey_band(self) -> bool:
        """是否落在灰区（两段式：任一指标落入即 GREY）。"""
        dsr_grey = self.dsr_grey_low <= self.dsr < self.dsr_min
        pbo_grey = self.pbo_max <= self.pbo < self.pbo_grey_high
        return dsr_grey or pbo_grey

    def grey_reasons(self) -> list[str]:
        reasons: list[str] = []
        if self.dsr_grey_low <= self.dsr < self.dsr_min:
            reasons.append(f"DSR {self.dsr:.3f} 落在灰区 [{self.dsr_grey_low}, {self.dsr_min})")
        if self.pbo_max <= self.pbo < self.pbo_grey_high:
            reasons.append(f"PBO {self.pbo:.3f} 落在灰区 [{self.pbo_max}, {self.pbo_grey_high})")
        return reasons

    def to_dict(self) -> dict[str, Any]:
        return {
            "appeal_id": self.appeal_id,
            "subject_id": self.subject_id,
            "tenant_id": self.tenant_id,
            "gate_code": self.gate_code,
            "dsr": self.dsr,
            "pbo": self.pbo,
            "created_at": self.created_at,
            "evidence_refs": list(self.evidence_refs),
        }


@dataclass
class AppealDecision:
    """上诉裁决。"""

    appeal_id: str
    status: AppealStatus
    reason: str = ""
    signers: list[str] = field(default_factory=list)
    granted_quota_multiplier: float | None = None
    observation_days: int | None = None
    gaps: list[str] = field(default_factory=list)

    @property
    def approved(self) -> bool:
        return self.status is AppealStatus.APPROVED

    def to_dict(self) -> dict[str, Any]:
        return {
            "appeal_id": self.appeal_id,
            "status": self.status.value,
            "reason": self.reason,
            "signers": list(self.signers),
            "granted_quota_multiplier": self.granted_quota_multiplier,
            "observation_days": self.observation_days,
            "gaps": list(self.gaps),
        }


class AppealChannel:
    """灰区上诉通道（PRD 8.5）。

    **双签**：研究总监 + 风险经理 —— 单人同意无效。
    **强制降额**：批准即额度 × 30%、观察期 10 日，不得协商。
    """

    def __init__(
        self,
        *,
        quota_multiplier: float = GREY_QUOTA_MULTIPLIER,
        observation_days: int = GREY_OBSERVATION_DAYS,
    ) -> None:
        self._quota_multiplier = quota_multiplier
        self._observation_days = observation_days
        self._cases: dict[str, AppealCase] = {}
        self._decisions: dict[str, AppealDecision] = {}

    # ------------------------------------------------------------------
    def open_appeal(
        self,
        *,
        subject_id: str,
        tenant_id: str,
        gate_code: str,
        dsr: float,
        pbo: float,
        evidence_refs: Sequence[str] = (),
    ) -> AppealCase:
        """发起上诉 —— **只有灰区的才允许发起**。"""
        case = AppealCase(
            appeal_id=new_id("apl"),
            subject_id=subject_id,
            tenant_id=tenant_id,
            gate_code=gate_code,
            dsr=dsr,
            pbo=pbo,
            evidence_refs=list(evidence_refs),
        )
        if not case.in_grey_band():
            raise ValidationError(
                "只有落在灰区的指标才可上诉（PRD 8.5）",
                reason_code=ReasonCode.INVALID_ARGUMENT,
                dsr=dsr,
                pbo=pbo,
            )
        self._cases[case.appeal_id] = case
        return case

    # ------------------------------------------------------------------
    def decide(
        self,
        appeal_id: str,
        *,
        signers: Sequence[str],
        submitted_by: str | None = None,
        reasoning: str = "",
    ) -> AppealDecision:
        """裁决上诉 —— 研究总监 + 风险经理双签。"""
        case = self._cases.get(appeal_id)
        if case is None:
            raise ValidationError(
                f"上诉不存在: {appeal_id}", reason_code=ReasonCode.NOT_FOUND
            )
        signer_list = [s for s in signers if s]
        gaps: list[str] = []
        if len(set(signer_list)) < 2:
            gaps.append("灰区上诉需要研究总监 + 风险经理双签")
        if submitted_by and submitted_by in signer_list:
            gaps.append("签署人不可自审")
        if not case.in_grey_band():
            gaps.append("指标已不在灰区，上诉失效")

        if gaps:
            decision = AppealDecision(
                appeal_id=appeal_id,
                status=AppealStatus.REJECTED,
                reason="；".join(gaps),
                signers=list(signer_list),
                gaps=gaps,
            )
        else:
            decision = AppealDecision(
                appeal_id=appeal_id,
                status=AppealStatus.APPROVED,
                reason=reasoning or "灰区上诉批准：强制降额上线",
                signers=list(signer_list),
                # 强制降额 —— 不可协商
                granted_quota_multiplier=self._quota_multiplier,
                observation_days=self._observation_days,
            )
        self._decisions[appeal_id] = decision
        return decision

    # ------------------------------------------------------------------
    def get(self, appeal_id: str) -> AppealCase:
        case = self._cases.get(appeal_id)
        if case is None:
            raise ValidationError(
                f"上诉不存在: {appeal_id}", reason_code=ReasonCode.NOT_FOUND
            )
        return case

    def decision(self, appeal_id: str) -> AppealDecision | None:
        return self._decisions.get(appeal_id)

    @property
    def cases(self) -> tuple[AppealCase, ...]:
        return tuple(self._cases.values())

    @property
    def decisions(self) -> tuple[AppealDecision, ...]:
        return tuple(self._decisions.values())

    def approved_count(self) -> int:
        return sum(1 for d in self._decisions.values() if d.approved)


# ======================================================================
# 误杀度量
# ======================================================================
@dataclass(frozen=True)
class FalseKillReview:
    """一条人工复核结论。"""

    review_id: str
    reject_id: str
    should_have_passed: bool
    reviewer: str
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "review_id": self.review_id,
            "reject_id": self.reject_id,
            "should_have_passed": self.should_have_passed,
            "reviewer": self.reviewer,
            "note": self.note,
        }


class FalseKillTracker:
    """误杀率度量（PRD 8.5）。

    每月抽 30 条 ``REJECT`` 样本做人工复核；
    **误杀率 > 10% 即触发门禁参数复盘**（自动产出复盘信号）。
    """

    def __init__(
        self,
        *,
        threshold: float = FALSE_KILL_THRESHOLD,
        sample_size: int = FALSE_KILL_SAMPLE_SIZE,
    ) -> None:
        self._threshold = threshold
        self._sample_size = sample_size
        self._reviews: list[FalseKillReview] = []

    def sample_for_review(self, reject_ids: Sequence[str], *, month: str) -> list[str]:
        """从当月 REJECT 样本中抽取待复核样本。

        抽样是**确定性的**（按 ID 排序后取前 N）—— 可复现、可追溯。
        """
        return sorted(reject_ids)[: self._sample_size]

    def review(
        self,
        *,
        reject_id: str,
        should_have_passed: bool,
        reviewer: str,
        note: str = "",
    ) -> FalseKillReview:
        if not reviewer:
            raise ValidationError("复核人不能为空", reason_code="invalid_argument")
        entry = FalseKillReview(
            review_id=new_id("fk"),
            reject_id=reject_id,
            should_have_passed=should_have_passed,
            reviewer=reviewer,
            note=note,
        )
        self._reviews.append(entry)
        return entry

    def false_kill_rate(self) -> float:
        """误杀率 = "本应通过"的驳回 / 抽检驳回。"""
        if not self._reviews:
            return 0.0
        hits = sum(1 for r in self._reviews if r.should_have_passed)
        return hits / len(self._reviews)

    def needs_parameter_review(self) -> bool:
        """误杀率超阈值 → 触发门禁参数复盘。"""
        return self.false_kill_rate() > self._threshold

    def parameter_review_signal(self) -> dict[str, Any]:
        """门禁参数复盘信号（PRD 8.5 / 18.7 第 2 项）。"""
        rate = self.false_kill_rate()
        return {
            "false_kill_rate": rate,
            "threshold": self._threshold,
            "sample_size": self._sample_size,
            "reviewed": len(self._reviews),
            "triggered": self.needs_parameter_review(),
            "action": (
                "放宽灰区 / 调整门禁阈值" if self.needs_parameter_review() else "维持现状"
            ),
        }

    @property
    def reviews(self) -> tuple[FalseKillReview, ...]:
        return tuple(self._reviews)
