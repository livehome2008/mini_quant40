"""H4 · 试验登记（Trial Registry）。

对应 PRD 6.5 —— 这是**过拟合治理的地基**：

    "分母是过拟合检测的地基。若由人申报，失败的尝试必然被漏报，
     DSR 会被系统性高估。"（PRD 1.2 P4）

因此本模块的关键设计：

1. **服务端自增**：``TrialRegistry.register`` 由回测服务在同一事务内调用，
   调用方**无权声明"不记录"**（B5 行为的根因防御）。
2. **补录即污染**：``register`` 只接受"正在发生的试验"，
   任何"事后补录"都要求 ``backfilled=True`` 且会被标记为污染并使 ``N`` 不可信。
3. **参数扫描按组计数**：1000 组 = 1000 次。
4. **失败也计数**：G3 失败、INCONCLUSIVE 辩论全部计入 N（PRD 6.3 关键设计说明 2）。
5. **额度**：默认 200 次/人/月，超额需研究总监审批（留痕）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Sequence

from ..common.hashing import new_id
from ..common.utils import utc_now
from ..errors import BudgetExceeded, ValidationError

__all__ = [
    "TrialOutcome",
    "TrialRecord",
    "TrialQuota",
    "TrialRegistry",
    "DEFAULT_MONTHLY_QUOTA",
]

DEFAULT_MONTHLY_QUOTA = 200


class TrialOutcome(str, Enum):
    """试验结果分类（成功 / 失败 / 放弃 —— 全部计入 N）。"""

    SUCCESS = "success"
    FAILED = "failed"
    ABANDONED = "abandoned"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class TrialRecord:
    """一条试验登记记录（PRD 11.1 ``TRIAL`` 实体）。"""

    trial_id: str
    hypothesis_id: str
    hypothesis_hash: str
    factor_spec_hash: str | None
    snapshot_id: str
    config_hash: str
    run_id: str | None
    trial_index: int
    researcher: str
    outcome: TrialOutcome
    created_at: str
    backfilled: bool = False
    result_summary: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "trial_id": self.trial_id,
            "hypothesis_id": self.hypothesis_id,
            "hypothesis_hash": self.hypothesis_hash,
            "factor_spec_hash": self.factor_spec_hash,
            "snapshot_id": self.snapshot_id,
            "config_hash": self.config_hash,
            "run_id": self.run_id,
            "trial_index": self.trial_index,
            "researcher": self.researcher,
            "outcome": self.outcome.value,
            "created_at": self.created_at,
            "backfilled": self.backfilled,
            "result_summary": dict(self.result_summary),
        }


@dataclass
class TrialQuota:
    """试验额度（人 / Agent / 策略租户 四维度之一）。"""

    scope_key: str
    period: str          # 形如 "2026-12"
    limit: int = DEFAULT_MONTHLY_QUOTA
    used: int = 0
    override_approver: str | None = None

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)

    @property
    def exhausted(self) -> bool:
        return self.used >= self.limit


class TrialRegistry:
    """服务端自增的试验登记表。

    **注意**：本类不提供 ``delete`` / ``amend`` 方法。
    归档负结果 ≠ 删除记录（PRD 6.3）。
    """

    def __init__(self, default_quota: int = DEFAULT_MONTHLY_QUOTA) -> None:
        self._records: list[TrialRecord] = []
        self._default_quota = default_quota
        self._quotas: dict[tuple[str, str], TrialQuota] = {}
        self._overrides: list[dict] = []

    # ------------------------------------------------------------------
    # 登记
    # ------------------------------------------------------------------
    def register(
        self,
        *,
        hypothesis_id: str,
        hypothesis_hash: str,
        snapshot_id: str,
        config_hash: str,
        researcher: str,
        factor_spec_hash: str | None = None,
        run_id: str | None = None,
        outcome: TrialOutcome = TrialOutcome.SUCCESS,
        result_summary: dict | None = None,
        backfilled: bool = False,
        quota_scope: str | None = None,
        enforce_quota: bool = True,
    ) -> TrialRecord:
        """登记一次试验（服务端自增分母）。"""
        if not hypothesis_hash:
            raise ValidationError(
                "hypothesis_hash 不能为空（M1 一票否决第 1 项）",
                reason_code="missing_required_field",
            )
        scope_key = quota_scope or researcher
        period = utc_now().strftime("%Y-%m")
        quota = self._quotas.get((scope_key, period))
        if quota is None:
            quota = TrialQuota(scope_key=scope_key, period=period, limit=self._default_quota)
            self._quotas[(scope_key, period)] = quota

        if enforce_quota and not backfilled:
            if quota.exhausted and quota.override_approver is None:
                raise BudgetExceeded(
                    f"试验额度已用尽: {scope_key}@{period} "
                    f"({quota.used}/{quota.limit})，需研究总监审批",
                    reason_code="budget_exceeded",
                    scope=scope_key,
                    period=period,
                )
            if quota.exhausted:
                # 已获超额审批 → 记录审批留痕
                self._overrides.append(
                    {
                        "scope_key": scope_key,
                        "period": period,
                        "approver": quota.override_approver,
                        "trial_id": None,
                        "timestamp": utc_now().isoformat(),
                    }
                )

        # trial_index 必须是**真实 N 的序号**，与分母口径一致：
        # 补录记录不占位（它本来就不是真实发生的试验），
        # 否则"第 3 次试验"这种说法会与 total_trials() 对不上
        # —— 而 DSR 的分母恰恰是 total_trials()。
        # PRD 8.6：分母失真是最贵的 bug，宁可让补录记录带标记也不要污染序号。
        # 补录用 0 表示"不属于真实 N 序列"（不占位，也不与任何真实序号冲突）。
        trial_index = 0 if backfilled else self.total_trials() + 1
        record = TrialRecord(
            trial_id=new_id("trl"),
            hypothesis_id=hypothesis_id,
            hypothesis_hash=hypothesis_hash,
            factor_spec_hash=factor_spec_hash,
            snapshot_id=snapshot_id,
            config_hash=config_hash,
            run_id=run_id,
            trial_index=trial_index,
            researcher=researcher,
            outcome=outcome,
            created_at=utc_now().isoformat(),
            backfilled=backfilled,
            result_summary=dict(result_summary or {}),
        )
        self._records.append(record)
        if not backfilled:
            quota.used += 1
        return record

    def register_batch(
        self,
        count: int,
        *,
        hypothesis_id: str,
        hypothesis_hash: str,
        snapshot_id: str,
        config_hash: str,
        researcher: str,
        factor_spec_hash: str | None = None,
        outcome: TrialOutcome = TrialOutcome.SUCCESS,
        result_summary: dict | None = None,
        quota_scope: str | None = None,
    ) -> list[TrialRecord]:
        """登记参数扫描的 N 组（1000 组 = 1000 次试验）。"""
        if count <= 0:
            raise ValidationError("count 必须为正", reason_code="invalid_argument")
        return [
            self.register(
                hypothesis_id=hypothesis_id,
                hypothesis_hash=hypothesis_hash,
                snapshot_id=snapshot_id,
                config_hash=config_hash,
                researcher=researcher,
                factor_spec_hash=factor_spec_hash,
                outcome=outcome,
                result_summary=result_summary,
                quota_scope=quota_scope,
            )
            for _ in range(count)
        ]

    # ------------------------------------------------------------------
    # 额度治理
    # ------------------------------------------------------------------
    def grant_quota_override(self, scope_key: str, approver: str, extra: int = 0) -> TrialQuota:
        """研究总监审批超额（留痕）。"""
        if not approver:
            raise ValidationError("审批人不能为空", reason_code="invalid_argument")
        period = utc_now().strftime("%Y-%m")
        key = (scope_key, period)
        quota = self._quotas.get(key)
        if quota is None:
            quota = TrialQuota(scope_key=scope_key, period=period, limit=self._default_quota)
            self._quotas[key] = quota
        quota.override_approver = approver
        if extra > 0:
            quota.limit += extra
        return quota

    def quota_for(self, scope_key: str, period: str | None = None) -> TrialQuota:
        period = period or utc_now().strftime("%Y-%m")
        quota = self._quotas.get((scope_key, period))
        if quota is None:
            quota = TrialQuota(scope_key=scope_key, period=period, limit=self._default_quota)
            self._quotas[(scope_key, period)] = quota
        return quota

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    @property
    def records(self) -> tuple[TrialRecord, ...]:
        return tuple(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def total_trials(self, *, include_backfilled: bool = False) -> int:
        """真实 N —— DSR 的分母。

        默认**不含**补录记录（补录即污染，PRD 6.5 验收：补录次数 0）。
        """
        if include_backfilled:
            return len(self._records)
        return sum(1 for r in self._records if not r.backfilled)

    def count_for_hypothesis(self, hypothesis_id: str) -> int:
        """某张假设卡关联的全部历史试验数（PRD 8.6 回流计数口径）。"""
        return sum(1 for r in self._records if r.hypothesis_id == hypothesis_id)

    def failed_count(self) -> int:
        return sum(
            1 for r in self._records
            if r.outcome in (TrialOutcome.FAILED, TrialOutcome.INCONCLUSIVE)
        )

    def by_researcher(self, researcher: str) -> tuple[TrialRecord, ...]:
        return tuple(r for r in self._records if r.researcher == researcher)

    def backfilled_count(self) -> int:
        return sum(1 for r in self._records if r.backfilled)

    def is_denominator_trustworthy(self) -> bool:
        """分母是否可信 —— 有补录则不可信（PRD 8.6 缓解手段）。"""
        return self.backfilled_count() == 0

    def reconcile_with_runs(self, run_ids: Sequence[str]) -> tuple[bool, list[str]]:
        """与回测日志对账（PRD 6.5 验收：一致率 100%）。

        返回 ``(是否一致, 缺失的 run_id 列表)``。
        """
        registered = {r.run_id for r in self._records if r.run_id}
        missing = [rid for rid in run_ids if rid not in registered]
        return (not missing, missing)
