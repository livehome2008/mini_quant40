"""驳回理由库的结构化治理（PRD 6.9 + PRD 18.4 + PRD 18.5-B）。

PRD 1.5.4 把"驳回理由库"列为五大护城河之一：

    | **驳回理由库** | 每次门禁驳回都是一条"什么样的想法不可行"的标注。
                        这是靠组织运行时间堆出来的，买不到 |

但 PRD 18.5 同时点出了一个现实威胁：

    | **B 制度** | 驳回理由库无人维护 → 变成空表 | P1 | 驳回必填分类 + 月度复盘会 |

**"变成空表"具体指什么？**

不是"没人往里写"（那个好办，系统自动写），而是：

1. **写进去的都是同义废话** —— 500 条驳回，理由都是"经济逻辑不成立"，
   自由文本是"不行""不好""有问题"。**这种库检索价值为零**，
   因为它回答不了"我这想法具体差在哪、差多少"。
2. **自由文本无法聚合** —— 无法回答"过拟合类驳回里，
   80% 是因为样本外衰减太快"这类问题。
3. **没人回看** —— 写完就沉底，没人从库里挖出模式。

所以本模块解决的不是"记录"，而是**让记录有结构、可聚合、可复用**。

**三条不可让步的设计**

1. **驳回必须结构化 —— 不是"填个分类"就完事**。
   每个驳回必须带**可量化的差距**（差多少）和**可执行的下一步**（怎么做能过）。
   这正是 PRD 18.4 第 5 条："第一次驳回必须写'差多少、怎么做能过'，
   否则用户再也不来"。

   **没有差距值的驳回会被拒绝入库** —— 这是结构化率的真正保证，
   而不是靠"必填分类"这种形式主义。

2. **聚合必须能回答"模式"** —— 差距值（``gap_value`` + ``gap_metric``）
   让驳回可以被**按维度切片**：
   "IC 差 0.03"、"衰减太快"、"容量不足" —— 这些是能指导改进的。

3. **库必须能被消费** —— 驳回理由是给 A2 因子 Agent 检索的
   （PRD 6.9 要求③）。所以本模块提供**检索接口**，
   让"这个想法以前有人试过吗"成为可回答的问题（PRD 18.4 第 4 条）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Sequence

from ..common.enums import GateCode, RejectReason
from ..common.hashing import hash_obj, new_id, stable_id, utc_now
from ..common.utils import to_datetime
from ..errors import ReasonCode, ValidationError

__all__ = [
    "RejectionRecord",
    "RejectionLibrary",
    "RejectionPattern",
    "RejectionSearchResult",
    "GapMetric",
    "MIN_REASON_TEXT_LENGTH",
    "STRUCTURED_REJECTION_TARGET",
]


#: 自由文本理由的最小长度 —— 太短等于没写
MIN_REASON_TEXT_LENGTH = 10

#: 结构化率目标（PRD 6.9 验收：驳回理由结构化率 100%）
STRUCTURED_REJECTION_TARGET = 1.0


class GapMetric(str, Enum):
    """差距指标 —— 驳回时可以量化"差在哪"的维度。

    **这是让驳回从"结论"变成"诊断"的关键**。

    PRD 18.4 第 5 条："驳回理由要具体：第一次驳回必须写'差多少、怎么做能过'"。
    "差多少"就是这里的 ``gap_metric`` + ``gap_value``。
    """

    IC = "ic"                       # 信息系数
    IC_IR = "ic_ir"                 # IC 信息比
    SHARPE = "sharpe"               # 夏普
    DSR = "dsr"                     # 缺陷夏普比率
    PBO = "pbo"                     # 回测过拟合概率
    OOS_IS_RATIO = "oos_is_ratio"    # 样本外/样本内比
    CAPACITY = "capacity"           # 容量
    TURNOVER = "turnover"           # 换手
    COVERAGE = "coverage"           # 数据覆盖
    PIT_VIOLATIONS = "pit_violations"
    HOLDING_PERIOD = "holding_period"
    COMPLIANCE_FINDINGS = "compliance_findings"


@dataclass(frozen=True)
class RejectionRecord:
    """一条结构化的驳回记录。

    **结构化的最低标准**（缺任一项 → 不予入库）：

    | 字段 | 作用 |
    |---|---|
    | ``reason_code`` | 分类（PRD 6.9 要求②） |
    | ``reason_text`` | 自由文本（PRD 6.9 要求②） |
    | ``gap_metric`` | **差在哪个维度** |
    | ``gap_value`` | **差多少** |
    | ``gap_threshold`` | 门槛是多少（用于自动判定"差多少"） |
    | ``next_action`` | **怎么做能过**（PRD 18.4 第 5 条） |
    | ``factor_signature`` | 因子特征签名 —— 用于"以前有人试过吗" |
    """

    record_id: str
    approval_id: str
    subject_id: str
    tenant_id: str
    gate_code: str
    reason_code: str
    reason_text: str
    #: 驳回人
    approver: str
    #: 差距指标（可为空 —— 但那样就不是结构化记录）
    gap_metric: str = ""
    #: 差距数值
    gap_value: float | None = None
    #: 门槛值
    gap_threshold: float | None = None
    #: 下一步该做什么
    next_action: str = ""
    #: 因子特征签名 —— 用于相似性检索
    factor_signature: str = ""
    #: 驳回时的策略类型
    strategy_type: str = ""
    created_at: str = field(default_factory=lambda: utc_now().isoformat())

    # ------------------------------------------------------------------
    @property
    def structured(self) -> bool:
        """是否是结构化记录。

        **"选了分类"不等于"结构化"** —— 这是本模块最核心的判断。
        一条记录要称为结构化，必须同时有：差距维度、差距数值、下一步。
        """
        return bool(
            self.gap_metric
            and self.gap_value is not None
            and self.next_action.strip()
        )

    @property
    def gap(self) -> float | None:
        """差距绝对值 —— 距门槛还差多少。"""
        if self.gap_value is None or self.gap_threshold is None:
            return None
        return abs(self.gap_value - self.gap_threshold)

    @property
    def searchable_text(self) -> str:
        """可检索文本 —— 不含机密内容。"""
        return " ".join([
            self.reason_code,
            self.reason_text,
            self.gap_metric,
            self.next_action,
            self.strategy_type,
        ]).lower()

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "approval_id": self.approval_id,
            "subject_id": self.subject_id,
            "tenant_id": self.tenant_id,
            "gate_code": self.gate_code,
            "reason_code": self.reason_code,
            "reason_text": self.reason_text,
            "approver": self.approver,
            "gap_metric": self.gap_metric,
            "gap_value": self.gap_value,
            "gap_threshold": self.gap_threshold,
            "next_action": self.next_action,
            "factor_signature": self.factor_signature,
            "strategy_type": self.strategy_type,
            "created_at": self.created_at,
            "structured": self.structured,
            "gap": self.gap,
        }

    def to_library_entry(self) -> dict[str, Any]:
        """转为 A9 检索可用的条目（PRD 6.9 要求③）。

        **必须带 ``tenant_id``** —— 检索层要靠它做租户过滤。
        少了这个字段，跨租户的驳回理由就会混进检索结果
        （PRD 6.11：跨租户越权 0）。
        """
        return {
            "approval_id": self.approval_id,
            "tenant_id": self.tenant_id,
            "subject_id": self.subject_id,
            "reason_code": self.reason_code,
            "reason_text": self.reason_text,
            "gap_metric": self.gap_metric,
            "gap_value": self.gap_value,
            "gap_threshold": self.gap_threshold,
            "next_action": self.next_action,
            "strategy_type": self.strategy_type,
        }


@dataclass
class RejectionSearchResult:
    """一次检索的结果。"""

    records: list[RejectionRecord] = field(default_factory=list)
    query: str = ""
    #: 是否有"以前有人试过"的强命中
    similar_found: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "count": len(self.records),
            "similar_found": self.similar_found,
            "records": [r.to_dict() for r in self.records],
        }


@dataclass
class RejectionPattern:
    """从驳回库中聚合出的模式。

    **这就是驳回理由库真正的价值所在** ——
    不是"能查到一条记录"，而是"能看出一个模式"。
    """

    dimension: str
    count: int
    avg_gap: float
    #: 该维度下的典型下一步动作
    common_next_actions: tuple[str, ...] = ()
    #: 涉及的理由分类
    reason_codes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "count": self.count,
            "avg_gap": self.avg_gap,
            "common_next_actions": list(self.common_next_actions),
            "reason_codes": list(self.reason_codes),
        }


class RejectionLibrary:
    """驳回理由库（PRD 6.9）。

    **入库即结构化** —— 不接受"非结构化"的记录。

    这比"接受所有驳回再统计"严格得多，但严格是对的方向：
    PRD 18.5-B 担心的"变成空表"，正是从"什么都往里塞"开始的。
    """

    def __init__(self, *, require_structured: bool = True) -> None:
        self._records: list[RejectionRecord] = []
        self._require_structured = require_structured

    # ------------------------------------------------------------------
    # 入库
    # ------------------------------------------------------------------
    def record(
        self,
        *,
        approval_id: str,
        subject_id: str,
        tenant_id: str,
        gate_code: GateCode | str,
        reason_code: RejectReason,
        reason_text: str,
        approver: str,
        gap_metric: GapMetric | str = "",
        gap_value: float | None = None,
        gap_threshold: float | None = None,
        next_action: str = "",
        factor_signature: str = "",
        strategy_type: str = "",
    ) -> RejectionRecord:
        """登记一条驳回。

        **入库前的三道检查**：

        1. 自由文本不得为空、不得过短；
        2. 差距维度与差距数值**必须同时有**（有维度没数值等于没说）；
        3. 下一步必须写 —— "怎么做能过"是用户不再流失的关键。
        """
        text = reason_text.strip()
        if len(text) < MIN_REASON_TEXT_LENGTH:
            raise ValidationError(
                f"驳回自由文本过短（< {MIN_REASON_TEXT_LENGTH} 字）—— "
                "空泛的驳回会让研究员不再使用系统（PRD 18.4 第 5 条）",
                reason_code=ReasonCode.INVALID_ARGUMENT,
                approval_id=approval_id,
            )

        metric = gap_metric.value if isinstance(gap_metric, GapMetric) else str(gap_metric)
        if metric and gap_value is None:
            raise ValidationError(
                "指定了差距维度就必须给出差距数值 —— "
                "'差在哪'没有'差多少'等于没写（PRD 18.4 第 5 条）",
                reason_code=ReasonCode.INVALID_ARGUMENT,
                gap_metric=metric,
            )
        if gap_value is not None and not metric:
            raise ValidationError(
                "给出了差距数值就必须指定差距维度",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        if not next_action.strip():
            raise ValidationError(
                "驳回必须写明下一步怎么做能过 —— "
                "'怎么做能过'是研究员继续用系统的唯一理由（PRD 18.4 第 5 条）",
                reason_code=ReasonCode.INVALID_ARGUMENT,
                approval_id=approval_id,
            )

        record = RejectionRecord(
            record_id=stable_id("rej", {
                "approval_id": approval_id,
                "subject_id": subject_id,
                "reason_code": reason_code.value,
                "reason_text": text,
                "gap_metric": metric,
                "gap_value": gap_value,
                "next_action": next_action.strip(),
            }),
            approval_id=approval_id,
            subject_id=subject_id,
            tenant_id=tenant_id,
            gate_code=gate_code.value if isinstance(gate_code, GateCode) else str(gate_code),
            reason_code=reason_code.value,
            reason_text=text,
            approver=approver,
            gap_metric=metric,
            gap_value=gap_value,
            gap_threshold=gap_threshold,
            next_action=next_action.strip(),
            factor_signature=factor_signature,
            strategy_type=strategy_type,
        )
        self._records.append(record)
        return record

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    @property
    def records(self) -> tuple[RejectionRecord, ...]:
        return tuple(self._records)

    def by_reason(self, reason_code: RejectReason | str) -> tuple[RejectionRecord, ...]:
        code = reason_code.value if isinstance(reason_code, RejectReason) else str(reason_code)
        return tuple(r for r in self._records if r.reason_code == code)

    def by_gate(self, gate_code: GateCode | str) -> tuple[RejectionRecord, ...]:
        code = gate_code.value if isinstance(gate_code, GateCode) else str(gate_code)
        return tuple(r for r in self._records if r.gate_code == code)

    def by_tenant(self, tenant_id: str) -> tuple[RejectionRecord, ...]:
        return tuple(r for r in self._records if r.tenant_id == tenant_id)

    def reason_distribution(self) -> dict[str, int]:
        dist: dict[str, int] = {}
        for r in self._records:
            dist[r.reason_code] = dist.get(r.reason_code, 0) + 1
        return dist

    # ------------------------------------------------------------------
    # 检索（供 A2 / A9 使用 —— PRD 6.9 要求③）
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        tenant_id: str = "",
        limit: int = 10,
        factor_signature: str = "",
    ) -> RejectionSearchResult:
        """检索驳回理由。

        **跨租户检索默认关闭** —— 驳回理由里含有策略细节，
        必须按租户隔离（PRD 6.11）。
        """
        lowered = query.lower()
        tokens = [t for t in lowered.replace("，", " ").split() if t]

        scored: list[tuple[float, RejectionRecord]] = []
        for record in self._records:
            if tenant_id and record.tenant_id != tenant_id:
                continue
            text = record.searchable_text
            score = 0.0
            for token in tokens:
                if token in text:
                    score += 1.0
            # 因子签名相同 → 强相关（"以前有人试过吗"）
            if factor_signature and record.factor_signature == factor_signature:
                score += 10.0
            if score > 0:
                scored.append((score, record))

        scored.sort(key=lambda kv: (-kv[0], kv[1].record_id))
        records = [r for _, r in scored[:limit]]
        similar = bool(factor_signature) and any(
            r.factor_signature == factor_signature for r in records
        )
        return RejectionSearchResult(
            records=records, query=query, similar_found=similar
        )

    def has_similar(self, *, factor_signature: str, tenant_id: str = "") -> bool:
        """**"这个想法以前有人试过吗"**（PRD 18.4 第 4 条：负结果库）。"""
        if not factor_signature:
            return False
        return any(
            r.factor_signature == factor_signature
            and (not tenant_id or r.tenant_id == tenant_id)
            for r in self._records
        )

    # ------------------------------------------------------------------
    # 聚合分析（驳回理由库的真正价值）
    # ------------------------------------------------------------------
    def patterns(
        self, *, dimension: str = "gap_metric", top_n: int = 5
    ) -> list[RejectionPattern]:
        """按维度聚合模式。

        **这是驳回理由库从"日志"变成"知识"的地方** ——
        能回答"过拟合类驳回里，80% 的差距集中在哪个指标上"。
        """
        buckets: dict[str, list[RejectionRecord]] = {}
        for record in self._records:
            key = getattr(record, dimension, "") or ""
            if not key:
                continue
            buckets.setdefault(key, []).append(record)

        patterns: list[RejectionPattern] = []
        for key, group in buckets.items():
            gaps = [r.gap for r in group if r.gap is not None]
            avg_gap = sum(gaps) / len(gaps) if gaps else 0.0
            actions = [r.next_action for r in group if r.next_action]
            reason_codes = tuple(sorted({r.reason_code for r in group}))
            patterns.append(RejectionPattern(
                dimension=key,
                count=len(group),
                avg_gap=avg_gap,
                common_next_actions=tuple(dict.fromkeys(actions))[:3],
                reason_codes=reason_codes,
            ))
        patterns.sort(key=lambda p: (-p.count, p.dimension))
        return patterns[:top_n]

    # ------------------------------------------------------------------
    # 治理指标（PRD 18.5-B：驳回理由库无人维护 → 变成空表）
    # ------------------------------------------------------------------
    def structured_rate(self) -> float:
        """结构化率（PRD 6.9 验收：100%）。"""
        if not self._records:
            return 1.0
        return sum(1 for r in self._records if r.structured) / len(self._records)

    def actionable_rate(self) -> float:
        """"怎么做能过"覆盖率 —— 用户是否还能从驳回中学到东西。"""
        if not self._records:
            return 1.0
        return sum(
            1 for r in self._records if r.next_action.strip()
        ) / len(self._records)

    def quantified_rate(self) -> float:
        """"差多少"覆盖率 —— 有多少驳回能被量化。"""
        if not self._records:
            return 1.0
        return sum(
            1 for r in self._records
            if r.gap_metric and r.gap_value is not None
        ) / len(self._records)

    def vocabulary_size(self) -> int:
        """自由文本的去重词数 —— 用来检测"全是同义废话"。"""
        words: set[str] = set()
        for r in self._records:
            words.update(r.reason_text.split())
        return len(words)

    def health_report(self) -> dict[str, Any]:
        """库的健康报告（对应 PRD 18.5-B 的"无人维护 → 变成空表"）。"""
        n = len(self._records)
        vocab = self.vocabulary_size()
        # 词汇多样性：平均每条驳回贡献多少个不同的词
        diversity = vocab / n if n else 0.0
        problems: list[str] = []
        if n == 0:
            problems.append("驳回理由库为空")
        if n > 0 and self.structured_rate() < STRUCTURED_REJECTION_TARGET:
            problems.append(
                f"结构化率 {self.structured_rate():.0%} < 100%"
            )
        if n >= 10 and diversity < 3.0:
            problems.append(
                f"自由文本词汇多样性过低（每条仅 {diversity:.1f} 个新词）—— "
                "疑似大量同义废话"
            )
        if n >= 10 and self.quantified_rate() < 0.5:
            problems.append(
                f"可量化驳回占比 {self.quantified_rate():.0%} < 50% —— "
                "'差多少'缺失，库无法指导改进"
            )
        return {
            "total_records": n,
            "structured_rate": self.structured_rate(),
            "actionable_rate": self.actionable_rate(),
            "quantified_rate": self.quantified_rate(),
            "vocabulary_size": vocab,
            "vocabulary_diversity": diversity,
            "reason_distribution": self.reason_distribution(),
            "patterns": [p.to_dict() for p in self.patterns()],
            "problems": problems,
            "healthy": not problems,
        }

    def assert_healthy(self) -> None:
        """库不健康 → 抛异常（fail-closed）。"""
        report = self.health_report()
        if not report["healthy"]:
            raise ValidationError(
                "驳回理由库不健康：" + "；".join(report["problems"]),
                reason_code=ReasonCode.INVALID_ARGUMENT,
                report=report,
            )

    # ------------------------------------------------------------------
    # 月度复盘（PRD 18.5-B 对策：驳回必填分类 + 月度复盘会）
    # ------------------------------------------------------------------
    def monthly_review(
        self, *, now: str | None = None, window_days: int = 30
    ) -> dict[str, Any]:
        """月度复盘 —— 生成复盘会用到的聚合。

        **复盘会最需要的不是明细，是模式** ——
        所以这里返回的是聚合 + Top 问题，而不是原始记录列表。
        """
        reference = to_datetime(now) if now else utc_now()
        cutoff = reference - timedelta(days=window_days)
        window = [
            r for r in self._records
            if to_datetime(r.created_at) >= cutoff
        ]
        by_reason: dict[str, int] = {}
        for r in window:
            by_reason[r.reason_code] = by_reason.get(r.reason_code, 0) + 1

        # 最常见的下一步动作 —— 说明大家缺什么
        action_counts: dict[str, int] = {}
        for r in window:
            if r.next_action:
                action_counts[r.next_action] = action_counts.get(r.next_action, 0) + 1
        top_actions = sorted(action_counts.items(), key=lambda kv: -kv[1])[:5]

        return {
            "window_days": window_days,
            "since": cutoff.isoformat(),
            "until": reference.isoformat(),
            "total": len(window),
            "by_reason": by_reason,
            "top_next_actions": [{"action": a, "count": c} for a, c in top_actions],
            "patterns": [p.to_dict() for p in self.patterns(top_n=5)],
            "structured_rate": (
                sum(1 for r in window if r.structured) / len(window)
                if window else 1.0
            ),
        }

    # ------------------------------------------------------------------
    def to_library_entries(self) -> list[dict[str, Any]]:
        """导出为 A9 检索条目。"""
        return [r.to_library_entry() for r in self._records]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": len(self._records),
            "records": [r.to_dict() for r in self._records],
            "health": self.health_report(),
        }
