"""半年治理复审（PRD 18.7）。

PRD 18.7 列出"半年后必须复盘的五件事"：

| # | 复盘项 | 判据 |
|---|---|---|
| 1 | 门禁驳回率是否落在 60–80% | 偏离则调参 |
| 2 | 误杀率是否 ≤ 10% | 超则放宽灰区 |
| 3 | 试验额度是否被系统性用尽 | 若是，说明额度太低或研究方式有问题 |
| 4 | 是否有策略绕过门禁上线 | 有则立即审计 |
| 5 | 有效因子产出率是否上升 | 若未上升，说明平台只提升了"产量"没提升"质量" |

**为什么这五件事要单独做，而不是每月看一次指标就够**：

因为它们的**处置动作完全不同**：

- 第 1、2 项是**调参**（改门禁阈值、放宽灰区）；
- 第 3 项是**改额度**（可能是额度太低，也可能是研究方式有问题）；
- 第 4 项是**立即审计**（不是复盘，是事故）；
- 第 5 项是**判断平台是否真的有用**（最根本的一条）。

第 5 项最容易被糊弄：产出量上升很容易（多雇人、多跑参数），
产出**率**上升才说明质量也提升了。如果只盯绝对产出数，
平台会很快退化成"一个更快的参数穷举器"。

本模块的设计要点：

1. **每项复盘都必须给出处置建议**，不能只报数字 ——
   "驳回率 45%" 必须对应"调参：收紧 X 阈值"这样的具体动作；
2. **第 4 项是硬阻断** —— 发现绕审策略，复审不通过且必须触发审计；
3. **第 5 项看趋势不看单点** —— 需要前一个周期的数据才能判断"是否上升"；
4. **阈值复用 metrics 的护栏表** —— 不另写一份（漂移风险）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from ..common.hashing import new_id, utc_now
from ..errors import ReasonCode, ValidationError
from .metrics import GUARDRAILS, NORTH_STAR, MetricStatus

__all__ = [
    "ReviewItemCode",
    "ReviewVerdict",
    "ReviewFinding",
    "GovernanceReview",
    "GovernanceReviewer",
]


class ReviewItemCode(str, Enum):
    """五个复盘项。"""

    GATE_REJECT_RATE = "gate_reject_rate"
    FALSE_KILL_RATE = "false_kill_rate"
    TRIAL_QUOTA_EXHAUSTION = "trial_quota_exhaustion"
    GATE_BYPASS = "gate_bypass"
    FACTOR_YIELD_TREND = "factor_yield_trend"


class ReviewVerdict(str, Enum):
    """复盘结论。"""

    OK = "ok"
    #: 偏离但可接受 —— 观察
    WATCH = "watch"
    #: 偏离且必须处置 —— 调参 / 改额度
    ACTION_REQUIRED = "action_required"
    #: 立即审计（不等待）
    IMMEDIATE_AUDIT = "immediate_audit"


@dataclass
class ReviewFinding:
    """一项复盘的结论。"""

    code: ReviewItemCode
    verdict: ReviewVerdict
    #: 实际值
    actual: float | None
    #: 判据（来自护栏表或 PRD）
    criterion: str
    #: 处置建议 —— **必须具体**，不能是"需要关注"这种废话
    action: str
    #: 支撑证据
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def needs_action(self) -> bool:
        return self.verdict in (
            ReviewVerdict.ACTION_REQUIRED,
            ReviewVerdict.IMMEDIATE_AUDIT,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "verdict": self.verdict.value,
            "actual": self.actual,
            "criterion": self.criterion,
            "action": self.action,
            "evidence": dict(self.evidence),
        }


@dataclass
class GovernanceReview:
    """一次半年复审的完整结果。"""

    review_id: str
    period: str
    findings: list[ReviewFinding]
    created_at: str
    #: 是否需要立即审计
    requires_audit: bool = False
    #: 复审结论
    passed: bool = True
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "review_id": self.review_id,
            "period": self.period,
            "findings": [f.to_dict() for f in self.findings],
            "requires_audit": self.requires_audit,
            "passed": self.passed,
            "summary": self.summary,
            "created_at": self.created_at,
        }


class GovernanceReviewer:
    """半年治理复审执行器（PRD 18.7）。

    输入是**一个周期的观测数据**，输出是五项结论 + 处置建议。
    """

    def __init__(self) -> None:
        self._bands = {b.metric: b for b in GUARDRAILS}

    # ------------------------------------------------------------------
    def review(
        self,
        *,
        period: str,
        #: 第 1 项：门禁提交数与驳回数
        gate_submitted: int = 0,
        gate_rejected: int = 0,
        #: 第 2 项：人工复核"本应通过"的驳回数 / 抽检驳回数
        false_kill_count: int = 0,
        false_kill_sampled: int = 0,
        #: 第 3 项：额度耗尽的人次数 / 总人数
        quota_exhausted_researchers: int = 0,
        total_researchers: int = 0,
        #: 第 4 项：绕开门禁上线的策略数
        bypassed_strategies: int = 0,
        #: 第 5 项：本周期与上周期��有效因子产出率
        factor_yield_current: float | None = None,
        factor_yield_previous: float | None = None,
    ) -> GovernanceReview:
        """执行复审。"""
        findings: list[ReviewFinding] = []

        # --- 第 1 项：门禁驳回率 60–80% ---
        findings.append(self._review_reject_rate(gate_submitted, gate_rejected))

        # --- 第 2 项：误杀率 ≤ 10% ---
        findings.append(
            self._review_false_kill(false_kill_count, false_kill_sampled)
        )

        # --- 第 3 项：试验额度是否被系统性用尽 ---
        findings.append(
            self._review_quota_exhaustion(
                quota_exhausted_researchers, total_researchers
            )
        )

        # --- 第 4 项：是否有策略绕过门禁上线 ---
        findings.append(self._review_gate_bypass(bypassed_strategies))

        # --- 第 5 项：有效因子产出率是否上升 ---
        findings.append(
            self._review_yield_trend(factor_yield_current, factor_yield_previous)
        )

        requires_audit = any(
            f.verdict is ReviewVerdict.IMMEDIATE_AUDIT for f in findings
        )
        needs_action = [f for f in findings if f.needs_action]
        passed = not needs_action

        if requires_audit:
            summary = "发现绕审策略上线 —— 立即审计，不等待复审会"
        elif needs_action:
            summary = f"{len(needs_action)} 项需处置：" + "；".join(
                f"{f.code.value}: {f.action}" for f in needs_action
            )
        else:
            summary = "五项复盘均在判据内"

        return GovernanceReview(
            review_id=new_id("rev"),
            period=period,
            findings=findings,
            created_at=utc_now().isoformat(),
            requires_audit=requires_audit,
            passed=passed,
            summary=summary,
        )

    # ------------------------------------------------------------------
    # 五项复盘的具体判据
    # ------------------------------------------------------------------
    def _review_reject_rate(self, submitted: int, rejected: int) -> ReviewFinding:
        band = self._bands["gate_reject_rate"]
        if submitted == 0:
            return ReviewFinding(
                code=ReviewItemCode.GATE_REJECT_RATE,
                verdict=ReviewVerdict.WATCH,
                actual=None,
                criterion=f"{band.lower:.0%}–{band.upper:.0%}",
                action="无提交数据，复审推迟到有足够样本的周期",
                evidence={"submitted": submitted, "rejected": rejected},
            )
        rate = rejected / submitted
        status = band.classify(rate)
        if status is MetricStatus.ON_TARGET:
            verdict = ReviewVerdict.OK
            action = "驳回率在 60%–80% 判据内，门禁参数维持不变"
        elif rate < band.lower:
            verdict = ReviewVerdict.ACTION_REQUIRED
            action = (
                f"驳回率 {rate:.0%} 低于 {band.lower:.0%} —— 门禁偏松，"
                "应收紧门禁阈值（优先检查 G0 字段完整性与 G2 预注册校验）"
            )
        else:
            verdict = ReviewVerdict.ACTION_REQUIRED
            action = (
                f"驳回率 {rate:.0%} 高于 {band.upper:.0%} —— 门禁偏严或研究质量下滑，"
                "应复盘驳回原因分布（是否集中在单一门禁）"
            )
        return ReviewFinding(
            code=ReviewItemCode.GATE_REJECT_RATE,
            verdict=verdict,
            actual=rate,
            criterion=f"{band.lower:.0%}–{band.upper:.0%}",
            action=action,
            evidence={"submitted": submitted, "rejected": rejected},
        )

    def _review_false_kill(self, count: int, sampled: int) -> ReviewFinding:
        band = self._bands["false_kill_rate"]
        if sampled == 0:
            return ReviewFinding(
                code=ReviewItemCode.FALSE_KILL_RATE,
                verdict=ReviewVerdict.WATCH,
                actual=None,
                criterion=f"≤ {band.upper:.0%}",
                action="本周期无人工复核样本，误杀率无法评估 —— 需安排月度复核",
                evidence={"count": count, "sampled": sampled},
            )
        rate = count / sampled
        status = band.classify(rate)
        if status is MetricStatus.ON_TARGET:
            verdict = ReviewVerdict.OK
            action = f"误杀率 {rate:.0%} 在 10% 判据内，灰区宽度维持"
        else:
            verdict = ReviewVerdict.ACTION_REQUIRED
            action = (
                f"误杀率 {rate:.0%} 超过 {band.upper:.0%} —— "
                "应放宽灰区（DSR 灰区或 PBO 灰区）或补齐登记样本以缩小不确定性"
            )
        return ReviewFinding(
            code=ReviewItemCode.FALSE_KILL_RATE,
            verdict=verdict,
            actual=rate,
            criterion=f"≤ {band.upper:.0%}",
            action=action,
            evidence={"count": count, "sampled": sampled},
        )

    def _review_quota_exhaustion(
        self, exhausted: int, total: int
    ) -> ReviewFinding:
        """第 3 项：试验额度是否被**系统性**用尽。

        "系统性"是关键 —— 一个人用尽可能是他自己在做参数扫描，
        一半人都用尽就说明额度设置有问题。
        """
        if total == 0:
            return ReviewFinding(
                code=ReviewItemCode.TRIAL_QUOTA_EXHAUSTION,
                verdict=ReviewVerdict.WATCH,
                actual=None,
                criterion="耗尽人数占比不过高（系统性）",
                action="无研究员数据，复审推迟",
                evidence={"exhausted": exhausted, "total": total},
            )
        ratio = exhausted / total
        # 判据：超过 30% 的人用尽 → 认为是系统性问题
        threshold = 0.30
        if ratio > threshold:
            verdict = ReviewVerdict.ACTION_REQUIRED
            action = (
                f"{ratio:.0%} 的研究员额度被用尽（超过 {threshold:.0%}）—— "
                "属系统性问题：应提高默认额度或复核研究方式（是否存在无目的参数扫描）"
            )
        elif ratio > 0.0:
            verdict = ReviewVerdict.WATCH
            action = (
                f"{ratio:.0%} 的研究员额度用尽 —— 尚在正常范围，"
                "但需关注是否为个别参数扫描所致"
            )
        else:
            verdict = ReviewVerdict.OK
            action = "无研究员额度用尽，额度设置合理"
        return ReviewFinding(
            code=ReviewItemCode.TRIAL_QUOTA_EXHAUSTION,
            verdict=verdict,
            actual=ratio,
            criterion=f"耗尽人数占比 ≤ {threshold:.0%}",
            action=action,
            evidence={"exhausted": exhausted, "total": total},
        )

    def _review_gate_bypass(self, bypassed: int) -> ReviewFinding:
        """第 4 项：是否有策略绕过门禁上线。

        **这是五项里唯一的"事故级"项** —— 有就直接触发审计，不走调参流程。
        """
        if bypassed > 0:
            return ReviewFinding(
                code=ReviewItemCode.GATE_BYPASS,
                verdict=ReviewVerdict.IMMEDIATE_AUDIT,
                actual=float(bypassed),
                criterion="0 条绕审策略",
                action=(
                    f"发现 {bypassed} 条未经门禁上线的策略 —— "
                    "立即审计上线链路（是否有绕过 G5/G6 的旁路），并冻结相关策略"
                ),
                evidence={"bypassed": bypassed},
            )
        return ReviewFinding(
            code=ReviewItemCode.GATE_BYPASS,
            verdict=ReviewVerdict.OK,
            actual=0.0,
            criterion="0 条绕审策略",
            action="无绕审策略，上线链路完整",
            evidence={"bypassed": 0},
        )

    def _review_yield_trend(
        self, current: float | None, previous: float | None
    ) -> ReviewFinding:
        """第 5 项：有效因子产出率是否上升。

        **看趋势不看单点** —— 单期低不代表趋势下降。
        且必须与北极星判据（≥ 0.8）同时看：
        绝对值不达标与不上升，是两种不同的问题。
        """
        if current is None:
            return ReviewFinding(
                code=ReviewItemCode.FACTOR_YIELD_TREND,
                verdict=ReviewVerdict.WATCH,
                actual=None,
                criterion=f"上升，且绝对值 ≥ {NORTH_STAR.lower}",
                action="缺少本期产出率数据，无法判断趋势",
                evidence={"current": current, "previous": previous},
            )
        below_north_star = current < (NORTH_STAR.lower or 0.0)
        if previous is None:
            # 没有上期数据就**无法判断趋势** —— 无论本期绝对值多好看，
            # 结论都不应是 OK（"没上升"和"没法判断是否上升"是两回事）
            verdict = ReviewVerdict.WATCH
            action = "缺少上期产出率数据，无法判断趋势"
            if below_north_star:
                action += f"；且本期 {current:.2f} 低于北极星 {NORTH_STAR.lower}"
            actual = current
        else:
            delta = current - previous
            rising = delta > 0
            if not rising:
                verdict = ReviewVerdict.ACTION_REQUIRED
                action = (
                    f"产出率未上升（{previous:.2f} → {current:.2f}）—— "
                    "说明平台只提升了'产量'没提升'质量'："
                    "应复盘门禁是否在放行低质量因子，或检查试��登记分母是否失真"
                )
            else:
                verdict = ReviewVerdict.OK
                action = f"产出率上升（{previous:.2f} → {current:.2f}），质量在提升"
            actual = delta
        if below_north_star and verdict is not ReviewVerdict.IMMEDIATE_AUDIT:
            verdict = ReviewVerdict.ACTION_REQUIRED
            action += f"；但绝对值 {current:.2f} 仍低于北极星 {NORTH_STAR.lower}"
        return ReviewFinding(
            code=ReviewItemCode.FACTOR_YIELD_TREND,
            verdict=verdict,
            actual=actual,
            criterion=f"上升，且绝对值 ≥ {NORTH_STAR.lower}",
            action=action,
            evidence={"current": current, "previous": previous},
        )
