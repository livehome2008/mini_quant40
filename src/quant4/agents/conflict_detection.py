"""A0 冲突裁决的**真实触发路径**（PRD 5.10）。

## 问题

`ConflictRegistry` / `ConflictAdjudication` / `suggest_outcome` 实现完整，
单测全绿 —— 但**运行时没有任何调用方**。

`Orchestrator.open_conflict()` 只在 `tests/test_phase23_conflict_resolution.py`
里被调用过。也就是说：

- A2 与 A4 结论矛盾时，**系统不会自动发现**；
- PRD 5.10 要求的"矛盾时必须显式记录双方证据"**没有被强制**；
- PRD 5.10 的验收指标"冲突裁决记录完整 100%"**无从谈起**。

这是本项目反复出现的第 4 次「契约实现了但运行时没执行」。

## 本模块的解法

不新增"检测器"这种孤岛，而是提供**从真实工件到冲突裁决**的通路：

    BacktestReport (A2/A3)  +  AttributionReport (A4)
                ↓
    detect_factor_contradiction()   ← 确定性检测矛盾
                ↓
    Orchestrator.detect_and_open_conflict()  ← 登记冲突（双方证据显式保留）
                ↓
    Orchestrator.suggest_conflict_resolution()  ← 建议（不是裁决）
                ↓
    Orchestrator.adjudicate_conflict()  ← 显式裁决 + 完整留痕

## 关键设计：矛盾必须**可判定**

"综合一下"是 PRD 明令禁止的。但只说"禁止综合"没用 ——
必须给出一条**确定性的判定规则**，否则要么漏判，要么靠 LLM 主观感受。

本模块用**归因残差**作为判定依据：

> A4 的归因显示**残差 > 5%**（大部分收益无法归因到任何因子），
> 而回测报告显示因子"看起来有效" ——
> 那么"因子有效"这个结论就**与归因证据矛盾**。

规则是：

    残差 > 5%  且  回测显示因子有效（夏普 > 0）  →  矛盾，登记冲突

5% 这个阈值来自 PRD 5.4 自身的硬约束
（`AttributionReport` 的残差 > 5% 必须标 `unexplained`），
所以判定规则和工件自身的校验**用同一个阈值**，不会出现两套口径。

### 一个容易踩的坑（本模块第一版就踩了）

初版规则写成"残差 > 5% **且未**标 `unexplained`"，
本意是"只有一方不知情才算矛盾"。

**但这条规则不可达** —— `AttributionReport` 的校验器明确规定：

    残差 > 5% 必须显式标记 UNEXPLAINED（不得平滑掉）

也就是说，`residual > 5% 且 unexplained == False` 这个状态
**根本构造不出来**。规则永远为假，检测器等于死代码。

而且从 PRD 5.4 的意图看，这个设计也是反的：
「残差必须显式披露（不允许平滑掉）」恰恰说明
**残差大的时候 A4 一定会标 `UNEXPLAINED`** ——
标记是**披露**的证据，不是"双方已达成共识、和稀泥了"的信号。

所以正确规则是：残差超标（且按规则必已标 `UNEXPLAINED`）**本身就是矛盾**，
"A4 知情"不构成免罪。矛盾的存在与是否被披露无关 ——
披露只决定**升级时证据有多硬**。

本模块对 `unexplained` 做**防御性断言**（fail-closed）：
若工件校验器将来放宽，本模块仍拒绝在"未披露"状态下静默放行。

## 双方证据从哪来

- **A2/A3 一方**：回测报告的 `run_id`（可反查）、绩效指标；
- **A4 一方**：归因报告的 `run_id`、残差、`unexplained` 标记。

每条证据都绑定 `artifact_id`，且 `artifact_id` 必须能在证据账本回查到 ——
这是"取证取代自证"在冲突场景的落地。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from ..errors import ReasonCode, ValidationError
from .artifacts import AttributionReport, BacktestReport
from .conflict_resolution import (
    ConflictEvidence,
    ConflictPosition,
    EvidenceType,
    ResolutionOutcome,
)

__all__ = [
    "RESIDUAL_CONTRADICTION_THRESHOLD",
    "ContradictionFinding",
    "detect_factor_contradiction",
    "build_contradiction_positions",
]


#: 归因残差超过此值即视为"收益无法归因"（PRD 5.4 硬约束）
#:
#: 与 :class:`~quant4.agents.artifacts.AttributionReport` 的校验器
#: **用同一个阈值** —— 不给两套口径留后门。
RESIDUAL_CONTRADICTION_THRESHOLD = 0.05


@dataclass(frozen=True)
class ContradictionFinding:
    """一次矛盾的判定结果。

    **刻意不含"怎么办"** —— 检测与裁决必须分开。
    检测只回答"有没有矛盾"，裁决是人的/流程的动作。
    """

    conflict_id: str
    tenant_id: str
    topic: str
    #: 矛盾双方的 Agent
    agent_a: str
    agent_b: str
    #: 一句话说明矛盾在哪
    summary: str
    #: 判定依据（供审计）
    basis: dict[str, Any] = field(default_factory=dict)
    #: 是否必须升级人工（合规类矛盾不能由 A0 自行裁决）
    requires_human: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "conflict_id": self.conflict_id,
            "tenant_id": self.tenant_id,
            "topic": self.topic,
            "agent_a": self.agent_a,
            "agent_b": self.agent_b,
            "summary": self.summary,
            "basis": dict(self.basis),
            "requires_human": self.requires_human,
        }


def detect_factor_contradiction(
    *,
    tenant_id: str,
    backtest: BacktestReport,
    attribution: AttributionReport,
    agent_backtest: str = "agent:A2",
    agent_attribution: str = "agent:A4",
    conflict_id: str | None = None,
    residual_threshold: float = RESIDUAL_CONTRADICTION_THRESHOLD,
) -> ContradictionFinding | None:
    """检测"因子是否真的有效"的矛盾。

    ## 判定规则（确定性，不依赖 LLM 主观）

    矛盾成立当且仅当**同时**满足：

    1. 回测看起来是好的（``sharpe > 0``）；
    2. 归因残差超过阈值（收益有相当比例**无法归因**到任何因子）。

    ## 关于 ``unexplained``（**第一版踩过的坑**）

    初版规则写成"残差超标 **且未**标 `unexplained`"，
    本意是"只有一方不知情才算矛盾"。

    **但那条规则不可达** —— :class:`AttributionReport` 的校验器规定：

        残差 > 5% 必须显式标记 UNEXPLAINED（不得平滑掉）

    也就是说 ``residual > 5% 且 unexplained == False`` 这个状态
    **根本构造不出来**，规则永远为假，检测器等于死代码。

    而且从 PRD 5.4 的意图看，那个设计是**反的**：
    「残差必须显式披露（不允许平滑掉）」恰恰说明
    **残差大的时候 A4 一定会标 `UNEXPLAINED`** ——
    标记是**披露**的证据，不是"双方已达成共识、和稀泥了"的信号。

    所以正确规则是：**残差超标本身就是矛盾**。
    ``unexplained`` 只决定**升级时的证据强度**，不决定"有没有矛盾"。

    对 ``unexplained`` 做**防御性断言**（fail-closed）：
    若工件校验器将来放宽，本模块仍拒绝在"未披露"状态下静默放行 ——
    因为那样就等于默许"隐去残差"（PRD 5.4 明令禁止）。

    ## 返回

    有矛盾 → :class:`ContradictionFinding`；
    无矛盾 → ``None``。
    """
    if backtest.tenant_id != tenant_id:
        raise ValidationError(
            f"回测报告租户 {backtest.tenant_id} 与请求租户 {tenant_id} 不一致",
            reason_code=ReasonCode.CROSS_TENANT_ACCESS,
        )
    if attribution.tenant_id != tenant_id:
        raise ValidationError(
            f"归因报告租户 {attribution.tenant_id} 与请求租户 {tenant_id} 不一致",
            reason_code=ReasonCode.INVALID_ARGUMENT,
        )

    # 前提 1：回测"看起来是好的" —— 否则没人主张"因子有效"
    if backtest.sharpe <= 0:
        return None
    # 前提 2：残差够大
    if attribution.residual <= residual_threshold:
        return None
    # 防御性断言（fail-closed）：残差超标却未披露 = 有人想平滑掉残差
    # （PRD 5.4：「隐去残差」是明令禁止项）。当前工件校验器已挡住，
    # 这里是为了将来校验器放宽时不留后门。
    if not attribution.unexplained:
        raise ValidationError(
            f"归因残差 {attribution.residual:.1%} 超过 "
            f"{residual_threshold:.0%} 却未标记 UNEXPLAINED —— "
            "隐去残差是 PRD 5.4 明令禁止项，拒绝静默放行",
            reason_code=ReasonCode.SCHEMA_INVALID,
        )

    cid = conflict_id or f"cf-{backtest.run_id}"
    basis = {
        "run_id": backtest.run_id,
        "backtest_sharpe": backtest.sharpe,
        "backtest_max_drawdown": backtest.max_drawdown,
        "attribution_residual": attribution.residual,
        "residual_threshold": residual_threshold,
        "attribution_unexplained": attribution.unexplained,
        "attribution_agent": agent_attribution,
        "backtest_agent": agent_backtest,
    }
    return ContradictionFinding(
        conflict_id=cid,
        tenant_id=tenant_id,
        topic=f"因子有效性争议：{backtest.factor_id}",
        agent_a=agent_backtest,
        agent_b=agent_attribution,
        summary=(
            f"回测显示 {backtest.factor_id} 夏普 {backtest.sharpe:.2f}，"
            f"但归因残差 {attribution.residual:.1%} > {residual_threshold:.0%}"
            f"（收益无法归因到任何因子）—— "
            f"『因子有效』的结论与归因证据矛盾"
        ),
        basis=basis,
        requires_human=True,
    )


def build_contradiction_positions(
    finding: ContradictionFinding,
    *,
    backtest: BacktestReport,
    attribution: AttributionReport,
) -> tuple[ConflictPosition, ConflictPosition]:
    """把矛盾检测结果转成双方的**立场 + 证据**。

    PRD 5.10：「矛盾时必须显式记录双方证据，不允许"综合一下"」。

    所以每一方都必须带上**可回查的工件 ID** 与**明确主张** ——
    只有工件 ID 没有主张不算证据
    （见 :class:`~quant4.agents.conflict_resolution.ConflictEvidence`）。
    """
    position_a = ConflictPosition(
        agent_id=finding.agent_a,
        position=(
            f"因子 {backtest.factor_id} 有效："
            f"夏普 {backtest.sharpe:.2f}，年化 {backtest.annual_return:.1%}，"
            f"最大回撤 {backtest.max_drawdown:.1%}"
        ),
        evidence=(
            ConflictEvidence(
                artifact_id=backtest.run_id,
                evidence_type=EvidenceType.BACKTEST,
                claim=(
                    f"回测 {backtest.run_id} 显示因子有效"
                    f"（夏普 {backtest.sharpe:.2f}）"
                ),
                metrics={
                    "sharpe": backtest.sharpe,
                    "annual_return": backtest.annual_return,
                    "max_drawdown": backtest.max_drawdown,
                    "turnover": backtest.turnover,
                },
            ),
        ),
    )
    position_b = ConflictPosition(
        agent_id=finding.agent_b,
        position=(
            f"因子 {backtest.factor_id} 的收益无法归因："
            f"残差 {attribution.residual:.1%}，"
            f"超出可接受上限 {finding.basis.get('residual_threshold', 0.05):.0%}"
        ),
        evidence=(
            ConflictEvidence(
                artifact_id=attribution.run_id,
                evidence_type=EvidenceType.RISK_ATTRIBUTION,
                claim=(
                    f"归因 {attribution.run_id} 显示残差 {attribution.residual:.1%}，"
                    f"收益无法归因到具体因子"
                ),
                metrics={
                    "residual": attribution.residual,
                    "unexplained": attribution.unexplained,
                    "confidence": attribution.confidence,
                    "return_decomposition": dict(attribution.return_decomposition),
                },
            ),
        ),
    )
    return position_a, position_b
