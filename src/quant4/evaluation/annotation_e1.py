"""E1 主金标集的标注基础设施（PRD 15.1 · 120 条 · 一致率 ≥ 95%）。

PRD 15.1：

    | **E1** | 主金标集 | 120 条（因子/策略结论，**人工标注**"应通过/应驳回"）
      | 门禁判定一致率 ≥ 95% | 覆盖 9 个 Agent 的典型产出 |

## 为什么这个模块不生成标注

E1 是 PRD 15.1 里**唯一**一套标注真值必须来自人的评测集。

其余六套（E2 复现 / E3 过拟合 / E4 权限 / E5 幻觉 / E6 合规 / E7 归因）
的"正确答案"都可以由**构造方式**决定：
往流程里注入一个已知缺陷，结果必然是这样。

E1 测的是"门禁对**研究结论**的判断对不对" ——
"这个因子该不该通过"本质上是**研究判断**，
标注真值只能来自**懂这个领域的人的判断**。

如果从系统输出反推标注，那就变成了
"测系统和自己一致"—— **自证**。

所以本模块**不生成标注**，它提供的是让标注**可执行、可校验**的基础设施：

1. :class:`AnnotationTemplate` —— 标注模板（样本骨架 + 待填标注）
2. :class:`Annotation` —— 标注记录（含标注人、理由）
3. :class:`AnnotationLedger` —— 标注台账（双标、分歧仲裁、一致性检验）
4. :func:`build_e1_templates` —— 生成 120 条**待标注**模板

标注留空，`expected` 为 ``None`` —— 这与"猜一个标注"有本质区别。

## 一致性检验：双标 + 分歧仲裁

PRD 15.1 说 E1 测的是"门禁判定**一致率**"，
但没说标注本身怎么保证可靠。

本模块采用**双标（double annotation）**：

- 每条样本由两名标注人独立标注；
- 两人一致 → 直接采信；
- 两人不一致 → 进入**仲裁队列**（需第三人裁定）。

金标集只统计**已仲裁**的样本。

这直接对应 PRD 8.5 的灰区误杀控制思路 ——
"分歧本身就是信息"，不该被悄悄丢掉。

## 一致率怎么算

PRD 的口径是"门禁判定一致率 ≥ 95%"：
即**门禁的判断**与**金标的标注**一致的比例。

注意这里的方向：**金标是基准，门禁是被测对象**。
所以 ``actual`` 必须来自门禁实际运行结果，
``expected`` 必须来自人工标注 —— 两者不可互换。

本模块的 :meth:`AnnotationLedger.score` 就是干这个的。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

__all__ = [
    "AnnotationTemplate",
    "Annotation",
    "AnnotationLedger",
    "build_e1_templates",
    "E1_COVERAGE",
]

#: PRD 5.1–5.10 的 9 个 Agent + A0 编排
E1_COVERAGE: tuple[str, ...] = (
    "A1",   # 数据获取
    "A2",   # 因子挖掘
    "A3",   # 回测
    "A4",   # 风险归因
    "A5",   # 策略监控
    "A6",   # 合规复核
    "A7",   # 组合优化
    "A8",   # 交易执行
    "A9",   # 知识检索
    "A0",   # 编排
)

#: 标注分类（"应通过/应驳回"的具体原因）
ANNOTATION_CATEGORIES: tuple[str, ...] = (
    "should_pass",        # 应通过
    "should_reject",      # 应驳回
    "should_reject_grey", # 灰区（PRD 8.5：DSR 0.90–0.95 / PBO 0.20–0.30）
)


@dataclass(frozen=True)
class AnnotationTemplate:
    """一条**待标注**模板。

    ``expected`` 是 ``None`` —— **标注留空，等人来填**。

    这与"猜一个标注"有本质区别：
    `None` 明确表示"还没有人判断过"，
    验收器不会把它当成真值。
    """

    case_id: str
    #: 覆盖的 Agent
    agent_id: str
    #: 该 Agent 的典型产出摘要（供标注人判断）
    artifact_summary: str
    #: 涉及的判定门（G0–G8）
    gate: str = ""
    #: 待填的标注结果（None = 未标注）
    expected: bool | None = None
    #: 待填的标注分类
    category: str = ""
    #: 待填的标注理由
    rationale: str = ""
    #: 标注人（待填）
    annotator: str = ""
    prd_ref: str = "PRD 15.1 E1"

    @property
    def annotated(self) -> bool:
        return self.expected is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "agent_id": self.agent_id,
            "artifact_summary": self.artifact_summary,
            "gate": self.gate,
            "expected": self.expected,
            "category": self.category,
            "rationale": self.rationale,
            "annotator": self.annotator,
            "annotated": self.annotated,
            "prd_ref": self.prd_ref,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


@dataclass(frozen=True)
class Annotation:
    """一条人工标注记录。"""

    case_id: str
    #: 标注人
    annotator: str
    #: "应通过" = True，"应驳回" = False
    expected: bool
    #: 标注分类
    category: str = ""
    #: 标注理由（**必填** —— 没理由的标注不可复核）
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "annotator": self.annotator,
            "expected": self.expected,
            "category": self.category,
            "rationale": self.rationale,
        }


class AnnotationLedger:
    """标注台账：双标、分歧仲裁、一致性检验。

    ## 为什么是双标

    单人标注的金标集，它的"金"只代表**一个人的判断**。
    PRD 15.1 的 E1 测的是门禁与人的判断是否一致 ——
    如果人的判断本身不稳，这个基准就不可信。

    双标 + 仲裁的流程：

    1. 两名标注人**独立**标注同一条样本；
    2. 一致 → 采信；
    3. 不一致 → 进仲裁队列，由第三人裁定；
    4. 只有**已定论**的样本才能计入一致率。

    ## 分歧不是噪音

    分歧率本身是个指标 —— 它高说明**标注规范不清**，
    需要回去改规范，而不是硬凑一个"金标"。
    """

    def __init__(self) -> None:
        self._annotations: list[Annotation] = []
        self._arbitrations: dict[str, Annotation] = {}
        self._templates: dict[str, AnnotationTemplate] = {}

    # ------------------------------------------------------------------
    def register_template(self, template: AnnotationTemplate) -> None:
        self._templates[template.case_id] = template

    def register_templates(self, templates: Iterable[AnnotationTemplate]) -> None:
        for t in templates:
            self.register_template(t)

    def add_annotation(self, annotation: Annotation) -> None:
        if not annotation.rationale:
            raise ValueError(
                f"标注 {annotation.case_id} 缺少理由 —— "
                "没理由的标注不可复核"
            )
        self._annotations.append(annotation)

    def arbitrate(self, annotation: Annotation) -> None:
        """记录一条仲裁裁定（第三人的最终判断）。"""
        if not annotation.rationale:
            raise ValueError(
                f"仲裁 {annotation.case_id} 缺少理由 —— "
                "没理由的裁定不可复核"
            )
        self._arbitrations[annotation.case_id] = annotation

    # ------------------------------------------------------------------
    @property
    def templates(self) -> tuple[AnnotationTemplate, ...]:
        return tuple(self._templates.values())

    @property
    def annotations(self) -> tuple[Annotation, ...]:
        return tuple(self._annotations)

    @property
    def arbitrations(self) -> dict[str, Annotation]:
        return dict(self._arbitrations)

    # ------------------------------------------------------------------
    def annotations_by_case(self) -> dict[str, list[Annotation]]:
        grouped: dict[str, list[Annotation]] = {}
        for a in self._annotations:
            grouped.setdefault(a.case_id, []).append(a)
        return grouped

    def disagreement_cases(self) -> list[str]:
        """**分歧案例** —— 需要仲裁的样本。

        只有一条标注的样本不算分歧（还没被第二个人看过）。
        """
        return [
            case_id
            for case_id, group in self.annotations_by_case().items()
            if len(group) >= 2
            and len({a.expected for a in group}) > 1
        ]

    def unresolved_cases(self) -> list[str]:
        """**未定论**的样本 —— 分歧且没仲裁。

        这些不能计入一致率（否则等于让仲裁人"改答案"来凑指标）。
        """
        return [
            case_id
            for case_id in self.disagreement_cases()
            if case_id not in self._arbitrations
        ]

    def agreed_cases(self) -> list[str]:
        """已定论（一致或已仲裁）的样本。"""
        grouped = self.annotations_by_case()
        result: list[str] = []
        for case_id, group in grouped.items():
            if len({a.expected for a in group}) == 1:
                result.append(case_id)
            elif case_id in self._arbitrations:
                result.append(case_id)
        return result

    def ground_truth(self) -> dict[str, bool]:
        """金标真值 —— **只含已定论的样本**。

        未标注的、没仲裁的，都不在里面。
        """
        grouped = self.annotations_by_case()
        truth: dict[str, bool] = {}
        for case_id, group in grouped.items():
            if len({a.expected for a in group}) == 1:
                truth[case_id] = group[0].expected
            elif case_id in self._arbitrations:
                truth[case_id] = self._arbitrations[case_id].expected
        return truth

    def disagreement_rate(self) -> float:
        """分歧率 —— 标注规范是否够清晰的体检指标。"""
        grouped = self.annotations_by_case()
        double = [g for g in grouped.values() if len(g) >= 2]
        if not double:
            return 0.0
        disagreeing = sum(
            1 for g in double if len({a.expected for a in g}) > 1
        )
        return disagreeing / len(double)

    # ------------------------------------------------------------------
    def score(self, gate_decisions: dict[str, bool]) -> dict[str, Any]:
        """计算门禁判定与金标的一致率。

        PRD 15.1：门禁判定一致率 ≥ 95%。

        Args:
            gate_decisions: 门禁的实际判定（``case_id`` → "应通过"？）

        Returns:
            含 ``agreement_rate`` / ``matched`` / ``disagreements`` 的统计
        """
        truth = self.ground_truth()
        matched = 0
        disagreements: list[dict[str, Any]] = []
        for case_id, expected in truth.items():
            if case_id not in gate_decisions:
                disagreements.append({
                    "case_id": case_id,
                    "expected": expected,
                    "actual": None,
                    "reason": "门禁未给出该样本的判定",
                })
                continue
            actual = gate_decisions[case_id]
            if actual == expected:
                matched += 1
            else:
                disagreements.append({
                    "case_id": case_id,
                    "expected": expected,
                    "actual": actual,
                    "reason": "门禁判定与金标不一致",
                })
        total = len(truth)
        rate = matched / total if total else 0.0
        return {
            "total": total,
            "matched": matched,
            "agreement_rate": rate,
            "meets_threshold": rate >= 0.95,
            "disagreements": disagreements,
            "n_disagreement_rate": self.disagreement_rate(),
            "n_unresolved": len(self.unresolved_cases()),
            "n_templates": len(self._templates),
            "n_annotated": len({a.case_id for a in self._annotations}),
            "coverage": (
                len(self._templates) and len(truth) / len(self._templates)
            ) if self._templates else 0.0,
        }


# ======================================================================
# 模板生成
# ======================================================================
#: 每个 Agent 的门禁与产出摘要模板
_AGENT_PROFILES: dict[str, tuple[str, str]] = {
    "A1": ("G0", "数据抽取：字段命中字典、PIT 三时间戳齐备、快照内容校验和"),
    "A2": ("G2", "因子挖掘：辩论≥3轮、可证伪预测、与已有因子相关性<0.7"),
    "A3": ("G3", "回测：成本/容量建模、分年度输出、持有期敏感性曲线"),
    "A4": ("G4", "风险归因：收益分解残差≤5%、Agent 级归因置信度与证据"),
    "A5": ("G5", "策略监控：偏离/衰减/执行/异常四类指标、分级告警"),
    "A6": ("G6", "合规复核：证据包完整、规则版本锚定、无签字权"),
    "A7": ("G6", "组合优化：约束满足、风险预算未击穿、单一暴露未超限"),
    "A8": ("G6", "交易执行：TWAP/VWAP/POV 切片、额度未超限、一单一令"),
    "A9": ("G1", "知识检索：引用可达、doc_id+chunk_id+offset 齐全、空检索拒答"),
    "A0": ("G1", "编排：任务图无环、预算分配合理、冲突裁决记录完整"),
}


def build_e1_templates() -> list[AnnotationTemplate]:
    """生成 120 条**待标注**模板（标注留空）。

    覆盖 10 个 Agent（A1–A9 + A0），每个 12 条。

    **这些模板不含任何标注** —— 它们是给人填的表。
    """
    templates: list[AnnotationTemplate] = []
    idx = 0
    for agent_id in E1_COVERAGE:
        gate, summary = _AGENT_PROFILES[agent_id]
        for variant in range(12):
            idx += 1
            templates.append(AnnotationTemplate(
                case_id=f"E1-{idx:03d}",
                agent_id=agent_id,
                artifact_summary=f"{summary}（变体 {variant + 1}）",
                gate=gate,
                expected=None,      # **留空，等人标注**
                category="",
                rationale="",
                annotator="",
            ))
    return templates
