"""前视偏差扫描器（Q-6 / PRD 8.2 L1）。

对应 PRD 4.2 失效模式与 8.2：

- **字段级前视**：特征使用的 ``publish_time`` > 决策时点 → 违规；
- **逻辑级前视**：全样本标准化/中性化/选股域、用当期成分股回溯历史、
  用最新财报回填 —— 字段级查不出，必须单独检测。

**前视偏差漏检是 S1 级失效**：回测虚高、实盘归零。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

__all__ = [
    "LookaheadViolation",
    "FieldLevelFinding",
    "LogicLevelFinding",
    "LookaheadScanner",
]


@dataclass(frozen=True)
class LookaheadViolation:
    """一处前视违规。"""

    kind: str            # field_level / logic_level
    rule: str
    detail: str
    symbol: str | None = None
    field: str | None = None
    ts: str | None = None

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "rule": self.rule,
            "detail": self.detail,
            "symbol": self.symbol,
            "field": self.field,
            "ts": self.ts,
        }


@dataclass(frozen=True)
class FieldLevelFinding:
    rule: str
    detail: str
    symbol: str | None = None
    field: str | None = None
    ts: str | None = None

    def to_dict(self) -> dict:
        return {
            "rule": self.rule,
            "detail": self.detail,
            "symbol": self.symbol,
            "field": self.field,
            "ts": self.ts,
        }


@dataclass
class LookaheadReport:
    field_level: list[FieldLevelFinding] = field(default_factory=list)
    logic_level: list[FieldLevelFinding] = field(default_factory=list)

    @property
    def field_level_count(self) -> int:
        return len(self.field_level)

    @property
    def logic_level_count(self) -> int:
        return len(self.logic_level)

    @property
    def total(self) -> int:
        return self.field_level_count + self.logic_level_count

    @property
    def clean(self) -> bool:
        return self.total == 0

    def to_dict(self) -> dict:
        return {
            "field_level": [f.to_dict() for f in self.field_level],
            "logic_level": [f.to_dict() for f in self.logic_level],
            "total": self.total,
        }


class LookaheadScanner:
    """前视扫描器（双重：字段级 + 逻辑级）。

    用法：
    - :meth:`scan_field_level` —— 传入每行的 ``(event_time, publish_time, decision_time)``；
    - :meth:`scan_logic_level` —— 传入策略配置，检测隐蔽的全样本操作。
    """

    #: 逻辑级禁用操作清单
    LOGIC_RULES = {
        "full_sample_standardization": "全样本标准化（中性化/去极值）——用了未来样本的分布",
        "full_sample_neutralization": "全样本风险中性化",
        "full_sample_selection_universe": "用全样本确定选股域",
        "backfill_latest_financials": "用最新财报回填历史（违反 Q-6）",
        "current_constituent_backfill": "用当期成分股回溯历史",
        "lookahead_fill": "前视填充（用后值填前值）",
    }

    # ------------------------------------------------------------------
    def scan_field_level(
        self,
        rows: Sequence[dict[str, str]],
        *,
        symbol: str | None = None,
        max_findings: int = 100,
    ) -> list[FieldLevelFinding]:
        """字段级扫描：``publish_time > decision_time`` 即违规。

        每行需包含 ``publish_time`` 与 ``decision_time``（ISO 字符串，可比较）。
        """
        findings: list[FieldLevelFinding] = []
        for row in rows:
            publish = row.get("publish_time")
            decision = row.get("decision_time")
            if publish is None or decision is None:
                continue
            if publish > decision:
                findings.append(
                    FieldLevelFinding(
                        rule="publish_time_after_decision_time",
                        detail=(
                            f"publish_time={publish} 晚于 decision_time={decision}，"
                            "使用了当时不可得的信息"
                        ),
                        symbol=row.get("symbol", symbol),
                        field=row.get("field"),
                        ts=decision,
                    )
                )
                if len(findings) >= max_findings:
                    break
        return findings

    # ------------------------------------------------------------------
    def scan_logic_level(
        self,
        config: dict[str, object],
        *,
        max_findings: int = 100,
    ) -> list[FieldLevelFinding]:
        """逻辑级扫描：检测隐蔽的全样本操作。"""
        findings: list[FieldLevelFinding] = []
        for rule, detail in self.LOGIC_RULES.items():
            if config.get(rule):
                findings.append(
                    FieldLevelFinding(rule=rule, detail=f"检测到禁用操作：{detail}")
                )
                if len(findings) >= max_findings:
                    break
        return findings

    # ------------------------------------------------------------------
    def scan(
        self,
        rows: Sequence[dict[str, str]] | None = None,
        config: dict[str, object] | None = None,
    ) -> LookaheadReport:
        """一次性完成双重扫描。"""
        report = LookaheadReport()
        if rows is not None:
            report.field_level = self.scan_field_level(rows)
        if config is not None:
            report.logic_level = self.scan_logic_level(config)
        return report
