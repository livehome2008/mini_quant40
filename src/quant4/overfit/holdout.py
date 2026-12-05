"""Holdout 盲测区（PRD 8.6 / OP-3 / L2 策略级）。

对应 PRD：

| 机制 | 说明 |
|---|---|
| **盲测区** | Holdout 区（最近 18 个月）**研究员提交前不可见** |
| **开盒限额** | 每人每年最多开 3 次盲盒 —— 用完必须等滚动窗口 |
| **滚动窗口** | 最老的 1 年转为开发集，新的 1 年进盲测 |
| **兜底定位** | 即使 trial_registry 的分母失真（PRD 8.6），样本外盲测仍能拦住大部分过拟合 —— **这是最后一道防线** |
| **阈值** | OOS/IS 夏普 ≥ 0.5 |

为什么它不可省略：PRD 8.6 承认"平台外的试错无法计入 N"是**治理漏洞**，
缓解手段里唯一不依赖制度执行的是盲测 —— 因为**研究员看不到盲测集，
就无法针对它优化**。这条防线不需要组织配合，只需要物理隔离。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from ..common.hashing import new_id, stable_id, utc_now
from ..errors import ReasonCode, ValidationError

__all__ = [
    "HoldoutPeriod",
    "BlindBoxTicket",
    "HoldoutVerdict",
    "HoldoutRegistry",
    "OOS_IS_MIN",
    "ANNUAL_BLIND_BOX_LIMIT",
    "HOLDOUT_WINDOW_MONTHS",
]

#: OOS/IS 夏普下限（PRD 8.4 L2）
OOS_IS_MIN = 0.5

#: 每人每年开盒次数上限（PRD OP-3：3 次）
ANNUAL_BLIND_BOX_LIMIT = 3

#: 盲测区长度（月）—— PRD 8.4：最近 18 个月
HOLDOUT_WINDOW_MONTHS = 18


class HoldoutPeriod(str, Enum):
    """样本期类型。"""

    IN_SAMPLE = "is"           # 开发集
    OUT_OF_SAMPLE = "oos"      # 盲测区


@dataclass(frozen=True)
class BlindBoxTicket:
    """一张开盒票据。

    **票据是研究域与盲测区之间的唯一通道** —— 没有票据就看不到盲测数据。
    """

    ticket_id: str
    researcher: str
    hypothesis_id: str
    year: int
    issued_at: str = field(default_factory=lambda: utc_now().isoformat())
    consumed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "researcher": self.researcher,
            "hypothesis_id": self.hypothesis_id,
            "year": self.year,
            "issued_at": self.issued_at,
            "consumed": self.consumed,
        }


@dataclass(frozen=True)
class HoldoutVerdict:
    """盲测裁决。"""

    verdict_id: str
    ticket_id: str
    researcher: str
    hypothesis_id: str
    oos_sharpe: float
    is_sharpe: float
    passed: bool
    reason: str = ""

    @property
    def oos_is_ratio(self) -> float:
        if self.is_sharpe == 0:
            return 0.0
        return self.oos_sharpe / self.is_sharpe

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict_id": self.verdict_id,
            "ticket_id": self.ticket_id,
            "researcher": self.researcher,
            "hypothesis_id": self.hypothesis_id,
            "oos_sharpe": self.oos_sharpe,
            "is_sharpe": self.is_sharpe,
            "oos_is_ratio": self.oos_is_ratio,
            "passed": self.passed,
            "reason": self.reason,
        }


class HoldoutRegistry:
    """Holdout 盲测区登记表。

    三条硬约束：

    1. **开盒限额**：每人每年最多 3 次；
    2. **盲测数据不可见**：只有持票据的裁决调用能拿到盲测指标；
    3. **滚动窗口**：最老的 1 年转开发集，新的 1 年进盲测。
    """

    def __init__(
        self,
        *,
        annual_limit: int = ANNUAL_BLIND_BOX_LIMIT,
        window_months: int = HOLDOUT_WINDOW_MONTHS,
    ) -> None:
        self._annual_limit = annual_limit
        self._window_months = window_months
        self._tickets: dict[str, BlindBoxTicket] = {}
        self._verdicts: dict[str, HoldoutVerdict] = {}
        #: 盲测区的可见性标记 —— 只有这里登记的区间对外不可见
        self._hidden_periods: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 盲测区
    # ------------------------------------------------------------------
    def register_holdout_period(
        self, *, start: str, end: str, period_id: str = ""
    ) -> str:
        """登记一段盲测区（研究员提交前不可见）。"""
        pid = period_id or stable_id("ho", {"s": start, "e": end})
        self._hidden_periods.append({
            "period_id": pid,
            "start": start,
            "end": end,
        })
        return pid

    def visible_periods(self, *, researcher: str) -> list[dict[str, Any]]:
        """研究员可见的样本期 —— 盲测区**不在其中**。"""
        return [
            {"period_id": "dev", "period_type": HoldoutPeriod.IN_SAMPLE.value}
        ]

    def hidden_period_ids(self) -> tuple[str, ...]:
        return tuple(p["period_id"] for p in self._hidden_periods)

    # ------------------------------------------------------------------
    # 开盒
    # ------------------------------------------------------------------
    def used_boxes(self, researcher: str, year: int) -> int:
        """已**开盒**次数（不是领票次数）—— 领票不消耗额度。"""
        return sum(
            1 for t in self._tickets.values()
            if t.researcher == researcher and t.year == year and t.consumed
        )

    def remaining_boxes(self, researcher: str, year: int) -> int:
        return max(0, self._annual_limit - self.used_boxes(researcher, year))

    def issue_ticket(
        self, *, researcher: str, hypothesis_id: str, year: int
    ) -> BlindBoxTicket:
        """签发开盒票据 —— **领票不消耗额度**，额度在开盒时结算。"""
        ticket = BlindBoxTicket(
            ticket_id=new_id("bb"),
            researcher=researcher,
            hypothesis_id=hypothesis_id,
            year=year,
        )
        self._tickets[ticket.ticket_id] = ticket
        return ticket

    def get_ticket(self, ticket_id: str) -> BlindBoxTicket:
        ticket = self._tickets.get(ticket_id)
        if ticket is None:
            raise ValidationError(
                f"票据不存在: {ticket_id}", reason_code=ReasonCode.NOT_FOUND
            )
        return ticket

    # ------------------------------------------------------------------
    # 裁决
    # ------------------------------------------------------------------
    def open_box(
        self,
        *,
        ticket_id: str,
        oos_sharpe: float,
        is_sharpe: float,
    ) -> HoldoutVerdict:
        """开盒裁决 —— 消耗票据并判定 OOS/IS。

        **票据是一次性的**：开完即消耗，防止反复试探盲测集。
        """
        ticket = self.get_ticket(ticket_id)
        if ticket.consumed:
            raise ValidationError(
                "票据已被消费（盲测不可反复试探）",
                reason_code=ReasonCode.INVALID_ARGUMENT,
                ticket_id=ticket_id,
            )
        if self.remaining_boxes(ticket.researcher, ticket.year) <= 0:
            raise ValidationError(
                f"{ticket.researcher} 在 {ticket.year} 年的开盒次数已用尽"
                f"（上限 {self._annual_limit} 次）",
                reason_code=ReasonCode.BUDGET_EXCEEDED,
                researcher=ticket.researcher,
                year=ticket.year,
                limit=self._annual_limit,
            )
        ratio = oos_sharpe / is_sharpe if is_sharpe else 0.0
        passed = ratio >= OOS_IS_MIN
        verdict = HoldoutVerdict(
            verdict_id=new_id("hv"),
            ticket_id=ticket_id,
            researcher=ticket.researcher,
            hypothesis_id=ticket.hypothesis_id,
            oos_sharpe=oos_sharpe,
            is_sharpe=is_sharpe,
            passed=passed,
            reason=(
                f"OOS/IS {ratio:.2f} ≥ {OOS_IS_MIN}"
                if passed
                else f"OOS/IS {ratio:.2f} < {OOS_IS_MIN}（样本外衰减）"
            ),
        )
        self._verdicts[verdict.verdict_id] = verdict
        # 消费票据
        self._tickets[ticket_id] = BlindBoxTicket(
            ticket_id=ticket.ticket_id,
            researcher=ticket.researcher,
            hypothesis_id=ticket.hypothesis_id,
            year=ticket.year,
            issued_at=ticket.issued_at,
            consumed=True,
        )
        return verdict

    def verdict(self, verdict_id: str) -> HoldoutVerdict:
        v = self._verdicts.get(verdict_id)
        if v is None:
            raise ValidationError(
                f"裁决不存在: {verdict_id}", reason_code=ReasonCode.NOT_FOUND
            )
        return v

    @property
    def tickets(self) -> tuple[BlindBoxTicket, ...]:
        return tuple(self._tickets.values())

    @property
    def verdicts(self) -> tuple[HoldoutVerdict, ...]:
        return tuple(self._verdicts.values())

    # ------------------------------------------------------------------
    # 滚动窗口
    # ------------------------------------------------------------------
    def roll_window(
        self,
        *,
        year: int,
        retiring_periods: Sequence[str] = (),
        incoming_periods: Sequence[str] = (),
    ) -> dict[str, Any]:
        """滚动窗口（PRD OP-3）。

        **最老的 1 年转为开发集，新的 1 年进盲测** ——
        盲测区永远保持"最近 18 个月"，既防记忆化也不至于样本太旧。
        """
        retiring = list(retiring_periods)
        incoming = list(incoming_periods)
        self._hidden_periods = [
            p for p in self._hidden_periods if p["period_id"] not in retiring
        ]
        for pid in incoming:
            self._hidden_periods.append({
                "period_id": pid,
                "start": f"{year}-01-01",
                "end": f"{year}-12-31",
                "rolled_in": True,
            })
        return {
            "year": year,
            "retired_to_dev": retiring,
            "rolled_into_holdout": incoming,
            "holdout_period_ids": list(self.hidden_period_ids()),
        }
