"""A6 合规违规模式库（PRD 5.6 审什么 ① · 15.1 E6 合规集）。

PRD 5.6 要求 A6 审六类交易行为：

    ① 自成交 ② 对倒 ③ 拉抬打压 ④ 频繁撤单 ⑤ 尾盘异动 ⑥ 关联账户

以及验收指标：

    | 合规模式召回 **100%**（宁可误报，合规场景召回优先） |

**"召回 100%" 是一条极高标准的指标** —— 它意味着
**任何一条真实违规样本进来都必须被标记**。

## 为什么这个库不能用"参数查表"的方式做

参数查表（现有 ``check_parameters``）能查的是
"换手率是不是超过 15"、"单票权重是不是超过 10%"这类**静态配置**。
但六类违规模式里有五类是**行为模式** —— 它们只能从**订单序列**里看出来：

| 模式 | 需要什么数据 | 参数查表能查吗 |
|---|---|---|
| 自成交 | 同一账户的买卖在时间上交叠 | ❌ |
| 对倒 | 关联账户之间反向成交 | ❌ |
| 拉抬打压 | 价格被持续推向不利方向 + 成交量放大 | ❌ |
| 频繁撤单 | 撤单/报单比 | ❌ |
| 尾盘异动 | 收盘前 N 分钟的成交集中度 | ❌ |
| 关联账户 | 账户间的共同控制关系 | ❌ |

所以本模块是**行为检测器**，不是**参数检查器**。

## 三条设计取舍

### 1. 宁可误报，不可漏报

PRD 5.6 明确写了对比：

    > 合规召回 100% 与监控误报 ≤15% 的口径差异是刻意的：
    > 监控是"打扰人"，误报多了会疲劳；合规是"漏了要担责"，
    > 宁可让人多看几条。

所以本模块**默认阈值偏松**（宁可多标），并且每个命中都标
``severity`` 而不是直接下结论 —— **AI 不签字**（Q-7）。

### 2. 判定必须可复核

每个命中都要带 ``evidence_refs``（指向具体订单/时间点），
不能只给一个 ``True``。理由很实际：
合规官要在证据包上签字，他需要能**逐条回到原始数据**。
一个"模型说它违规了"的命中没有法律效力。

### 3. 规则版本化 + 条文锚点

PRD 5.6 明令禁止"引用条文序号硬编码" ——
所以每个模式都挂 ``clause_anchor``，由 ``ClauseAnchorTable`` 维护现行有效版本。

**为什么这条这么重要**：监管规则会变。
硬编码条文序号意味着规则一变，整个合规检测就静默地错了 ——
而且是**朝着"漏报"的方向错**，因为旧条文可能已经放宽了。

## 数据契约

本模块消费的是**订单事件流**，不是完整订单簿：

.. code-block:: python

    {
        "order_id": "ord-1",
        "account_id": "acct-1",
        "symbol": "600000",
        "side": "buy",           # buy / sell
        "qty": 10000,
        "price": 10.5,
        "timestamp": "2024-03-15T14:59:30",   # ISO
        "action": "new",         # new / cancel / trade
        "related_accounts": ["acct-2"],       # 关联账户（如已识别）
    }

字段刻意保持最小 —— 因为 A6 的输入是**流式**的，
不能要求上游准备好所有东西。

## 关于"关联账户"

关联关系 (``RelatedAccountMap``) 是**外部输入** ——
它来自合规部门的客户关系系统（CRM），不是本平台能推断出来的。

本模块的做法是：**接受外部注入的关联关系，但要求它有来源标注**。
因为如果没有来源标注，那么"关联账户"这个判定就不可复核 ——
合规官无法回答"你凭什么说这两个账户关联"。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Sequence

from ..common.hashing import stable_id
from ..errors import ReasonCode, ValidationError

__all__ = [
    "ViolationPattern",
    "PatternDetector",
    "OrderEvent",
    "RelatedAccountMap",
    "DetectionHit",
    "PatternThresholds",
    "DEFAULT_THRESHOLDS",
]


class ViolationPattern(str, Enum):
    """六类违规模式（PRD 5.6 审什么 ①）。"""

    SELF_TRADE = "self_trade"           # 自成交
    WASH_TRADE = "wash_trade"           # 对倒
    SPOOFING = "spoofing"               # 拉抬打压
    EXCESSIVE_CANCELLATION = "excessive_cancellation"  # 频繁撤单
    LATE_SESSION_SPIKE = "late_session_spike"          # 尾盘异动
    RELATED_ACCOUNT = "related_account"                # 关联账户


class Severity(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass(frozen=True)
class PatternThresholds:
    """检测阈值 —— **显式常量，可审计、可测试、可版本化**。

    默认值偏松（宁可误报），理由见模块 docstring。
    """

    #: 自成交：同一账户买卖方向重叠的最大时间窗（秒）
    self_trade_window_seconds: float = 60.0
    #: 对倒：关联账户成交的最小金额
    wash_trade_min_amount: float = 100_000.0
    #: 拉抬打压：不利方向价格冲击阈值（相对比例）
    spoofing_price_impact: float = 0.01
    #: 拉抬打压：成交量放大倍数
    spoofing_volume_ratio: float = 2.0
    #: 频繁撤单：撤单率上限（撤单数 / 报单数）
    cancellation_rate_limit: float = 0.30
    #: 频繁撤单：最小样本量（样本太小不判）
    cancellation_min_samples: int = 20
    #: 尾盘异动：尾盘窗口起点（距收盘分钟数）
    late_session_minutes: float = 30.0
    #: 尾盘异动：尾盘成交占比上限
    late_session_volume_share: float = 0.40

    def to_dict(self) -> dict[str, Any]:
        return {
            "self_trade_window_seconds": self.self_trade_window_seconds,
            "wash_trade_min_amount": self.wash_trade_min_amount,
            "spoofing_price_impact": self.spoofing_price_impact,
            "spoofing_volume_ratio": self.spoofing_volume_ratio,
            "cancellation_rate_limit": self.cancellation_rate_limit,
            "cancellation_min_samples": self.cancellation_min_samples,
            "late_session_minutes": self.late_session_minutes,
            "late_session_volume_share": self.late_session_volume_share,
        }


#: 默认阈值
DEFAULT_THRESHOLDS = PatternThresholds()


def _median_size(events: Sequence["OrderEvent"]) -> float:
    """成交规模的中位数 —— 比均值抗异常值。

    用中位数而不是均值，是因为一笔异常大单会把均值拉高，
    导致"放量"判定失真 —— 而这正是我们要检测的行为本身。
    """
    sizes = sorted(e.qty for e in events)
    if not sizes:
        return 0.0
    mid = len(sizes) // 2
    if len(sizes) % 2:
        return float(sizes[mid])
    return (sizes[mid - 1] + sizes[mid]) / 2.0


def _directional_runs(
    events: Sequence["OrderEvent"],
) -> list[list["OrderEvent"]]:
    """切出**连续同向**的成交段。

    操纵是**一段**行为，不是一瞬间。用相邻两笔比对会把每一笔
    正常的分笔交易都算成操纵，误报率会高到没人看。
    """
    runs: list[list[OrderEvent]] = []
    current: list[OrderEvent] = []
    for e in events:
        if current and current[-1].side != e.side:
            runs.append(current)
            current = []
        current.append(e)
    if current:
        runs.append(current)
    return runs


@dataclass(frozen=True)
class OrderEvent:
    """一个订单事件（流式输入的最小单元）。"""

    order_id: str
    account_id: str
    symbol: str
    side: str                 # buy / sell
    qty: int
    price: float
    timestamp: str            # ISO 格式
    action: str = "trade"     # new / cancel / trade
    related_accounts: tuple[str, ...] = ()
    strategy_id: str = ""

    @property
    def amount(self) -> float:
        """成交金额。"""
        return abs(self.qty) * self.price

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "account_id": self.account_id,
            "symbol": self.symbol,
            "side": self.side,
            "qty": self.qty,
            "price": self.price,
            "timestamp": self.timestamp,
            "action": self.action,
            "related_accounts": list(self.related_accounts),
            "strategy_id": self.strategy_id,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "OrderEvent":
        return cls(
            order_id=str(payload.get("order_id", "")),
            account_id=str(payload.get("account_id", "")),
            symbol=str(payload.get("symbol", "")),
            side=str(payload.get("side", "buy")),
            qty=int(payload.get("qty", 0)),
            price=float(payload.get("price", 0.0)),
            timestamp=str(payload.get("timestamp", "")),
            action=str(payload.get("action", "trade")),
            related_accounts=tuple(payload.get("related_accounts", ()) or ()),
            strategy_id=str(payload.get("strategy_id", "")),
        )


@dataclass(frozen=True)
class RelatedAccountMap:
    """关联账户映射（**外部注入，来源必须标注**）。

    关联关系来自合规部门的客户关系系统，不是本平台能推断的。
    ``source`` 是**必填**的 —— 没有来源标注的关联关系不可复核，
    合规官无法回答"你凭什么说这两个账户关联"。
    """

    #: 账户 → 其关联账户集合
    groups: dict[str, frozenset[str]] = field(default_factory=dict)
    #: 数据来源（如 "crm:2024-03-15"）
    source: str = ""

    def __post_init__(self) -> None:
        if not self.source:
            raise ValidationError(
                "关联账户映射必须标注来源 —— "
                "没有来源的关联关系不可复核",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )

    def related_to(self, account_id: str) -> frozenset[str]:
        """某账户的关联账户（不含自身）。"""
        out: set[str] = set()
        for member, peers in self.groups.items():
            if member == account_id:
                out |= set(peers)
            if account_id in peers:
                out.add(member)
        return frozenset(out - {account_id})

    def to_dict(self) -> dict[str, Any]:
        return {
            "groups": {k: sorted(v) for k, v in self.groups.items()},
            "source": self.source,
        }


@dataclass(frozen=True)
class DetectionHit:
    """一次模式命中。

    **必须带 evidence_refs** —— 合规官签字时要能逐条回到原始数据。
    """

    pattern: ViolationPattern
    severity: Severity
    account_id: str
    symbol: str
    #: 指向具体订单 / 时间点的证据引用
    evidence_refs: tuple[str, ...]
    #: 人类可读的说明
    detail: str
    #: 量化依据（差多少）
    observed: float = 0.0
    threshold: float = 0.0
    #: 关联条款锚点
    clause_anchor: str = ""
    hit_id: str = ""

    def __post_init__(self) -> None:
        if not self.evidence_refs:
            raise ValidationError(
                "模式命中必须带证据引用 —— "
                "合规官签字时要能逐条回到原始数据",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        if not self.hit_id:
            object.__setattr__(self, "hit_id", stable_id("hit", {
                "pattern": self.pattern.value,
                "account_id": self.account_id,
                "symbol": self.symbol,
                "evidence_refs": list(self.evidence_refs),
            }))

    @property
    def quantified(self) -> bool:
        """是否给出了量化依据 —— "差多少"。"""
        return self.threshold != 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "hit_id": self.hit_id,
            "pattern": self.pattern.value,
            "severity": self.severity.value,
            "account_id": self.account_id,
            "symbol": self.symbol,
            "evidence_refs": list(self.evidence_refs),
            "detail": self.detail,
            "observed": self.observed,
            "threshold": self.threshold,
            "clause_anchor": self.clause_anchor,
        }


class PatternDetector:
    """六类违规模式检测器（PRD 5.6 / 15.1 E6）。

    **检测器只标记，不下结论** —— AI 不签字（Q-7）。
    每个命中都带证据与量化依据，交给合规官判断。
    """

    def __init__(
        self,
        *,
        thresholds: PatternThresholds | None = None,
        related_accounts: RelatedAccountMap | None = None,
        clause_anchors: dict[str, str] | None = None,
    ) -> None:
        self.thresholds = thresholds or DEFAULT_THRESHOLDS
        self.related_accounts = related_accounts
        #: 模式 → 条文锚点（由合规岗维护，PRD 5.6 禁止硬编码条文序号）
        self.clause_anchors = dict(clause_anchors or {})

    # ------------------------------------------------------------------
    def anchor_for(self, pattern: ViolationPattern) -> str:
        return self.clause_anchors.get(pattern.value, "")

    # ------------------------------------------------------------------
    def detect(
        self,
        events: Sequence[OrderEvent | dict[str, Any]],
        *,
        session_close: str = "15:00:00",
    ) -> list[DetectionHit]:
        """检测全部六类模式。

        **不漏检是有意为之**：任何一类检测器的输入不足时，
        返回"未命中"而不是"无法判断" —— 因为在合规场景下，
        "没检出"会被理解为"合规"，这是危险的。
        所以输入不足的情形在 ``coverage_report`` 里单独报出来。
        """
        parsed = [
            e if isinstance(e, OrderEvent) else OrderEvent.from_dict(e)
            for e in events
        ]
        hits: list[DetectionHit] = []
        hits.extend(self._detect_self_trade(parsed))
        hits.extend(self._detect_wash_trade(parsed))
        hits.extend(self._detect_spoofing(parsed))
        hits.extend(self._detect_cancellation(parsed))
        hits.extend(self._detect_late_session(parsed, session_close))
        hits.extend(self._detect_related_account(parsed))
        return hits

    # ------------------------------------------------------------------
    # ① 自成交
    # ------------------------------------------------------------------
    def _detect_self_trade(
        self, events: Sequence[OrderEvent]
    ) -> list[DetectionHit]:
        """同一账户在时间窗内出现反向成交。

        自成交的定义要点：**同一账户** + **反向** + **时间接近**。
        缺任何一个都不构成自成交 —— 比如同账户先买后卖是正常的，
        只有"几乎同时"才是。
        """
        from datetime import timedelta

        from ..common.utils import to_datetime

        window = timedelta(seconds=self.thresholds.self_trade_window_seconds)
        by_account: dict[str, list[OrderEvent]] = {}
        for e in events:
            if e.action == "trade":
                by_account.setdefault(e.account_id, []).append(e)

        hits: list[DetectionHit] = []
        for account, group in by_account.items():
            group = sorted(group, key=lambda e: e.timestamp)
            for i, first in enumerate(group):
                t1 = to_datetime(first.timestamp)
                for second in group[i + 1:]:
                    if first.side == second.side:
                        continue
                    if first.symbol != second.symbol:
                        continue
                    t2 = to_datetime(second.timestamp)
                    if t2 - t1 > window:
                        break
                    hits.append(DetectionHit(
                        pattern=ViolationPattern.SELF_TRADE,
                        severity=Severity.HIGH,
                        account_id=account,
                        symbol=first.symbol,
                        evidence_refs=(
                            f"{first.order_id}@{first.timestamp}:{first.side}"
                            f"{first.qty}",
                            f"{second.order_id}@{second.timestamp}:{second.side}"
                            f"{second.qty}",
                        ),
                        detail=(
                            f"同一账户 {account} 在 "
                            f"{(t2 - t1).total_seconds():.0f}s 内对同一标的 "
                            f"{first.symbol} 反向成交"
                        ),
                        observed=(t2 - t1).total_seconds(),
                        threshold=self.thresholds.self_trade_window_seconds,
                        clause_anchor=self.anchor_for(ViolationPattern.SELF_TRADE),
                    ))
        return hits

    # ------------------------------------------------------------------
    # ② 对倒
    # ------------------------------------------------------------------
    def _detect_wash_trade(
        self, events: Sequence[OrderEvent]
    ) -> list[DetectionHit]:
        """关联账户之间的对倒成交。

        **对倒与自成交的区别**：自成交是同一账户，对倒是**不同但关联**的账户。
        所以对倒检测必须依赖外部注入的关联关系 ——
        平台无法从交易行为本身可靠推断关联性。
        """
        if self.related_accounts is None:
            return []

        # 建立 (account_pair, symbol) → 成交列表
        pairs: dict[tuple[str, str, str], list[OrderEvent]] = {}
        for e in events:
            if e.action != "trade":
                continue
            peers = self.related_accounts.related_to(e.account_id)
            peers = peers | set(e.related_accounts)
            for peer in peers:
                key = tuple(sorted((e.account_id, peer))) + (e.symbol,)
                pairs.setdefault(key, []).append(e)

        hits: list[DetectionHit] = []
        for (acct_a, acct_b, symbol), group in pairs.items():
            buys = [e for e in group if e.side == "buy"]
            sells = [e for e in group if e.side == "sell"]
            if not buys or not sells:
                continue
            matched_amount = 0.0
            refs: list[str] = []
            remaining = list(buys)
            for sell in sells:
                for buy in remaining:
                    if buy.side != "sell":
                        amount = min(buy.amount, sell.amount)
                        if amount >= self.thresholds.wash_trade_min_amount:
                            matched_amount += amount
                            refs.append(f"{buy.order_id}@{buy.timestamp}:buy{buy.qty}")
                            refs.append(f"{sell.order_id}@{sell.timestamp}:sell{sell.qty}")
                        remaining.remove(buy)
                        break
            if matched_amount >= self.thresholds.wash_trade_min_amount and refs:
                hits.append(DetectionHit(
                    pattern=ViolationPattern.WASH_TRADE,
                    severity=Severity.HIGH,
                    account_id=acct_a,
                    symbol=symbol,
                    evidence_refs=tuple(refs),
                    detail=(
                        f"关联账户 {acct_a} / {acct_b} 对同一标的 {symbol} "
                        f"存在对倒成交，匹配金额 {matched_amount:,.0f}"
                    ),
                    observed=matched_amount,
                    threshold=self.thresholds.wash_trade_min_amount,
                    clause_anchor=self.anchor_for(ViolationPattern.WASH_TRADE),
                ))
        return hits

    # ------------------------------------------------------------------
    # ③ 拉抬打压
    # ------------------------------------------------------------------
    def _detect_spoofing(
        self, events: Sequence[OrderEvent]
    ) -> list[DetectionHit]:
        """拉抬打压：持续单向交易推动价格向对自己有利的方向，且成交量放大。

        判定用三个维度而不是单一价格变动：

        1. **方向性** —— 连续同向成交（**持续性**是操纵的关键，
           一笔买入不构成操纵）；
        2. **价格冲击** —— 价格朝**对交易者有利**的方向变动超过阈值
           （买而价涨 = 拉抬；卖而价跌 = 打压）；
        3. **成交量放大** —— 窗口内成交量相对该账户该标的的均量放大。

        三个条件同时满足才标记 —— 因为单一维度会大量误报
        （正常追涨也会让价格上涨）。

        **为什么用"连续同向段"而不是相邻两笔**：
        操纵是**一段**行为，不是一瞬间。用相邻两笔会把
        每一笔正常的分笔交易都算成操纵，误报率会高到没人看。
        """
        by_key: dict[tuple[str, str], list[OrderEvent]] = {}
        for e in events:
            if e.action == "trade":
                by_key.setdefault((e.account_id, e.symbol), []).append(e)

        hits: list[DetectionHit] = []
        for (account, symbol), group in by_key.items():
            if len(group) < 3:
                continue
            group = sorted(group, key=lambda e: e.timestamp)

            # 该标的的基准成交量（去掉当前段之后的成交中位数）
            for run in _directional_runs(group):
                if len(run) < 3:
                    continue
                others = [e for e in group if e not in run]
                if others:
                    baseline = _median_size(others)
                else:
                    # 没有可比样本时，用**段内首笔**做基准 ——
                    # 此时判定的是"规模是否在段内逐笔放大"，
                    # 这本身就是操纵的典型形态（小额试探后大额推动）。
                    baseline = float(run[0].qty)
                if baseline <= 0:
                    continue
                run_size = _median_size(run)
                volume_ratio = run_size / baseline
                if volume_ratio < self.thresholds.spoofing_volume_ratio:
                    continue

                first, last = run[0], run[-1]
                if first.price <= 0:
                    continue
                impact = (last.price - first.price) / first.price
                # 方向性：价格朝对交易者有利的方向
                if first.side == "buy" and impact > 0:
                    direction = "拉抬"
                    adverse = impact
                elif first.side == "sell" and impact < 0:
                    direction = "打压"
                    adverse = abs(impact)
                else:
                    continue
                if adverse < self.thresholds.spoofing_price_impact:
                    continue
                hits.append(DetectionHit(
                    pattern=ViolationPattern.SPOOFING,
                    severity=Severity.MEDIUM,
                    account_id=account,
                    symbol=symbol,
                    evidence_refs=tuple(
                        f"{e.order_id}@{e.timestamp}:{e.side}"
                        f"{e.qty}@{e.price}"
                        for e in run[:20]
                    ),
                    detail=(
                        f"疑似{direction}：{account} 连续 {len(run)} 笔"
                        f"{first.side}推动 {symbol} 价格变动 {adverse:.2%}，"
                        f"成交规模为基准的 {volume_ratio:.1f} 倍"
                    ),
                    observed=adverse,
                    threshold=self.thresholds.spoofing_price_impact,
                    clause_anchor=self.anchor_for(ViolationPattern.SPOOFING),
                ))
        return hits

    # ------------------------------------------------------------------
    # ④ 频繁撤单
    # ------------------------------------------------------------------
    def _detect_cancellation(
        self, events: Sequence[OrderEvent]
    ) -> list[DetectionHit]:
        """撤单率过高。

        **样本量不足时不判定** —— 3 笔里撤 1 笔是 33%，
        但这个数字没有意义。所以设了 ``cancellation_min_samples``。
        """
        by_account: dict[str, dict[str, int]] = {}
        for e in events:
            if e.action not in ("new", "cancel"):
                continue
            bucket = by_account.setdefault(e.account_id, {"new": 0, "cancel": 0})
            bucket[e.action] += 1

        hits: list[DetectionHit] = []
        for account, counts in by_account.items():
            total = counts["new"]
            if total < self.thresholds.cancellation_min_samples:
                continue
            rate = counts["cancel"] / total if total else 0.0
            if rate <= self.thresholds.cancellation_rate_limit:
                continue
            cancels = [e for e in events
                       if e.account_id == account and e.action == "cancel"]
            hits.append(DetectionHit(
                pattern=ViolationPattern.EXCESSIVE_CANCELLATION,
                severity=Severity.MEDIUM,
                account_id=account,
                symbol=cancels[0].symbol if cancels else "",
                evidence_refs=tuple(
                    f"{e.order_id}@{e.timestamp}:cancel" for e in cancels[:20]
                ) or (f"{account}:cancel_count={counts['cancel']}",),
                detail=(
                    f"账户 {account} 撤单率 {rate:.1%}"
                    f"（{counts['cancel']}/{total}）超过阈值 "
                    f"{self.thresholds.cancellation_rate_limit:.0%}"
                ),
                observed=rate,
                threshold=self.thresholds.cancellation_rate_limit,
                clause_anchor=self.anchor_for(
                    ViolationPattern.EXCESSIVE_CANCELLATION
                ),
            ))
        return hits

    # ------------------------------------------------------------------
    # ⑤ 尾盘异动
    # ------------------------------------------------------------------
    def _detect_late_session(
        self, events: Sequence[OrderEvent], session_close: str
    ) -> list[DetectionHit]:
        """尾盘成交集中度过高。

        **按账户 + 标的聚合**，因为异动是账户层面的行为。
        """
        from datetime import datetime, time as time_cls

        close_h, close_m, close_s = (
            int(x) for x in session_close.split(":")
        )
        close_time = time_cls(close_h, close_m, close_s)
        window_minutes = self.thresholds.late_session_minutes

        buckets: dict[tuple[str, str], list[OrderEvent]] = {}
        for e in events:
            if e.action != "trade":
                continue
            try:
                ts = datetime.fromisoformat(e.timestamp)
            except ValueError:
                continue
            t = ts.time()
            # 尾盘窗口：[close - window, close]
            start_seconds = (
                close_h * 3600 + close_m * 60 + close_s
                - window_minutes * 60
            )
            cur_seconds = t.hour * 3600 + t.minute * 60 + t.second
            if not (start_seconds <= cur_seconds <= close_h * 3600 + close_m * 60 + close_s):
                continue
            buckets.setdefault((e.account_id, e.symbol), []).append(e)

        all_volume: dict[tuple[str, str], float] = {}
        for e in events:
            if e.action == "trade":
                key = (e.account_id, e.symbol)
                all_volume[key] = all_volume.get(key, 0.0) + e.qty

        hits: list[DetectionHit] = []
        for key, group in buckets.items():
            account, symbol = key
            total_qty = all_volume.get(key, 0.0)
            if total_qty <= 0:
                continue
            late_qty = sum(e.qty for e in group)
            share = late_qty / total_qty
            if share <= self.thresholds.late_session_volume_share:
                continue
            hits.append(DetectionHit(
                pattern=ViolationPattern.LATE_SESSION_SPIKE,
                severity=Severity.MEDIUM,
                account_id=account,
                symbol=symbol,
                evidence_refs=tuple(
                    f"{e.order_id}@{e.timestamp}:{e.qty}" for e in group[:20]
                ),
                detail=(
                    f"账户 {account} 标的 {symbol} 尾盘 {window_minutes:.0f} 分钟内"
                    f"成交占比 {share:.1%} 超过阈值 "
                    f"{self.thresholds.late_session_volume_share:.0%}"
                ),
                observed=share,
                threshold=self.thresholds.late_session_volume_share,
                clause_anchor=self.anchor_for(ViolationPattern.LATE_SESSION_SPIKE),
            ))
        return hits

    # ------------------------------------------------------------------
    # ⑥ 关联账户
    # ------------------------------------------------------------------
    def _detect_related_account(
        self, events: Sequence[OrderEvent]
    ) -> list[DetectionHit]:
        """同一策略或同一时间窗内，多个关联账户同时活动。

        这条本身**不一定是违规** —— 它是**需要人工确认的线索**：
        关联账户同时交易可能是策略分片（正常），
        也可能是代持或对倒（违规）。所以严重级是 LOW。
        """
        if self.related_accounts is None:
            return []

        # 按 (symbol, 时间窗) 聚合账户
        buckets: dict[tuple[str, str], set[str]] = {}
        for e in events:
            if e.action != "trade":
                continue
            peers = self.related_accounts.related_to(e.account_id)
            if not peers:
                continue
            hour = e.timestamp[:13]  # YYYY-MM-DDTHH
            for peer in peers:
                buckets.setdefault((e.symbol, hour), set()).add(e.account_id)
                buckets[(e.symbol, hour)].add(peer)

        hits: list[DetectionHit] = []
        for (symbol, hour), accounts in buckets.items():
            if len(accounts) < 2:
                continue
            refs = tuple(
                f"{symbol}@{hour}:{a}" for a in sorted(accounts)[:20]
            )
            hits.append(DetectionHit(
                pattern=ViolationPattern.RELATED_ACCOUNT,
                severity=Severity.LOW,
                account_id=sorted(accounts)[0],
                symbol=symbol,
                evidence_refs=refs,
                detail=(
                    f"关联账户 {sorted(accounts)} 在 {hour} 时段同时交易 {symbol}"
                    f"（来源: {self.related_accounts.source}）"
                ),
                observed=float(len(accounts)),
                threshold=2.0,
                clause_anchor=self.anchor_for(ViolationPattern.RELATED_ACCOUNT),
            ))
        return hits

    # ------------------------------------------------------------------
    # 覆盖率报告
    # ------------------------------------------------------------------
    def coverage_report(
        self,
        events: Sequence[OrderEvent | dict[str, Any]],
    ) -> dict[str, Any]:
        """**每一类模式的检测覆盖情况**。

        PRD 要求召回 100%，那么"哪些模式根本没法检"必须可见 ——
        比如没注入关联关系时，对倒和关联账户检测就完全失效。

        **不能检测 ≠ 没有违规** —— 这个区分必须在报告里显式说明，
        否则合规官会把"未检测到"误读为"不存在"。
        """
        parsed = [
            e if isinstance(e, OrderEvent) else OrderEvent.from_dict(e)
            for e in events
        ]
        trades = [e for e in parsed if e.action == "trade"]
        has_cancels = any(e.action == "cancel" for e in parsed)
        has_new = any(e.action == "new" for e in parsed)
        has_related = self.related_accounts is not None

        coverage = {
            ViolationPattern.SELF_TRADE.value: {
                "enabled": True,
                "reason": "",
                "detectable": len(trades) >= 2,
            },
            ViolationPattern.WASH_TRADE.value: {
                "enabled": has_related,
                "reason": "" if has_related else "未注入关联账户映射，无法检测对倒",
                "detectable": has_related and len(trades) >= 2,
            },
            ViolationPattern.SPOOFING.value: {
                "enabled": True,
                "reason": "",
                "detectable": len(trades) >= 3,
            },
            ViolationPattern.EXCESSIVE_CANCELLATION.value: {
                "enabled": has_new and has_cancels,
                "reason": "" if (has_new and has_cancels) else "缺少报单/撤单事件，无法计算撤单率",
                "detectable": has_new and has_cancels,
            },
            ViolationPattern.LATE_SESSION_SPIKE.value: {
                "enabled": True,
                "reason": "",
                "detectable": len(trades) >= 2,
            },
            ViolationPattern.RELATED_ACCOUNT.value: {
                "enabled": has_related,
                "reason": "" if has_related else "未注入关联账户映射，无法检测关联账户活动",
                "detectable": has_related,
            },
        }
        detectable = sum(1 for c in coverage.values() if c["detectable"])
        return {
            "total_patterns": len(coverage),
            "detectable_patterns": detectable,
            "coverage_rate": detectable / len(coverage) if coverage else 0.0,
            "coverage": coverage,
            "note": (
                "**不能检测 ≠ 没有违规** —— "
                "detectable=False 的模式在本次数据下不可判定，"
                "不能据此认为合规"
            ),
        }

    # ------------------------------------------------------------------
    def recall_report(
        self,
        samples: Sequence[tuple[Sequence[OrderEvent | dict[str, Any]], ViolationPattern]],
    ) -> dict[str, Any]:
        """**召回率统计**（PRD 5.6 / 15.1 E6：召回 100%）。

        :param samples: (事件序列, 期望命中的模式) 列表

        **漏报（recall < 1）必须被当成缺陷**，而不是"阈值太严" ——
        PRD 的口径是"宁可误报"。所以这个报告默认把漏报列成问题。
        """
        detected_total = 0
        missed: list[dict[str, Any]] = []
        by_pattern: dict[str, int] = {}
        missed_by_pattern: dict[str, int] = {}

        for idx, (events, expected) in enumerate(samples):
            hits = self.detect(events)
            found = {h.pattern for h in hits}
            by_pattern[expected.value] = by_pattern.get(expected.value, 0) + 1
            if expected in found:
                detected_total += 1
            else:
                missed_by_pattern[expected.value] = missed_by_pattern.get(
                    expected.value, 0
                ) + 1
                missed.append({
                    "sample_index": idx,
                    "expected": expected.value,
                    "detected": sorted(p.value for p in found),
                })

        total = len(samples)
        recall = detected_total / total if total else 1.0
        return {
            "total": total,
            "detected": detected_total,
            "missed": len(missed),
            "recall": recall,
            "meets_target": recall >= 1.0,
            "missed_samples": missed,
            "samples_by_pattern": by_pattern,
            "missed_by_pattern": missed_by_pattern,
        }
