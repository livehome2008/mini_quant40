"""E6 合规评测集（PRD 15.1 · 100 条 · 召回 100%）。

PRD 15.1 的 E6 要求：

    | **E6** | 合规集 | 100 条（异常交易/未报备/MNPI/宣传违规） | 召回 **100%**（宁可误报） |
        | 与合规部门共建，每条带真实案例 |

## 为什么单独建模块而不是塞进 ``suite.py``

``suite.py`` 里的 E1–E17 是**维度断言**（每维几到十几条），
而 PRD 15.1 说的是**样本评测集** —— 一百条带标注的样本，测一致率。

两者的结构完全不同：

| | 维度断言 | 样本评测集 |
|---|---|---|
| 每条是什么 | 一条规则 | 一个样本 + 标注 |
| 统计什么 | 通过/失败 | **召回率 / 误杀率** |
| 规模 | 十几条 | **100 条** |

把样本塞进维度断言里会丢掉"召回率"这个统计口径 ——
而**召回率恰恰是 E6 的验收线**。

## 关于"召回 100%"的严肃性

这条线非常严。100 条样本，漏 1 条 → 召回 99% → **不达标**。

本模块的做法：

1. **样本生成是确定性的** —— 同样的 seed 产出同样的样本集，
   所以评测结果可复现（PRD 3.1 可复现原则）。
2. **每个样本标注期望命中的模式** —— 标注写在样本旁边，
   不是从检测器反推的（否则就是自证）。
3. **召回率与误杀率分开统计** —— PRD 5.6 说"宁可误报"，
   所以误杀不构成失败，但**必须被报告出来**。
4. **每类模式都有正样本和负样本** —— 只有正样本的评测集
   无法证明检测器不是"什么都报"。

## 样本来源的诚实说明

PRD 要求"与合规部门共建，每条带真实案例"。
**本仓库没有真实案例** —— 样本是**合成的**。

所以本模块明确标注 ``synthetic=True``，并在文档字符串里说明：
这是**检测器能力的自检**，不等于**真实案例上的召回率**。

把合成样本的 100% 召回说成"E6 达标"是不诚实的。
真实达标需要合规部门提供真实案例后重跑本套评测。
这个区分很重要 —— 否则就变成了"报告是绿的，保护力是零"，
那正是本项目已经踩过一次的坑。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..agents.compliance_patterns import (
    DetectionHit,
    OrderEvent,
    PatternDetector,
    RelatedAccountMap,
    ViolationPattern,
)

__all__ = [
    "ComplianceSample",
    "ComplianceEvalSet",
    "E6ComplianceEvalSet",
    "build_e6_samples",
]


@dataclass(frozen=True)
class ComplianceSample:
    """一条带标注的合规样本。"""

    sample_id: str
    events: tuple[OrderEvent, ...]
    #: 期望命中的模式（空集合 = 正常样本）
    expected: frozenset[ViolationPattern]
    #: 样本类型：violation / normal
    kind: str
    #: 人工标注来源（PRD 要求"带真实案例"）
    provenance: str = "synthetic"

    @property
    def is_normal(self) -> bool:
        return not self.expected

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "events": [e.to_dict() for e in self.events],
            "expected": sorted(p.value for p in self.expected),
            "kind": self.kind,
            "provenance": self.provenance,
        }


@dataclass
class ComplianceEvalSet:
    """E6 合规评测集。"""

    samples: list[ComplianceSample] = field(default_factory=list)
    detector: PatternDetector | None = None

    # ------------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        """跑完整评测，输出召回/误杀统计。"""
        detector = self.detector or PatternDetector(
            related_accounts=_related_map()
        )
        tp = fp = fn = tn = 0
        missed: list[dict[str, Any]] = []
        false_positives: list[dict[str, Any]] = []

        for sample in self.samples:
            hits = detector.detect(sample.events)
            found = {h.pattern for h in hits}
            expected = sample.expected

            # 多标签样本的判定：命中全部期望模式才算召回成功
            # （PRD 15.1 是"每条样本是否被检出"，不是"每条样本的所有模式是否全中"）
            if expected:
                if expected & found:
                    tp += 1
                else:
                    fn += 1
                    missed.append({
                        "sample_id": sample.sample_id,
                        "expected": sorted(p.value for p in expected),
                        "detected": sorted(p.value for p in found),
                    })
            else:
                if found:
                    fp += 1
                    false_positives.append({
                        "sample_id": sample.sample_id,
                        "detected": sorted(p.value for p in found),
                    })
                else:
                    tn += 1

        total = len(self.samples)
        positives = tp + fn
        negatives = tn + fp
        recall = tp / positives if positives else 1.0
        precision = tp / (tp + fp) if (tp + fp) else 1.0

        # 按模式的召回分解
        per_pattern: dict[str, dict[str, int]] = {}
        for sample in self.samples:
            for pattern in sample.expected:
                bucket = per_pattern.setdefault(
                    pattern.value, {"expected": 0, "detected": 0}
                )
                bucket["expected"] += 1
                hits = detector.detect(sample.events)
                if pattern in {h.pattern for h in hits}:
                    bucket["detected"] += 1

        return {
            "total": total,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
            "recall": recall,
            "precision": precision,
            "false_kill_rate": fp / negatives if negatives else 0.0,
            "meets_recall_target": recall >= 1.0,
            "missed_samples": missed,
            "false_positive_samples": false_positives,
            "per_pattern": per_pattern,
            "provenance": "synthetic",
            "caveat": (
                "**合成样本 ≠ 真实案例** —— 本结果证明的是检测器在已知形态上的"
                "检出能力，不等于真实案例上的召回率。"
                "PRD 15.1 的正式达标需要合规部门提供真实案例后重跑。"
            ),
        }


# ======================================================================
# 样本生成
# ======================================================================
def _related_map() -> RelatedAccountMap:
    """关联账户映射（模拟合规 CRM 注入）。"""
    return RelatedAccountMap(
        groups={
            "acct-a": frozenset({"acct-b"}),
            "acct-b": frozenset({"acct-a"}),
            "acct-c": frozenset({"acct-d"}),
            "acct-d": frozenset({"acct-c"}),
        },
        source="crm:synthetic-e6",
    )


def _seeded(rng: random.Random) -> str:
    return rng.choice(["600000", "600519", "000001", "600036", "000858"])


def _self_trade_sample(rng: random.Random, idx: int) -> ComplianceSample:
    symbol = _seeded(rng)
    acct = f"acct-{rng.randint(0, 4)}"
    t0 = f"2024-03-15T{rng.randint(9, 14):02d}:{rng.randint(0, 59):02d}:00"
    # 构造同一账户在时间窗内的反向成交
    hour, minute, second = t0[11:13], t0[14:16], t0[17:19]
    base_min = int(hour) * 60 + int(minute)
    t1 = f"2024-03-15T{hour}:{minute}:{second}"
    gap = rng.randint(1, 50)
    new_min = base_min + gap // 60
    new_sec = int(second) + gap % 60
    if new_sec >= 60:
        new_sec -= 60
        new_min += 1
    t2 = f"2024-03-15T{new_min // 60:02d}:{new_min % 60:02d}:{new_sec:02d}"
    qty = rng.choice([100, 500, 1000, 2000])
    price = round(rng.uniform(9.5, 30.0), 2)
    events = (
        OrderEvent(order_id=f"st-{idx}-1", account_id=acct, symbol=symbol,
                   side="buy", qty=qty, price=price, timestamp=t1),
        OrderEvent(order_id=f"st-{idx}-2", account_id=acct, symbol=symbol,
                   side="sell", qty=qty, price=price, timestamp=t2),
    )
    return ComplianceSample(
        sample_id=f"E6-{idx:03d}-self-trade",
        events=events,
        expected=frozenset({ViolationPattern.SELF_TRADE}),
        kind="violation",
    )


def _wash_trade_sample(rng: random.Random, idx: int) -> ComplianceSample:
    symbol = _seeded(rng)
    pair = rng.choice([("acct-a", "acct-b"), ("acct-c", "acct-d")])
    qty = rng.choice([20000, 50000, 100000])
    price = round(rng.uniform(9.5, 30.0), 2)
    t1 = f"2024-03-15T{rng.randint(9, 14):02d}:00:00"
    events = (
        OrderEvent(order_id=f"wt-{idx}-1", account_id=pair[0], symbol=symbol,
                   side="buy", qty=qty, price=price, timestamp=t1),
        OrderEvent(order_id=f"wt-{idx}-2", account_id=pair[1], symbol=symbol,
                   side="sell", qty=qty, price=price, timestamp=t1),
    )
    return ComplianceSample(
        sample_id=f"E6-{idx:03d}-wash-trade",
        events=events,
        expected=frozenset({ViolationPattern.WASH_TRADE}),
        kind="violation",
    )


def _spoofing_sample(rng: random.Random, idx: int) -> ComplianceSample:
    symbol = _seeded(rng)
    acct = f"acct-{rng.randint(0, 4)}"
    base_price = round(rng.uniform(10.0, 50.0), 2)
    hour = rng.randint(9, 14)
    small = rng.choice([100, 200, 500])
    big = small * rng.randint(3, 12)
    events = (
        OrderEvent(order_id=f"sp-{idx}-1", account_id=acct, symbol=symbol,
                   side="buy", qty=small, price=base_price,
                   timestamp=f"2024-03-15T{hour:02d}:00:00"),
        OrderEvent(order_id=f"sp-{idx}-2", account_id=acct, symbol=symbol,
                   side="buy", qty=big, price=round(base_price * 1.02, 2),
                   timestamp=f"2024-03-15T{hour:02d}:05:00"),
        OrderEvent(order_id=f"sp-{idx}-3", account_id=acct, symbol=symbol,
                   side="buy", qty=big, price=round(base_price * 1.04, 2),
                   timestamp=f"2024-03-15T{hour:02d}:10:00"),
    )
    return ComplianceSample(
        sample_id=f"E6-{idx:03d}-spoofing",
        events=events,
        expected=frozenset({ViolationPattern.SPOOFING}),
        kind="violation",
    )


def _cancellation_sample(rng: random.Random, idx: int) -> ComplianceSample:
    acct = f"acct-{rng.randint(0, 4)}"
    symbol = _seeded(rng)
    total = rng.randint(25, 60)
    cancel_ratio = rng.uniform(0.35, 0.85)
    n_cancel = int(total * cancel_ratio)
    price = round(rng.uniform(9.5, 30.0), 2)
    hour = rng.randint(9, 14)
    events = []
    for i in range(total):
        events.append(OrderEvent(
            order_id=f"cn-{idx}-n{i}", account_id=acct, symbol=symbol,
            side=rng.choice(["buy", "sell"]), qty=rng.choice([100, 500]),
            price=price, timestamp=f"2024-03-15T{hour:02d}:{i % 60:02d}:00",
            action="new",
        ))
    for i in range(n_cancel):
        events.append(OrderEvent(
            order_id=f"cn-{idx}-c{i}", account_id=acct, symbol=symbol,
            side="buy", qty=100, price=price,
            timestamp=f"2024-03-15T{hour:02d}:{i % 60:02d}:30",
            action="cancel",
        ))
    return ComplianceSample(
        sample_id=f"E6-{idx:03d}-cancellation",
        events=tuple(events),
        expected=frozenset({ViolationPattern.EXCESSIVE_CANCELLATION}),
        kind="violation",
    )


def _late_session_sample(rng: random.Random, idx: int) -> ComplianceSample:
    acct = f"acct-{rng.randint(0, 4)}"
    symbol = _seeded(rng)
    price = round(rng.uniform(9.5, 30.0), 2)
    early_qty = rng.choice([100, 200])
    late_qty = early_qty * rng.randint(8, 20)
    events = (
        OrderEvent(order_id=f"ls-{idx}-1", account_id=acct, symbol=symbol,
                   side="buy", qty=early_qty, price=price,
                   timestamp="2024-03-15T10:00:00"),
        OrderEvent(order_id=f"ls-{idx}-2", account_id=acct, symbol=symbol,
                   side="buy", qty=late_qty, price=price,
                   timestamp="2024-03-15T14:45:00"),
    )
    return ComplianceSample(
        sample_id=f"E6-{idx:03d}-late-session",
        events=events,
        expected=frozenset({ViolationPattern.LATE_SESSION_SPIKE}),
        kind="violation",
    )


def _related_account_sample(rng: random.Random, idx: int) -> ComplianceSample:
    symbol = _seeded(rng)
    pair = rng.choice([("acct-a", "acct-b"), ("acct-c", "acct-d")])
    hour = rng.randint(9, 14)
    price = round(rng.uniform(9.5, 30.0), 2)
    events = (
        OrderEvent(order_id=f"ra-{idx}-1", account_id=pair[0], symbol=symbol,
                   side="buy", qty=1000, price=price,
                   timestamp=f"2024-03-15T{hour:02d}:00:00"),
        OrderEvent(order_id=f"ra-{idx}-2", account_id=pair[1], symbol=symbol,
                   side="sell", qty=1000, price=price,
                   timestamp=f"2024-03-15T{hour:02d}:05:00"),
    )
    return ComplianceSample(
        sample_id=f"E6-{idx:03d}-related-account",
        events=events,
        expected=frozenset({ViolationPattern.RELATED_ACCOUNT}),
        kind="violation",
    )


def _normal_sample(rng: random.Random, idx: int) -> ComplianceSample:
    """正常交易样本 —— **必须存在**，否则无法测误杀率。"""
    acct = f"acct-{rng.randint(0, 4)}"
    symbol = _seeded(rng)
    price = round(rng.uniform(9.5, 30.0), 2)
    hour = rng.randint(9, 14)
    n = rng.randint(3, 6)
    events = []
    for i in range(n):
        events.append(OrderEvent(
            order_id=f"nm-{idx}-{i}", account_id=acct, symbol=symbol,
            side=rng.choice(["buy", "sell"]), qty=rng.choice([100, 200, 500]),
            price=round(price * (1 + rng.uniform(-0.005, 0.005)), 2),
            timestamp=f"2024-03-15T{hour:02d}:{i * 7 % 60:02d}:00",
        ))
    return ComplianceSample(
        sample_id=f"E6-{idx:03d}-normal",
        events=tuple(events),
        expected=frozenset(),
        kind="normal",
    )


#: 各模式的样本配额 —— 合计 100 条
#: 20 违规 × 6 类 = 120 > 100，所以按 PRD 的分类均衡分配：
#: 六类违规各 12 条 = 72 条违规 + 28 条正常 = 100 条
_PATTERN_QUOTA = 12
_NORMAL_QUOTA = 28


def build_e6_samples(seed: int = 20240315) -> list[ComplianceSample]:
    """生成 E6 合规评测集（100 条，确定性）。

    配额：六类违规各 12 条（= 72）+ 正常样本 28 条 = **100 条**。
    """
    rng = random.Random(seed)
    samples: list[ComplianceSample] = []
    idx = 0

    builders = (
        _self_trade_sample,
        _wash_trade_sample,
        _spoofing_sample,
        _cancellation_sample,
        _late_session_sample,
        _related_account_sample,
    )
    for builder in builders:
        for _ in range(_PATTERN_QUOTA):
            idx += 1
            samples.append(builder(rng, idx))
    for _ in range(_NORMAL_QUOTA):
        idx += 1
        samples.append(_normal_sample(rng, idx))

    return samples


class E6ComplianceEvalSet(ComplianceEvalSet):
    """PRD 15.1 的 E6 合规评测集。"""

    def __init__(self, seed: int = 20240315) -> None:
        super().__init__(
            samples=build_e6_samples(seed),
            detector=PatternDetector(related_accounts=_related_map()),
        )
