"""假设卡与哈希锁定（防 HARKing）。

对应 PRD 6.3 关键设计说明 1：

> **G0 的"哈希锁定"是防 HARKing 的核心机制**。
> 假设卡在取数前计算 ``hypothesis_hash``，回测报告中必须携带同一 hash。
> 若研究员在看完结果后修改假设，hash 不匹配 → G2 直接 BLOCK。
> 这把"事后编故事"从"道德问题"变成"技术不可能"。

本模块提供：
- :class:`HypothesisCard`：带必填字段、可证伪条件、状态机；
- :func:`lock_hypothesis`：G0 通过后的哈希锁定（不可变快照）；
- :class:`HypothesisVault`：存放已锁定卡片，篡改检测。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from ..common.enums import RejectReason
from ..common.hashing import hash_obj, new_id, utc_now
from ..errors import HashMismatch, NotFoundError, ValidationError

__all__ = [
    "HypothesisStatus",
    "HypothesisCard",
    "LockedHypothesis",
    "HypothesisVault",
]


class HypothesisStatus(str, Enum):
    DRAFT = "draft"
    LOCKED = "locked"
    INVALIDATED = "invalidated"   # 修改过 → 失效


@dataclass
class HypothesisCard:
    """假设卡（PRD 11.1 ``HYPOTHESIS_CARD``）。"""

    hypothesis_id: str
    tenant_id: str
    economic_logic: str
    falsifiable_prediction: str
    applicable_regime: str
    failure_condition: str
    data_dependency: str
    researcher: str
    created_at: str = field(default_factory=lambda: utc_now().isoformat())
    status: HypothesisStatus = HypothesisStatus.DRAFT
    hypothesis_hash: str | None = None
    signed_by: str | None = None
    signed_at: str | None = None
    related_factor_ids: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------
    def validate(self) -> list[str]:
        """返回缺失/不合规字段列表（空列表表示通过）。"""
        gaps: list[str] = []
        for name in (
            "economic_logic",
            "falsifiable_prediction",
            "applicable_regime",
            "failure_condition",
            "data_dependency",
        ):
            if not str(getattr(self, name) or "").strip():
                gaps.append(name)
        return gaps

    def is_falsifiable(self) -> bool:
        """是否可证伪 —— 无失效条件即不可证伪（PRD 6.3 G0 自动检查项③）。"""
        return bool(self.failure_condition and self.failure_condition.strip())

    def canonical_payload(self) -> dict[str, Any]:
        """参与哈希的规范 payload（**不含**签名字段与状态）。"""
        return {
            "hypothesis_id": self.hypothesis_id,
            "tenant_id": self.tenant_id,
            "economic_logic": self.economic_logic,
            "falsifiable_prediction": self.falsifiable_prediction,
            "applicable_regime": self.applicable_regime,
            "failure_condition": self.failure_condition,
            "data_dependency": self.data_dependency,
            "researcher": self.researcher,
        }

    def compute_hash(self) -> str:
        return hash_obj(self.canonical_payload())

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "tenant_id": self.tenant_id,
            "economic_logic": self.economic_logic,
            "falsifiable_prediction": self.falsifiable_prediction,
            "applicable_regime": self.applicable_regime,
            "failure_condition": self.failure_condition,
            "data_dependency": self.data_dependency,
            "researcher": self.researcher,
            "created_at": self.created_at,
            "status": self.status.value,
            "hypothesis_hash": self.hypothesis_hash,
            "signed_by": self.signed_by,
            "signed_at": self.signed_at,
            "related_factor_ids": list(self.related_factor_ids),
        }


@dataclass
class LockedHypothesis:
    """已锁定的假设（不可变快照）。

    ``payload`` 是锁定瞬间的**深拷贝**，因此后续对原卡片对象的修改
    不会影响它 —— 而 :meth:`HypothesisVault.verify` 检测的是
    **原卡片对象**是否被改动（这是防 HARKing 的核心）。
    """

    hypothesis_id: str
    tenant_id: str
    hypothesis_hash: str
    signed_by: str
    signed_at: str
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "tenant_id": self.tenant_id,
            "hypothesis_hash": self.hypothesis_hash,
            "signed_by": self.signed_by,
            "signed_at": self.signed_at,
            "payload": dict(self.payload),
        }


class HypothesisVault:
    """假设卡保险库：存放锁定快照 + 篡改检测。

    关键点：保险库持有**卡片对象引用**，因此研究员在锁定后修改原卡片
    会被 :meth:`verify` 立即发现 —— 这正是"把 HARKing 从道德问题
    变成技术不可能"的实现方式（PRD 6.3 关键设计说明 1）。
    """

    def __init__(self) -> None:
        self._locked: dict[str, LockedHypothesis] = {}
        self._cards: dict[str, HypothesisCard] = {}
        self._invalidated: set[str] = set()

    # ------------------------------------------------------------------
    def lock(self, card: HypothesisCard, *, signed_by: str) -> LockedHypothesis:
        """G0 通过 → 哈希锁定。

        锁定后若卡片内容被修改，``verify`` 会检测到哈希不匹配。
        """
        if not signed_by:
            raise ValidationError("必须由人类签署", reason_code="missing_required_field")
        gaps = card.validate()
        if gaps:
            raise ValidationError(
                f"假设卡字段不完整: {gaps}",
                reason_code="missing_required_field",
            )
        if not card.is_falsifiable():
            raise ValidationError(
                "假设不可证伪（无失效条件）", reason_code="invalid_argument"
            )
        h = card.compute_hash()
        locked = LockedHypothesis(
            hypothesis_id=card.hypothesis_id,
            tenant_id=card.tenant_id,
            hypothesis_hash=h,
            signed_by=signed_by,
            signed_at=utc_now().isoformat(),
            payload=card.canonical_payload(),
        )
        self._locked[card.hypothesis_id] = locked
        self._cards[card.hypothesis_id] = card
        card.hypothesis_hash = h
        card.signed_by = signed_by
        card.signed_at = locked.signed_at
        card.status = HypothesisStatus.LOCKED
        return locked

    # ------------------------------------------------------------------
    def get(self, hypothesis_id: str) -> LockedHypothesis:
        locked = self._locked.get(hypothesis_id)
        if locked is None:
            raise NotFoundError(f"假设未锁定: {hypothesis_id}")
        return locked

    def verify(self, hypothesis_id: str) -> bool:
        """校验锁定后的卡片未被篡改。

        两种篡改都能被发现：
        1. 原卡片对象内容被改（典型 HARKing 场景）；
        2. 保险库中的快照 payload 被改（存储层篡改）。
        """
        locked = self._locked.get(hypothesis_id)
        if locked is None:
            return False
        if hash_obj(locked.payload) != locked.hypothesis_hash:
            return False
        card = self._cards.get(hypothesis_id)
        if card is not None and card.compute_hash() != locked.hypothesis_hash:
            return False
        return True

    def assert_valid(self, hypothesis_id: str) -> None:
        """校验失败 → 抛 HashMismatch（防 HARKing 的技术拦截点）。"""
        locked = self.get(hypothesis_id)
        card = self._cards.get(hypothesis_id)
        if card is not None and card.compute_hash() != locked.hypothesis_hash:
            raise HashMismatch(
                f"假设卡 {hypothesis_id} 在锁定后被修改（疑似 HARKing）",
                reason_code="hash_mismatch",
            )
        if hash_obj(locked.payload) != locked.hypothesis_hash:
            raise HashMismatch(
                f"假设卡 {hypothesis_id} 的锁定快照哈希不匹配：存储层被篡改",
                reason_code="hash_mismatch",
            )

    def invalidate(self, hypothesis_id: str) -> None:
        """作废（回测后修改假设 → 立即失效）。"""
        self._invalidated.add(hypothesis_id)

    def is_invalidated(self, hypothesis_id: str) -> bool:
        return hypothesis_id in self._invalidated

    def check_report_hash(self, hypothesis_id: str, report_hash: str) -> None:
        """G2 拦截点：回测报告携带的假设哈希必须与锁定哈希一致。"""
        locked = self.get(hypothesis_id)
        if locked.hypothesis_hash != report_hash:
            raise HashMismatch(
                "回测报告假设哈希与锁定哈希不一致 —— 疑似 HARKing（事后编假设）",
                reason_code="hash_mismatch",
                signed=locked.hypothesis_hash,
                report=report_hash,
            )

    @property
    def locked_hypotheses(self) -> tuple[LockedHypothesis, ...]:
        return tuple(self._locked.values())

    def all_valid(self) -> bool:
        return all(self.verify(hid) for hid in self._locked)
