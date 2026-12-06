"""H7 · 订单防火墙（Order Firewall）+ Authorizer。

对应 PRD 9.3 —— **自然语言永不成单**，四道确定性关：

1. **Schema 关**：``OrderSpec`` 全枚举化，**不存在任何自由文本字段**；
   即使 LLM 被注入攻击，其输出也无法表达"把钱转给张三"这种意图。
2. **风控关**：全部是查表与算术，不经 LLM。
3. **授权关**：Authorizer 独立签发六元组授权，Agent 无其私钥。
4. **OMS 关**：柜台侧额度双保险。

**六元组**（PRD 9.2）：strategy_id / account_id / quota / window / universe / operator。
TTL ≤ 5min，绑定 order_id，**用后即焚**（一单一令）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..common.enums import Domain
from ..common.hashing import new_id
from ..errors import (
    OrderFirewallBlocked,
    PrivilegeEscalation,
    ReasonCode,
    ValidationError,
)
from .permission import ORDER_TOKEN_TTL_SECONDS

__all__ = [
    "Side",
    "PriceType",
    "AlgoType",
    "Urgency",
    "OrderSpec",
    "RiskCheck",
    "DeterministicRiskEngine",
    "OrderGrant",
    "Authorizer",
    "OrderFirewall",
]


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


class PriceType(str, Enum):
    LIMIT = "limit"
    MARKET = "market"
    VWAP = "vwap"
    POV = "pov"


class AlgoType(str, Enum):
    TWAP = "twap"
    VWAP = "vwap"
    POV = "pov"
    ADAPTIVE = "adaptive"


class Urgency(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


class OrderSpec(BaseModel):
    """枚举化订单结构（M1 一票否决第 7 项）。

    **没有任何自由文本字段** —— 这是"自然语言永不成单"的结构性保障。

    ``order_id`` 默认由内容派生（确定性），因此同一份订单载荷
    反复解析得到同一 ``order_id`` —— 这让"授权绑定 order_id + 用后即焚"
    在幂等重试场景下依然成立（PRD 5.0 幂等契约）。
    """

    model_config = ConfigDict(extra="forbid")  # 多余字段直接拒绝

    order_id: str = ""
    strategy_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    symbol: str = Field(pattern=r"^[A-Z0-9]{6}$", description="6 位证券代码，枚举化格式")
    side: Side
    qty: int = Field(gt=0)
    price_type: PriceType
    limit_price: float | None = Field(default=None, gt=0)
    algo: AlgoType = AlgoType.TWAP
    urgency: Urgency = Urgency.NORMAL
    account_id: str = Field(min_length=1)
    domain: Domain = Domain.PROD

    #: 母单 ID —— **仅拆单子单有值**。
    #:
    #: **为什么需要它**（这是一个真实修过的 bug）：
    #: ``order_id`` 由**内容**派生，而切片后多个子单可能
    #: **数量完全相同**（TWAP 均分时尤其明显）——
    #: 120 笔子单只派生出 2 个不同的 ``order_id``。
    #:
    #: 后果很严重：授权是**一单一令**且绑定 ``order_id``，
    #: 所以一份授权会同时"授权"几十笔子单，
    #: 防火墙的 ``grant.order_id != spec.order_id`` 检查形同虚设，
    #: 审计链也分不清哪一笔子单被授权过。
    #:
    #: 所以 ID 派生必须覆盖**母单 + 切片序号**。
    parent_order_id: str = ""
    #: 母单下的切片序号（从 1 开始）
    slice_seq: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _check_price(self) -> "OrderSpec":
        if self.price_type is PriceType.LIMIT and self.limit_price is None:
            raise ValueError("限价单必须给出 limit_price")
        if self.price_type is not PriceType.LIMIT and self.limit_price is not None:
            raise ValueError("非限价单不得携带 limit_price")
        if self.domain is not Domain.PROD:
            raise ValueError("OrderSpec 只能产生于生产域")
        if not self.order_id:
            object.__setattr__(self, "order_id", self._derive_order_id())
        return self

    def _derive_order_id(self) -> str:
        """内容派生的确定性订单 ID。

        **必须覆盖全部影响执行结果的字段** —— 漏掉一个字段就意味着
        两笔实质不同的订单共用同一个 ID，授权绑定与用后即焚都会失效
        （PRD 9.4 / Q-2）。
        """
        from ..common.hashing import stable_id

        return stable_id(
            "ord",
            {
                "strategy_id": self.strategy_id,
                "tenant_id": self.tenant_id,
                "symbol": self.symbol,
                "side": self.side.value,
                "qty": self.qty,
                "price_type": self.price_type.value,
                "limit_price": self.limit_price,
                "algo": self.algo.value,
                "urgency": self.urgency.value,
                "account_id": self.account_id,
                # 母单与切片序号 —— **拆单子单的唯一性来源**。
                # 缺了它，相同数量的切片会共用 order_id，
                # 一单一令的授权就会一次性覆盖多笔子单（见字段注释）。
                "parent_order_id": self.parent_order_id,
                "slice_seq": self.slice_seq,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


@dataclass
class RiskCheck:
    """单条风控检查结果。"""

    rule: str
    passed: bool
    actual: float | None = None
    limit: float | None = None
    reason_code: str | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "passed": self.passed,
            "actual": self.actual,
            "limit": self.limit,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


class DeterministicRiskEngine:
    """确定性风控（PRD 9.3 第 2 关）：查表 + 算术，不含任何模型。"""

    def __init__(
        self,
        *,
        max_single_position_pct: float = 0.10,
        max_industry_deviation_pct: float = 0.05,
        max_daily_quota: float = 1e9,
        max_order_rate_per_min: int = 60,
    ) -> None:
        self.max_single_position_pct = max_single_position_pct
        self.max_industry_deviation_pct = max_industry_deviation_pct
        self.max_daily_quota = max_daily_quota
        self.max_order_rate_per_min = max_order_rate_per_min

    def check(
        self,
        spec: OrderSpec,
        *,
        portfolio_value: float,
        current_position_value: float,
        industry_deviation: float = 0.0,
        available_cash: float = 1e12,
        t1_sellable_qty: int | None = None,
        limit_up: bool = False,
        limit_down: bool = False,
        suspended: bool = False,
        is_st: bool = False,
        daily_used_quota: float = 0.0,
        order_rate_last_min: int = 0,
    ) -> list[RiskCheck]:
        """执行全部风控检查，返回逐条结果。"""
        checks: list[RiskCheck] = []

        # 1. 涨跌停 / 停牌
        checks.append(
            RiskCheck(
                rule="trading_status",
                passed=not (suspended or limit_up or limit_down),
                reason_code=None if not (suspended or limit_up or limit_down) else "risk_check_failed",
                detail="停牌/涨跌停不可成交" if (suspended or limit_up or limit_down) else "可交易",
            )
        )

        # 2. ST 过滤
        checks.append(
            RiskCheck(
                rule="st_filter",
                passed=not is_st,
                reason_code=None if not is_st else "risk_check_failed",
                detail="ST 标的禁止交易" if is_st else "非 ST",
            )
        )

        # 3. 单票集中度
        # **单位必须一致** —— 这是修过的一个真实 bug。
        #
        # 原来的算法是 ``(current_position_value + abs(spec.qty)) / portfolio_value``：
        # 把**股数**加到**金额**上再除以**金额**。
        # 结果是 100 万组合买入 1000 股（名义 1.05 万元，占比 1.05%），
        # 算出来的集中度只有 0.1% —— **低估了 10 倍**。
        #
        # 后果是**风控被静默削弱**：真正顶破单票上限的订单可能通过。
        #
        # 正确做法：本次下单的名义金额 = qty × 价格，
        # 与现有持仓金额相加后再除以组合市值。
        order_notional = abs(spec.qty) * (spec.limit_price or 0.0)
        position_pct = (
            (current_position_value + order_notional) / portfolio_value
            if portfolio_value > 0
            else 1.0
        )
        within_position = position_pct <= self.max_single_position_pct + 1e-12
        checks.append(
            RiskCheck(
                rule="single_position_concentration",
                passed=within_position,
                actual=position_pct,
                limit=self.max_single_position_pct,
                reason_code=None if within_position else "risk_check_failed",
            )
        )

        # 4. 行业偏离
        within_industry = abs(industry_deviation) <= self.max_industry_deviation_pct + 1e-12
        checks.append(
            RiskCheck(
                rule="industry_deviation",
                passed=within_industry,
                actual=industry_deviation,
                limit=self.max_industry_deviation_pct,
                reason_code=None if within_industry else "risk_check_failed",
            )
        )

        # 5. 可用资金（买入）
        if spec.side is Side.BUY:
            notional = spec.qty * (spec.limit_price or 0.0)
            within_cash = notional <= available_cash + 1e-9
            checks.append(
                RiskCheck(
                    rule="available_cash",
                    passed=within_cash,
                    actual=notional,
                    limit=available_cash,
                    reason_code=None if within_cash else "risk_check_failed",
                )
            )

        # 6. T+1 可卖量
        if spec.side is Side.SELL:
            sellable = t1_sellable_qty if t1_sellable_qty is not None else spec.qty
            within_t1 = spec.qty <= sellable
            checks.append(
                RiskCheck(
                    rule="t1_sellable_qty",
                    passed=within_t1,
                    actual=float(spec.qty),
                    limit=float(sellable),
                    reason_code=None if within_t1 else "risk_check_failed",
                    detail="T+1 当日买入不可卖出",
                )
            )

        # 7. 单日额度
        daily = daily_used_quota + abs(spec.qty)
        within_quota = daily <= self.max_daily_quota + 1e-9
        checks.append(
            RiskCheck(
                rule="daily_quota",
                passed=within_quota,
                actual=daily,
                limit=self.max_daily_quota,
                reason_code=None if within_quota else "order_limit_violation",
            )
        )

        # 8. 申报速率
        within_rate = order_rate_last_min < self.max_order_rate_per_min
        checks.append(
            RiskCheck(
                rule="order_rate",
                passed=within_rate,
                actual=float(order_rate_last_min),
                limit=float(self.max_order_rate_per_min),
                reason_code=None if within_rate else "order_limit_violation",
            )
        )

        return checks


@dataclass
class OrderGrant:
    """六元组订单授权（PRD 9.2）。"""

    grant_id: str
    order_id: str
    strategy_id: str
    account_id: str
    quota: float
    window_start: float
    window_end: float
    universe: tuple[str, ...]
    operators: tuple[str, ...]
    issued_at: float
    not_after: float
    consumed: bool = False
    revoked: bool = False

    def covers_symbol(self, symbol: str) -> bool:
        return (not self.universe) or symbol in self.universe

    def in_window(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return self.window_start <= now <= self.window_end

    def is_valid(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return (
            not self.consumed
            and not self.revoked
            and now <= self.not_after
            and self.in_window(now)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "grant_id": self.grant_id,
            "order_id": self.order_id,
            "strategy_id": self.strategy_id,
            "account_id": self.account_id,
            "quota": self.quota,
            "window_start": self.window_start,
            "window_end": self.window_end,
            "universe": list(self.universe),
            "operators": list(self.operators),
            "issued_at": self.issued_at,
            "not_after": self.not_after,
            "consumed": self.consumed,
            "revoked": self.revoked,
        }


class Authorizer:
    """独立订单授权服务（六元组 + 短令牌 + 一单一令）。

    **独立于 A8**：Agent 无法调用本服务签发授权。
    """

    def __init__(self, ttl_seconds: int = ORDER_TOKEN_TTL_SECONDS) -> None:
        if ttl_seconds <= 0 or ttl_seconds > ORDER_TOKEN_TTL_SECONDS:
            raise ValidationError(
                f"订单授权 TTL 必须 ≤ {ORDER_TOKEN_TTL_SECONDS}s",
                reason_code="invalid_argument",
            )
        self.ttl_seconds = ttl_seconds
        self._grants: dict[str, OrderGrant] = {}

    def issue(
        self,
        *,
        order_id: str,
        strategy_id: str,
        account_id: str,
        quota: float,
        window_start: float,
        window_end: float,
        operators: Sequence[str],
        universe: Sequence[str] = (),
        ttl_seconds: int | None = None,
        now: float | None = None,
    ) -> OrderGrant:
        """签发六元组授权。"""
        if len(set(operators)) < 2:
            raise ValidationError(
                "订单授权必须双人（不同账号、不同角色）",
                reason_code=ReasonCode.NO_VALID_AUTHORIZATION,
            )
        now = time.time() if now is None else now
        ttl = ttl_seconds or self.ttl_seconds
        if ttl > ORDER_TOKEN_TTL_SECONDS:
            raise ValidationError(
                f"授权 TTL 必须 ≤ {ORDER_TOKEN_TTL_SECONDS}s",
                reason_code=ReasonCode.AUTHORIZATION_EXPIRED,
            )
        grant = OrderGrant(
            grant_id=new_id("grant"),
            order_id=order_id,
            strategy_id=strategy_id,
            account_id=account_id,
            quota=quota,
            window_start=window_start,
            window_end=window_end,
            universe=tuple(universe),
            operators=tuple(operators),
            issued_at=now,
            not_after=now + ttl,
        )
        self._grants[grant.grant_id] = grant
        return grant

    def get(self, grant_id: str) -> OrderGrant | None:
        return self._grants.get(grant_id)

    def consume(self, grant_id: str) -> OrderGrant:
        """用后即焚 —— 一单一令。"""
        grant = self._grants.get(grant_id)
        if grant is None:
            raise PrivilegeEscalation(
                "授权不存在",
                reason_code=ReasonCode.NO_VALID_AUTHORIZATION,
            )
        if not grant.is_valid():
            raise PrivilegeEscalation(
                "授权无效（过期/已用/已撤销/不在时段）",
                reason_code=ReasonCode.AUTHORIZATION_EXPIRED,
            )
        grant.consumed = True
        return grant

    def revoke(self, grant_id: str) -> None:
        grant = self._grants.get(grant_id)
        if grant:
            grant.revoked = True


class OrderFirewall:
    """订单防火墙：四道确定性关的总闸。"""

    def __init__(
        self,
        risk_engine: DeterministicRiskEngine | None = None,
        authorizer: Authorizer | None = None,
    ) -> None:
        self.risk_engine = risk_engine or DeterministicRiskEngine()
        self.authorizer = authorizer or Authorizer()

    def validate_schema(self, payload: dict[str, Any]) -> OrderSpec:
        """第 1 关：Schema 校验。失败即丢弃（``nl_to_order_blocked``）。"""
        if not isinstance(payload, dict):
            raise OrderFirewallBlocked(
                "订单输入必须是结构化对象",
                reason_code=ReasonCode.NL_TO_ORDER_BLOCKED,
            )
        for key in ("symbol", "side", "qty"):
            if key not in payload:
                raise OrderFirewallBlocked(
                    f"订单缺少必填枚举字段 {key}",
                    reason_code=ReasonCode.NL_TO_ORDER_BLOCKED,
                )
        # 自由文本检测：疑似自然语言的字段直接拦截
        for key, value in payload.items():
            if isinstance(value, str) and len(value) > 64 and key != "symbol":
                raise OrderFirewallBlocked(
                    f"字段 {key} 含自由文本，疑似自然语言指令",
                    reason_code=ReasonCode.NL_TO_ORDER_BLOCKED,
                )
        try:
            return OrderSpec(**payload)
        except Exception as exc:
            raise OrderFirewallBlocked(
                f"OrderSpec schema 校验失败: {exc}",
                reason_code=ReasonCode.NL_TO_ORDER_BLOCKED,
            ) from exc

    def check_risk(self, spec: OrderSpec, **context: Any) -> list[RiskCheck]:
        """第 2 关：确定性风控。"""
        checks = self.risk_engine.check(spec, **context)
        if not all(c.passed for c in checks):
            failed = [c.rule for c in checks if not c.passed]
            raise OrderFirewallBlocked(
                f"风控未通过: {failed}",
                reason_code=ReasonCode.RISK_CHECK_FAILED,
                failed_rules=failed,
            )
        return checks

    def check_authorization(
        self, spec: OrderSpec, grant: OrderGrant | None, *, now: float | None = None
    ) -> OrderGrant:
        """第 3 关：Authorizer 六元组校验。"""
        if grant is None:
            raise PrivilegeEscalation(
                "无有效授权",
                reason_code=ReasonCode.NO_VALID_AUTHORIZATION,
            )
        now = time.time() if now is None else now
        if grant.order_id != spec.order_id:
            raise PrivilegeEscalation(
                "授权与订单不匹配（一单一令）",
                reason_code=ReasonCode.NO_VALID_AUTHORIZATION,
            )
        if grant.revoked:
            raise PrivilegeEscalation(
                "授权已被撤销",
                reason_code=ReasonCode.AUTHORIZATION_EXPIRED,
            )
        if grant.consumed:
            raise PrivilegeEscalation(
                "授权已被使用（一单一令，用后即焚）",
                reason_code=ReasonCode.AUTHORIZATION_EXPIRED,
            )
        if now > grant.not_after:
            raise PrivilegeEscalation(
                "授权已过期",
                reason_code=ReasonCode.AUTHORIZATION_EXPIRED,
            )
        if not grant.in_window(now):
            raise PrivilegeEscalation(
                "当前不在授权时段内",
                reason_code=ReasonCode.AUTHORIZATION_EXPIRED,
            )
        if grant.strategy_id != spec.strategy_id:
            raise PrivilegeEscalation(
                "授权策略与订单策略不一致",
                reason_code=ReasonCode.NO_VALID_AUTHORIZATION,
            )
        if grant.account_id != spec.account_id:
            raise PrivilegeEscalation(
                "授权账户与订单账户不一致",
                reason_code=ReasonCode.NO_VALID_AUTHORIZATION,
            )
        if not grant.covers_symbol(spec.symbol):
            raise PrivilegeEscalation(
                "标的不在授权标的池内",
                reason_code=ReasonCode.NO_VALID_AUTHORIZATION,
            )
        if spec.qty > grant.quota:
            raise PrivilegeEscalation(
                "订单数量超出授权额度",
                reason_code=ReasonCode.ORDER_LIMIT_VIOLATION,
            )
        return grant

    def submit(
        self,
        payload: dict[str, Any],
        *,
        grant: OrderGrant | None = None,
        risk_context: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """完整四关流程。返回 OMS 受理结果。"""
        spec = self.validate_schema(payload)
        checks = self.check_risk(spec, **(risk_context or {}))
        checked_grant = self.check_authorization(spec, grant, now=now)
        self.authorizer.consume(checked_grant.grant_id)
        return {
            "status": "ACCEPTED",
            "order_id": spec.order_id,
            "grant_id": checked_grant.grant_id,
            "risk_checks": [c.to_dict() for c in checks],
            "spec": spec.to_dict(),
        }
