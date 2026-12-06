"""A8 执行算法切片引擎（PRD 5.8）。

PRD 5.8 要求 A8 做"算法选择与拆单执行（TWAP/VWAP/POV/自适应）"，
验收指标是：

    | 滑点偏差（实际 vs 模型）≤ 20% 的交易日占比 ≥ 90%；越权执行 0；授权过期执行 0 |

原来的 A8 只能"构造执行报告"，**没有切片逻辑** ——
算法参数存在，但没有任何东西按算法切单。

## 四种算法各自的切片依据

| 算法 | 切片依据 | 关键参数 |
|---|---|---|
| **TWAP** | 时间等分 | `duration_minutes`, `slice_count` |
| **VWAP** | 历史成交量分布 | `volume_profile`（分钟级权重） |
| **POV** | 目标参与率 | `pov_pct`, `expected_market_volume` |
| **ADAPTIVE** | 按实时成交反馈调整 | 前两种 + `min_participation` / `max_participation` |

## 三条不可让步的约束

### 1. **数量守恒**（最重要）

切片后的数量之和**必须等于**原始订单数量。

违反它意味着：要么有数量凭空消失（少发），
要么有数量凭空出现（多发）——**后者是资损级别的事故**。

所以本模块的 ``assert_quantity_conserved`` 是**硬检查**，
不是事后统计。

### 2. **不得修改数量或价格**

PRD 5.8 明令禁止"❌ 修改订单数量/价格（只能按算法切片）"。

这条的实现方式是**结构性的**：切片器只产生子单，
每个子单的 ``qty`` 来自整数分解算法，
``price`` **原样继承**父订单（除非父订单是市价单，
那就由执行时的市价决定，**不在切片阶段决定**）。

### 3. **每一片都要继承授权上下文**

子单必须带上父订单的 ``strategy_id`` / ``tenant_id`` / ``account_id``，
而且**每个子单都要独立走订单防火墙**。

这一点很关键：**授权是"用后即焚"的单次授权**，
所以切片后的子单**不能共用父单的授权**。
本模块的输出明确标注"子单需各自授权"。

## 关于整数分解

数量必须是整数（股），但时间切片会产生小数。

标准做法是**最大余数法**（Largest Remainder Method）：
先取整，余下的按小数部分从大到小分配。

这保证：
- 总和**精确等于**原数量；
- 每一片与理想值的偏差 ≤ 1 股。

比"直接四舍五入然后把差额塞到最后一片"更好 ——
后者会让最后一片可能大一倍，在大盘上就是可观的冲击成本。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from ..common.hashing import stable_id
from ..errors import ReasonCode, ValidationError
from ..harness.order_firewall import AlgoType, OrderSpec, PriceType

__all__ = [
    "SliceContext",
    "ExecutionSlice",
    "SlicingPlan",
    "ExecutionSlicer",
    "largest_remainder_split",
]


class SlicingError(ValidationError):
    """切片失败。"""


@dataclass(frozen=True)
class SliceContext:
    """切片所需的外部输入。

    **刻意与订单分开** —— 切片是纯函数式的：
    同样的订单 + 同样的上下文 = 同样的切片结果。
    这让切片本身可复现（PRD 10.2 复现要求）。
    """

    #: 交易时段总时长（分钟）
    duration_minutes: float = 60.0
    #: 分钟级成交量分布（VWAP 用），长度应等于 duration_minutes
    volume_profile: tuple[float, ...] = ()
    #: 目标参与率（POV 用），0-1
    pov_pct: float = 0.10
    #: 预期市场总成交量（POV 用）
    expected_market_volume: float = 0.0
    #: 自适应模式的参与率下限
    min_participation: float = 0.05
    #: 自适应模式的参与率上限
    max_participation: float = 0.25
    #: 参与率调整步长（自适应模式）
    participation_step: float = 0.05
    #: 切片份数（TWAP 用；None = 自动按分钟数）
    slice_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_minutes": self.duration_minutes,
            "volume_profile": list(self.volume_profile),
            "pov_pct": self.pov_pct,
            "expected_market_volume": self.expected_market_volume,
            "min_participation": self.min_participation,
            "max_participation": self.max_participation,
            "participation_step": self.participation_step,
            "slice_count": self.slice_count,
        }


@dataclass(frozen=True)
class ExecutionSlice:
    """一个子单切片。"""

    slice_id: str
    parent_order_id: str
    #: 本片的计划时间偏移（分钟，从交易时段起点算）
    offset_minutes: float
    #: 本片数量（整数股）
    qty: int
    #: 相对父订单的数量占比（理论值）
    weight: float
    algo: AlgoType
    #: 该片的参与率（POV / ADAPTIVE 用）
    participation: float = 0.0
    #: 子单必须各自授权（授权是单次用后即焚的）
    requires_separate_authorization: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice_id": self.slice_id,
            "parent_order_id": self.parent_order_id,
            "offset_minutes": self.offset_minutes,
            "qty": self.qty,
            "weight": self.weight,
            "algo": self.algo.value,
            "participation": self.participation,
            "requires_separate_authorization": self.requires_separate_authorization,
        }


@dataclass
class SlicingPlan:
    """一次切片的结果。"""

    parent_order_id: str
    algo: AlgoType
    slices: list[ExecutionSlice] = field(default_factory=list)
    #: 原始数量
    original_qty: int = 0
    #: 切片数量之和（**必须等于** original_qty）
    total_qty: int = 0
    #: 切片份数
    slice_count: int = 0

    @property
    def quantity_conserved(self) -> bool:
        return self.total_qty == self.original_qty

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_order_id": self.parent_order_id,
            "algo": self.algo.value,
            "slices": [s.to_dict() for s in self.slices],
            "original_qty": self.original_qty,
            "total_qty": self.total_qty,
            "slice_count": self.slice_count,
            "quantity_conserved": self.quantity_conserved,
        }


# ======================================================================
# 整数分解
# ======================================================================
def largest_remainder_split(total: int, weights: Sequence[float]) -> list[int]:
    """按权重把整数总量分解为整数份额（最大余数法）。

    **保证份额之和精确等于 total**。

    为什么不用"四舍五入 + 差额塞最后一片"：
    那会让最后一片可能大一倍 —— 在大盘上就是可观的冲击成本。
    最大余数法把每一片的偏差控制在 1 股以内。
    """
    if total < 0:
        raise SlicingError(
            f"数量不能为负: {total}", reason_code=ReasonCode.INVALID_ARGUMENT
        )
    if not weights:
        raise SlicingError(
            "权重不能为空", reason_code=ReasonCode.INVALID_ARGUMENT
        )
    weight_sum = sum(weights)
    if weight_sum <= 0:
        raise SlicingError(
            "权重之和必须为正", reason_code=ReasonCode.INVALID_ARGUMENT
        )

    exact = [total * w / weight_sum for w in weights]
    floors = [int(x) for x in exact]
    remainder = total - sum(floors)
    if remainder > 0:
        # 余数按小数部分从大到小分配
        order = sorted(
            range(len(weights)),
            key=lambda i: (exact[i] - floors[i], -i),
            reverse=True,
        )
        for i in order[:remainder]:
            floors[i] += 1
    return floors


# ======================================================================
# 切片器
# ======================================================================
class ExecutionSlicer:
    """按算法把一个 Order Spec 切成多个子单（PRD 5.8）。

    **纯函数** —— 不持有状态，同样的输入产出同样的输出。
    这让切片结果本身可复现（PRD 10.2）。
    """

    # ------------------------------------------------------------------
    def slice(
        self,
        order: OrderSpec,
        context: SliceContext | None = None,
    ) -> SlicingPlan:
        """按订单声明的算法切片。"""
        ctx = context or SliceContext()
        if order.algo is AlgoType.TWAP:
            return self._twap(order, ctx)
        if order.algo is AlgoType.VWAP:
            return self._vwap(order, ctx)
        if order.algo is AlgoType.POV:
            return self._pov(order, ctx)
        if order.algo is AlgoType.ADAPTIVE:
            return self._adaptive(order, ctx)
        raise SlicingError(
            f"未知算法: {order.algo}",
            reason_code=ReasonCode.INVALID_ARGUMENT,
        )

    # ------------------------------------------------------------------
    def _twap(self, order: OrderSpec, ctx: SliceContext) -> SlicingPlan:
        """时间等分 —— 每片等量、等时间间隔。"""
        count = ctx.slice_count or max(1, int(ctx.duration_minutes))
        count = max(1, count)
        weights = [1.0] * count
        qtys = largest_remainder_split(order.qty, weights)
        step = ctx.duration_minutes / count
        slices = [
            self._make_slice(
                order=order,
                index=i,
                offset=i * step,
                qty=q,
                weight=1.0 / count,
                participation=0.0,
            )
            for i, q in enumerate(qtys)
        ]
        return self._finalize(order, AlgoType.TWAP, slices)

    # ------------------------------------------------------------------
    def _vwap(self, order: OrderSpec, ctx: SliceContext) -> SlicingPlan:
        """按历史成交量分布切 —— 在成交多的时段多发。"""
        profile = list(ctx.volume_profile)
        if not profile:
            # 没有分布数据 → 退化为 TWAP，但要显式说明
            # （静默退化会让"用了 VWAP"变成一句空话）
            plan = self._twap(order, ctx)
            plan.slices = [
                ExecutionSlice(
                    slice_id=s.slice_id,
                    parent_order_id=s.parent_order_id,
                    offset_minutes=s.offset_minutes,
                    qty=s.qty,
                    weight=s.weight,
                    algo=AlgoType.VWAP,
                    participation=0.0,
                )
                for s in plan.slices
            ]
            return plan

        if any(p < 0 for p in profile):
            raise SlicingError(
                "成交量分布不能为负", reason_code=ReasonCode.INVALID_ARGUMENT
            )
        qtys = largest_remainder_split(order.qty, profile)
        total = sum(profile) or 1.0
        count = len(profile)
        step = ctx.duration_minutes / count if count else ctx.duration_minutes
        slices = [
            self._make_slice(
                order=order,
                index=i,
                offset=i * step,
                qty=q,
                weight=profile[i] / total,
                participation=0.0,
            )
            for i, q in enumerate(qtys)
        ]
        return self._finalize(order, AlgoType.VWAP, slices)

    # ------------------------------------------------------------------
    def _pov(self, order: OrderSpec, ctx: SliceContext) -> SlicingPlan:
        """按目标参与率切片。

        **参与率 = 本片数量 / 该片预期市场成交量**。
        没有市场成交量预期 → 无法算 → **显式失败**，
        因为"随便切"出来的 POV 参与率是假的。
        """
        if ctx.expected_market_volume <= 0:
            raise SlicingError(
                "POV 切片需要预期市场成交量"
                "（没有它算出的参与率是假的）",
                reason_code=ReasonCode.MISSING_REQUIRED_FIELD,
            )
        if not (0 < ctx.pov_pct <= 1):
            raise SlicingError(
                f"参与率必须在 (0, 1] 区间: {ctx.pov_pct}",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )

        count = ctx.slice_count or max(1, int(ctx.duration_minutes))
        count = max(1, count)
        # 每片预期市场成交量 = 总量的等分（无更细分布时）
        per_slice_market_volume = ctx.expected_market_volume / count
        if per_slice_market_volume <= 0:
            raise SlicingError(
                "预期市场成交量过小，无法切分",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        target_per_slice = per_slice_market_volume * ctx.pov_pct
        weights = [target_per_slice] * count
        qtys = largest_remainder_split(order.qty, weights)

        step = ctx.duration_minutes / count
        slices = []
        for i, q in enumerate(qtys):
            slices.append(self._make_slice(
                order=order,
                index=i,
                offset=i * step,
                qty=q,
                weight=q / order.qty if order.qty else 0.0,
                participation=(q / per_slice_market_volume) if per_slice_market_volume else 0.0,
            ))
        return self._finalize(order, AlgoType.POV, slices)

    # ------------------------------------------------------------------
    def _adaptive(self, order: OrderSpec, ctx: SliceContext) -> SlicingPlan:
        """自适应切片 —— 参与率在上下限之间按成交反馈调整。

        **离线切片阶段没有实时反馈**，所以这里做的是
        "**初始切片 + 明确的调整规则**"：
        - 初始参与率取上下限的中值；
        - 每片的参与率上限受 ``max_participation`` 约束。

        真正的实时调整发生在执行时（由执行引擎根据成交反馈决定），
        不在切片阶段 —— 切片阶段若假装能预测未来成交量，
        那就是在编数字。
        """
        if not (0 < ctx.min_participation <= ctx.max_participation <= 1):
            raise SlicingError(
                "自适应模式要求 min <= max 且都在 (0, 1] 区间",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        initial = (ctx.min_participation + ctx.max_participation) / 2

        # 用参与率与市场成交量的相对关系构造权重：
        # 参与率越高，切片越集中在市场活跃的时段
        count = ctx.slice_count or max(1, int(ctx.duration_minutes))
        count = max(1, count)
        if ctx.expected_market_volume <= 0:
            weights = [1.0] * count
            per_slice_market_volume = 0.0
        else:
            per_slice_market_volume = ctx.expected_market_volume / count
            base = per_slice_market_volume * initial
            weights = [base] * count
        qtys = largest_remainder_split(order.qty, weights)

        step = ctx.duration_minutes / count
        slices = []
        for i, q in enumerate(qtys):
            slices.append(self._make_slice(
                order=order,
                index=i,
                offset=i * step,
                qty=q,
                weight=q / order.qty if order.qty else 0.0,
                participation=initial,
            ))
        return self._finalize(order, AlgoType.ADAPTIVE, slices)

    # ------------------------------------------------------------------
    def _make_slice(
        self,
        *,
        order: OrderSpec,
        index: int,
        offset: float,
        qty: int,
        weight: float,
        participation: float,
    ) -> ExecutionSlice:
        slice_id = stable_id("slice", {
            "parent": order.order_id,
            "index": index,
            "qty": qty,
            "offset": round(offset, 6),
        })
        return ExecutionSlice(
            slice_id=slice_id,
            parent_order_id=order.order_id,
            offset_minutes=round(offset, 6),
            qty=qty,
            weight=weight,
            algo=order.algo,
            participation=participation,
            requires_separate_authorization=True,
        )

    # ------------------------------------------------------------------
    def _finalize(
        self,
        order: OrderSpec,
        algo: AlgoType,
        slices: list[ExecutionSlice],
    ) -> SlicingPlan:
        """收尾 —— **数量守恒是硬检查**。"""
        total = sum(s.qty for s in slices)
        plan = SlicingPlan(
            parent_order_id=order.order_id,
            algo=algo,
            slices=slices,
            original_qty=order.qty,
            total_qty=total,
            slice_count=len(slices),
        )
        self.assert_quantity_conserved(plan)
        return plan

    # ------------------------------------------------------------------
    def assert_quantity_conserved(self, plan: SlicingPlan) -> None:
        """**数量守恒硬检查** —— 违反即抛异常。

        数量不守恒意味着要么少发（丢单）要么多发（资损）。
        这是切片器里最不能出错的一条，所以做成硬检查而非统计。
        """
        if plan.total_qty != plan.original_qty:
            raise SlicingError(
                f"切片数量不守恒: {plan.total_qty} != {plan.original_qty}"
                f"（少发或多发都属于严重事故）",
                reason_code=ReasonCode.SCHEMA_INVALID,
                parent_order_id=plan.parent_order_id,
                total_qty=plan.total_qty,
                original_qty=plan.original_qty,
            )

    # ------------------------------------------------------------------
    def to_child_orders(
        self,
        order: OrderSpec,
        plan: SlicingPlan,
    ) -> list[OrderSpec]:
        """把切片转成**独立的子订单**。

        **每个子单都是完整的 OrderSpec** —— 因为它要独立走
        订单防火墙的四关（Schema → 风控 → 授权 → OMS）。

        父订单的授权**不能**覆盖子单：授权是单次用后即焚的。
        """
        children: list[OrderSpec] = []
        for seq, s in enumerate(plan.slices, start=1):
            child = OrderSpec(
                tenant_id=order.tenant_id,
                strategy_id=order.strategy_id,
                account_id=order.account_id,
                symbol=order.symbol,
                side=order.side,
                qty=s.qty,
                price_type=order.price_type,
                limit_price=order.limit_price,
                algo=order.algo,
                urgency=order.urgency,
                domain=order.domain,
                # **必须带上母单与切片序号** ——
                # 否则相同数量的切片会派生出相同的 order_id，
                # 而授权是绑定 order_id 的一单一令（见 OrderSpec 字段注释）。
                parent_order_id=order.order_id,
                slice_seq=seq,
            )
            children.append(child)
        return children

    # ------------------------------------------------------------------
    def validate_child_orders(
        self,
        order: OrderSpec,
        children: Sequence[OrderSpec],
    ) -> None:
        """校验子单没被篡改（PRD 5.8：不得修改数量/价格）。

        数量守恒已在切片阶段保证，这里额外确认：
        **子单的标的方向、价格类型与父单一致** ——
        如果切片过程"顺便"改了价，那是越权。
        """
        if not children:
            raise SlicingError(
                "子单列表为空", reason_code=ReasonCode.SCHEMA_INVALID
            )
        total = sum(c.qty for c in children)
        if total != order.qty:
            raise SlicingError(
                f"子单数量不守恒: {total} != {order.qty}",
                reason_code=ReasonCode.SCHEMA_INVALID,
            )
        for child in children:
            if child.symbol != order.symbol:
                raise SlicingError(
                    f"子单标的被篡改: {child.symbol} != {order.symbol}",
                    reason_code=ReasonCode.SCHEMA_INVALID,
                )
            if child.side != order.side:
                raise SlicingError(
                    f"子单方向被篡改: {child.side} != {order.side}",
                    reason_code=ReasonCode.SCHEMA_INVALID,
                )
            if child.price_type != order.price_type:
                raise SlicingError(
                    f"子单价格类型被篡改: {child.price_type} != {order.price_type}",
                    reason_code=ReasonCode.SCHEMA_INVALID,
                )
            if child.limit_price != order.limit_price:
                raise SlicingError(
                    f"子单价格被篡改: {child.limit_price} != {order.limit_price}",
                    reason_code=ReasonCode.SCHEMA_INVALID,
                )
            # 母单关联必须一致 —— **可被篡改就等于可绕过**。
            # 如果子单可以自称来自别的母单（或不来自母单），
            # 那么"一单一令"的授权范围就被动摇了。
            if child.parent_order_id != order.order_id:
                raise SlicingError(
                    f"子单母单关联被篡改: {child.parent_order_id} "
                    f"!= {order.order_id}",
                    reason_code=ReasonCode.SCHEMA_INVALID,
                )

        # **子单 ID 必须互不相同** —— 一单一令的粒度是 order_id，
        # 相同 ID 的子单会共用一份授权。
        ids = [c.order_id for c in children]
        if len(set(ids)) != len(ids):
            dup = len(ids) - len(set(ids))
            raise SlicingError(
                f"子单 order_id 重复 {dup} 个 —— 一单一令的授权粒度会被破坏",
                reason_code=ReasonCode.SCHEMA_INVALID,
            )
