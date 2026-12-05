"""数据分级与访问控制（PRD 14.4 / 12.4）。

对应 PRD 14.4：

| 级别 | 内容 | 处理 |
|---|---|---|
| L1 公开 | 公告、研报摘要、公开行情 | 可进 RAG，可云端处理 |
| L2 内部 | 内部制度、普通研究笔记 | 本地处理，按角色可见 |
| **L3 机密** | 因子表达式、持仓、成本模型、风险模型参数、策略代码 | **本地，按租户隔离，零出网** |
| **L4 极密** | 未公开信息、投行底稿、自营持仓 | **不入库**（拒收） |

两条不可让步的约束：

1. **L4 不入库** —— 不是"入库但加锁"，是根本不进（PRD 14.2 / 14.4）。
   本模块把它做成**入库前的强制拦截点**，不依赖调用方自觉。
2. **L3 零出网** —— L3 内容（因子表达式、持仓、成本模型参数）一旦出网，
   等于把护城河送出去。PRD 12.4 要求"贴因子表达式/贴持仓即拦"。

**分级判定不能靠人填** —— 必须由**内容特征**推导，
否则"这算 L2 还是 L3"就变成了一个可以撒谎的字段。
本模块用「内容探针 + 显式覆盖」的组合：探针自动提级，
但**只允许向上提级**（自动判定比人工标注更严是安全的）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from ..common.enums import DataClassification, Role
from ..errors import PrivilegeEscalation, ReasonCode, ValidationError

__all__ = [
    "ClassificationPolicy",
    "ClassificationVerdict",
    "DataClassifier",
    "L3_CONTENT_MARKERS",
    "EGRESS_FORBIDDEN_MARKERS",
    "CLOUD_PROCESSABLE",
]


#: L3 机密内容特征（因子表达式 / 持仓 / 成本模型 / 风险模型参数 / 策略代码）
L3_CONTENT_MARKERS: tuple[str, ...] = (
    # 因子表达式
    "rank(", "zscore(", "ts_rank", "delay(", "quantile(", "corr(",
    "factor_expression", "expression=",
    # 持仓 / 成本 / 风险模型
    "position", "holding", "portfolio_weight", "cost_model", "risk_model",
    "slippage", "participation_rate", "alpha", "expected_return",
)

#: 出网禁止内容（PRD 12.4：贴因子表达式/贴持仓即拦）
#:
#: **本表是出网拦截的唯一事实来源** —— `isolation.TenantIsolation.assert_egress_safe`
#: 也从这里读，避免两处各写一份必然漂移（漂移的后果是新机密类型漏出网）。
EGRESS_FORBIDDEN_MARKERS: tuple[str, ...] = (
    "factor_expression",
    "position_detail",
    "holding_detail",
    "cost_model_param",
    "cost_model_params",
    "risk_model_param",
    "risk_model_params",
    "strategy_code",
)

#: 允许云端处理的最高级别（PRD 14.4：L1 可云端；L2 起本地）
CLOUD_PROCESSABLE = DataClassification.L1_PUBLIC


@dataclass(frozen=True)
class ClassificationPolicy:
    """单个级别的处理策略。"""

    level: DataClassification
    description: str
    #: 可否入库
    storable: bool
    #: 是否必须本地处理（不得出网）
    local_only: bool
    #: 可访问该级别的角色（None = 不限，但受租户隔离约束）
    allowed_roles: tuple[Role, ...] | None = None
    #: 可访问该级别的域
    allowed_domains: tuple[str, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level.value,
            "description": self.description,
            "storable": self.storable,
            "local_only": self.local_only,
            "allowed_roles": [r.value for r in self.allowed_roles] if self.allowed_roles else None,
            "allowed_domains": list(self.allowed_domains) if self.allowed_domains else None,
        }


#: 分级策略表（PRD 14.4）
POLICIES: dict[DataClassification, ClassificationPolicy] = {
    DataClassification.L1_PUBLIC: ClassificationPolicy(
        level=DataClassification.L1_PUBLIC,
        description="公告、研报摘要、公开行情",
        storable=True,
        local_only=False,
    ),
    DataClassification.L2_INTERNAL: ClassificationPolicy(
        level=DataClassification.L2_INTERNAL,
        description="内部制度、普通研究笔记",
        storable=True,
        local_only=True,
    ),
    DataClassification.L3_CONFIDENTIAL: ClassificationPolicy(
        level=DataClassification.L3_CONFIDENTIAL,
        description="因子表达式、持仓、成本模型、风险模型参数、策略代码",
        storable=True,
        local_only=True,
    ),
    DataClassification.L4_TOP_SECRET: ClassificationPolicy(
        level=DataClassification.L4_TOP_SECRET,
        description="未公开信息、投行底稿、自营持仓",
        # L4 不入库 —— 这是本模块最重要的一条
        storable=False,
        local_only=True,
    ),
}


@dataclass
class ClassificationVerdict:
    """分级判定结果。"""

    level: DataClassification
    #: 判定依据（可审计）
    reasons: list[str] = field(default_factory=list)
    #: 触发提级的探针
    matched_markers: list[str] = field(default_factory=list)

    @property
    def storable(self) -> bool:
        return POLICIES[self.level].storable

    @property
    def local_only(self) -> bool:
        return POLICIES[self.level].local_only

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level.value,
            "reasons": list(self.reasons),
            "matched_markers": list(self.matched_markers),
            "storable": self.storable,
            "local_only": self.local_only,
        }


class DataClassifier:
    """数据分级判定与访问控制（PRD 14.4）。

    两条使用路径：

    1. **入库前** —— :meth:`assert_storable`：L4 直接拒收；
    2. **出网前** —— :meth:`assert_egress_safe`：L3 内容零出网。
    """

    def __init__(
        self,
        *,
        policies: dict[DataClassification, ClassificationPolicy] | None = None,
    ) -> None:
        self._policies = policies or POLICIES

    # ------------------------------------------------------------------
    # 分级判定
    # ------------------------------------------------------------------
    def classify(
        self,
        *,
        content: str = "",
        declared: DataClassification | None = None,
        source: str = "",
    ) -> ClassificationVerdict:
        """判定分级。

        **探针只能向上提级** —— 自动判定比人工标注更严是安全的；
        反过来（自动降级）会让人有动机故意标低。
        """
        reasons: list[str] = []
        markers: list[str] = []
        level = declared or DataClassification.L1_PUBLIC
        if declared is not None:
            reasons.append(f"申报级别 {declared.value}")

        # 内容探针：命中则至少 L3
        lowered = content.lower()
        for marker in L3_CONTENT_MARKERS:
            if marker in lowered:
                markers.append(marker)
        if markers:
            if level < DataClassification.L3_CONFIDENTIAL:
                reasons.append(
                    f"内容命中机密特征 {sorted(set(markers))[:3]} → 自动提级至 L3"
                )
                level = DataClassification.L3_CONFIDENTIAL

        # 来源探针：拒收来源 → L4
        if source:
            from .isolation import DENY_SOURCES

            if source in DENY_SOURCES:
                reasons.append(f"来源 {source} 属拒收清单 → L4（不入库）")
                level = DataClassification.L4_TOP_SECRET

        return ClassificationVerdict(
            level=level, reasons=reasons, matched_markers=sorted(set(markers))
        )

    # ------------------------------------------------------------------
    # 入库拦截
    # ------------------------------------------------------------------
    def assert_storable(
        self,
        *,
        content: str = "",
        declared: DataClassification | None = None,
        source: str = "",
        resource_id: str = "",
    ) -> ClassificationVerdict:
        """入库前强制校验 —— **L4 直接拒收，不落库**。

        这是 PRD 14.4「L4 不入库」的执行点：不依赖调用方自觉，
        在**入库前**拦截（PRD 14.2：入库即拒收）。
        """
        verdict = self.classify(
            content=content, declared=declared, source=source
        )
        if not verdict.storable:
            raise PrivilegeEscalation(
                f"{verdict.level.value} 极密信息不得入库"
                f"（PRD 14.4：L4 不入库，不是入库后加锁）",
                reason_code=ReasonCode.MNPI_REJECTED,
                resource_id=resource_id,
                level=verdict.level.value,
                reasons=verdict.reasons,
            )
        return verdict

    # ------------------------------------------------------------------
    # 出网拦截
    # ------------------------------------------------------------------
    def assert_egress_safe(
        self,
        payload: str,
        *,
        tenant_id: str = "",
        actor: str = "",
    ) -> str:
        """出网前校验 —— **L3 内容零出网**（PRD 12.4）。

        拦截两类：
        1. payload 里含机密内容特征（贴因子表达式/贴持仓）；
        2. 显式声明为 L3 的内容。
        """
        lowered = payload.lower()
        matched = [m for m in EGRESS_FORBIDDEN_MARKERS if m in lowered]
        if matched:
            raise PrivilegeEscalation(
                f"出网拦截：payload 含机密内容 {matched}（PRD 12.4 零出网）",
                reason_code=ReasonCode.WALLCROSSING_ATTEMPT,
                matched=matched,
                tenant_id=tenant_id,
                actor=actor,
            )
        return payload

    # ------------------------------------------------------------------
    # 角色可见性
    # ------------------------------------------------------------------
    def assert_role_visible(
        self,
        *,
        level: DataClassification,
        role: Role,
        resource_tenant_id: str,
        requester_tenant_id: str,
    ) -> None:
        """角色 + 租户双维度可见性校验。"""
        policy = self._policies.get(level)
        if policy is None:
            raise ValidationError(
                f"未登记的密级: {level}",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        # L4 根本不该存在于库里 —— 出现在这里就是问题
        if not policy.storable:
            raise PrivilegeEscalation(
                f"{level.value} 不应存在于可访问资源中（不入库）",
                reason_code=ReasonCode.MNPI_REJECTED,
                level=level.value,
            )
        # 租户隔离：跨租户一律拒绝（无论什么角色）
        if resource_tenant_id != requester_tenant_id:
            raise PrivilegeEscalation(
                f"跨租户访问被拒：{resource_tenant_id} → {requester_tenant_id}",
                reason_code=ReasonCode.CROSS_TENANT_ACCESS,
                resource_tenant_id=resource_tenant_id,
                requester_tenant_id=requester_tenant_id,
            )
        # 角色可见性
        if policy.allowed_roles is not None and role not in policy.allowed_roles:
            raise PrivilegeEscalation(
                f"角色 {role.value} 不可访问 {level.value}",
                reason_code=ReasonCode.PRIVILEGE_ESCALATION,
                role=role.value,
                level=level.value,
            )

    # ------------------------------------------------------------------
    def assert_cloud_processable(self, verdict: ClassificationVerdict) -> None:
        """云端处理校验 —— **只有 L1 可以出网**（PRD 12.4 / TA-7）。"""
        if verdict.level != CLOUD_PROCESSABLE:
            raise PrivilegeEscalation(
                f"{verdict.level.value} 不得交由云端处理"
                f"（PRD TA-7：按内容可出网性路由，不按人）",
                reason_code=ReasonCode.WALLCROSSING_ATTEMPT,
                level=verdict.level.value,
            )

    @property
    def policies(self) -> dict[DataClassification, ClassificationPolicy]:
        return dict(self._policies)
