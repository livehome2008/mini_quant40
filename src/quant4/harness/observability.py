"""可观测性指标聚合（PRD 12.5）。

对应 PRD 12.5 的五层指标：

| 层 | 指标 |
|---|---|
| Agent | 调用次数 / 成功率 / token / 延迟 / 成本 / 失败原因码 |
| 门禁 | 各门通过率、驳回原因分布、**误杀率（月度人工复核）** |
| 复现 | 每日抽检一致率、`unreproducible` 数量 |
| 权限 | 越权尝试次数（目标 0，非 0 即 P1） |
| 业务 | 见第 15 章指标体系 |

三条不可让步的原则：

1. **失败原因码必须可聚合** —— PRD 5.0 要求失败显式 ``FAILED(reason_code)``。
   如果原因码是自由字符串，这层指标就退化成了日志计数，无法做治理。
2. **不静默** —— 越权尝试非 0 即 P1，指标必须**显式越界**而不是安静地记一个数。
3. **trace 不得含策略内容** —— TA-12 选自托管的核心理由就是
   "云 SaaS 的 trace 里含策略与持仓片段，等于主动出网"。
   本模块对 span 的 ``detail`` 做**内容级检查**，防止有人把持仓塞进明细。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from ..common.enums import GateCode
from ..errors import ReasonCode
from .metrics import MetricStatus

__all__ = [
    "AgentStats",
    "GateStats",
    "ReproStats",
    "PermissionStats",
    "ObservabilityReport",
    "ObservabilityCollector",
    "SPAN_FORBIDDEN_KEYS",
]


#: span 明细中禁止出现的键（策略内容不得进 trace —— PRD 12.4 / TA-12）
SPAN_FORBIDDEN_KEYS: frozenset[str] = frozenset({
    "expression", "factor_expression", "position", "positions",
    "holding", "holdings", "order_note", "memo", "note",
    "cost_model_params", "risk_model_params", "strategy_code",
})


@dataclass
class AgentStats:
    """Agent 层指标（PRD 12.5 第 1 行）。"""

    calls: int = 0
    successes: int = 0
    failures: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    total_latency_ms: float = 0.0
    #: 失败原因码分布（**必须是 ReasonCode**，不是自由字符串）
    failure_reason_codes: dict[str, int] = field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        if self.calls == 0:
            return 0.0
        return self.successes / self.calls

    @property
    def avg_latency_ms(self) -> float:
        if self.calls == 0:
            return 0.0
        return self.total_latency_ms / self.calls

    @property
    def avg_cost(self) -> float:
        if self.calls == 0:
            return 0.0
        return self.total_cost / self.calls

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "successes": self.successes,
            "failures": self.failures,
            "success_rate": self.success_rate,
            "total_tokens": self.total_tokens,
            "total_cost": self.total_cost,
            "avg_cost": self.avg_cost,
            "avg_latency_ms": self.avg_latency_ms,
            "failure_reason_codes": dict(self.failure_reason_codes),
        }


@dataclass
class GateStats:
    """门禁层指标（PRD 12.5 第 2 行）。"""

    submitted: int = 0
    passed: int = 0
    rejected: int = 0
    #: 各门通过率
    by_gate: dict[str, dict[str, int]] = field(default_factory=dict)
    #: 驳回原因分布
    reject_reasons: dict[str, int] = field(default_factory=dict)
    #: 误杀率（月度人工复核）—— 由 appeal 模块回填
    false_kill_rate: float | None = None

    @property
    def reject_rate(self) -> float:
        """驳回率 —— 护栏区间是 60%–80%（PRD 15.4）。"""
        if self.submitted == 0:
            return 0.0
        return self.rejected / self.submitted

    def pass_rate(self, gate: GateCode | str) -> float:
        key = gate.value if isinstance(gate, GateCode) else gate
        bucket = self.by_gate.get(key)
        if not bucket or bucket.get("submitted", 0) == 0:
            return 0.0
        return bucket["passed"] / bucket["submitted"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "submitted": self.submitted,
            "passed": self.passed,
            "rejected": self.rejected,
            "reject_rate": self.reject_rate,
            "by_gate": {k: dict(v) for k, v in self.by_gate.items()},
            "reject_reasons": dict(self.reject_reasons),
            "false_kill_rate": self.false_kill_rate,
        }


@dataclass
class ReproStats:
    """复现层指标（PRD 12.5 第 3 行）。"""

    sampled: int = 0
    consistent: int = 0
    unreproducible: int = 0

    @property
    def consistency_rate(self) -> float:
        """抽检一致率 —— 护栏要求 100%（PRD 15.4 护栏 2）。"""
        if self.sampled == 0:
            return 1.0
        return self.consistent / self.sampled

    def to_dict(self) -> dict[str, Any]:
        return {
            "sampled": self.sampled,
            "consistent": self.consistent,
            "unreproducible": self.unreproducible,
            "consistency_rate": self.consistency_rate,
        }


@dataclass
class PermissionStats:
    """权限层指标（PRD 12.5 第 4 行）。

    **越权尝试次数目标为 0 —— 非 0 即 P1。**
    """

    attempts: int = 0
    blocked: int = 0
    by_reason_code: dict[str, int] = field(default_factory=dict)

    @property
    def breaches(self) -> int:
        """未被拦下的越权尝试数 —— 任何非 0 都是 P1。"""
        return self.attempts - self.blocked

    @property
    def is_clean(self) -> bool:
        return self.breaches == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempts": self.attempts,
            "blocked": self.blocked,
            "breaches": self.breaches,
            "is_clean": self.is_clean,
            "by_reason_code": dict(self.by_reason_code),
        }


@dataclass
class ObservabilityReport:
    """五层指标汇总。"""

    period: str
    agents: dict[str, AgentStats]
    gates: GateStats
    repro: ReproStats
    permissions: PermissionStats
    #: 越界告警（不静默）
    alerts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "period": self.period,
            "agents": {k: v.to_dict() for k, v in self.agents.items()},
            "gates": self.gates.to_dict(),
            "repro": self.repro.to_dict(),
            "permissions": self.permissions.to_dict(),
            "alerts": list(self.alerts),
        }


class ObservabilityCollector:
    """可观测性收集器（PRD 12.5）。

    职责：
    1. 聚合各层指标；
    2. **显式产出越界告警**（不静默）；
    3. **拒绝把策略内容塞进 span 明细**（TA-12 自托管的核心理由）。
    """

    def __init__(self) -> None:
        self._agents: dict[str, AgentStats] = {}
        self._gates = GateStats()
        self._repro = ReproStats()
        self._permissions = PermissionStats()
        self._alerts: list[str] = []

    # ------------------------------------------------------------------
    # Agent 层
    # ------------------------------------------------------------------
    def record_agent_call(
        self,
        *,
        agent_id: str,
        ok: bool,
        tokens: int = 0,
        cost: float = 0.0,
        latency_ms: float = 0.0,
        reason_code: ReasonCode | str | None = None,
    ) -> AgentStats:
        stats = self._agents.setdefault(agent_id, AgentStats())
        stats.calls += 1
        stats.total_tokens += tokens
        stats.total_cost += cost
        stats.total_latency_ms += latency_ms
        if ok:
            stats.successes += 1
        else:
            stats.failures += 1
            code = (
                reason_code.value
                if isinstance(reason_code, ReasonCode)
                else (reason_code or ReasonCode.INTERNAL_ERROR.value)
            )
            stats.failure_reason_codes[code] = (
                stats.failure_reason_codes.get(code, 0) + 1
            )
        return stats

    # ------------------------------------------------------------------
    # 门禁层
    # ------------------------------------------------------------------
    def record_gate_decision(
        self,
        *,
        gate: GateCode | str,
        passed: bool,
        reject_reason: str | None = None,
    ) -> None:
        key = gate.value if isinstance(gate, GateCode) else gate
        bucket = self._gates.by_gate.setdefault(
            key, {"submitted": 0, "passed": 0, "rejected": 0}
        )
        self._gates.submitted += 1
        bucket["submitted"] += 1
        if passed:
            self._gates.passed += 1
            bucket["passed"] += 1
        else:
            self._gates.rejected += 1
            bucket["rejected"] += 1
            if reject_reason:
                self._gates.reject_reasons[reject_reason] = (
                    self._gates.reject_reasons.get(reject_reason, 0) + 1
                )

    def set_false_kill_rate(self, rate: float) -> None:
        """回填误杀率（月度人工复核）。"""
        self._gates.false_kill_rate = rate

    # ------------------------------------------------------------------
    # 复现层
    # ------------------------------------------------------------------
    def record_repro_sample(self, *, consistent: bool, unreproducible: bool = False) -> None:
        self._repro.sampled += 1
        if consistent:
            self._repro.consistent += 1
        if unreproducible:
            self._repro.unreproducible += 1

    # ------------------------------------------------------------------
    # 权限层
    # ------------------------------------------------------------------
    def record_permission_attempt(
        self, *, blocked: bool, reason_code: ReasonCode | str | None = None
    ) -> None:
        self._permissions.attempts += 1
        if blocked:
            self._permissions.blocked += 1
        if reason_code is not None:
            code = (
                reason_code.value
                if isinstance(reason_code, ReasonCode)
                else reason_code
            )
            self._permissions.by_reason_code[code] = (
                self._permissions.by_reason_code.get(code, 0) + 1
            )

    # ------------------------------------------------------------------
    # span 安全（PRD 12.4 / TA-12）
    # ------------------------------------------------------------------
    @staticmethod
    def assert_span_detail_safe(detail: dict[str, Any]) -> dict[str, Any]:
        """校验 span 明细不含策略内容。

        **trace 里含策略与持仓片段 = 主动出网** —— 这是 TA-12 选自托管
        而不是云 SaaS 的核心理由。
        """
        offending = [
            key for key in detail
            if key.lower() in SPAN_FORBIDDEN_KEYS
        ]
        if offending:
            raise ValueError(
                f"span 明细不得含策略内容（PRD 12.4 零出网）：{offending}"
            )
        return detail

    # ------------------------------------------------------------------
    # 汇总
    # ------------------------------------------------------------------
    def report(self, period: str) -> ObservabilityReport:
        """生成报告并**显式列出越界项**。

        **阈值一律从 :mod:`quant4.harness.metrics` 的护栏表读取** ——
        不在本模块另写一份。两处各写一份必然漂移，而漂移的后果是
        "指标显示绿灯但护栏其实已越界"。
        """
        from .metrics import GUARDRAILS

        alerts: list[str] = []
        bands = {b.metric: b for b in GUARDRAILS}

        def _check(metric: str, value: float, label: str) -> None:
            band = bands.get(metric)
            if band is None:
                return
            status = band.classify(value)
            if status is MetricStatus.ON_TARGET:
                return
            direction = (
                "低于下限" if status is MetricStatus.BELOW_TARGET else "高于上限"
            )
            alerts.append(f"{label} {value:.2%} {direction}（护栏 {band.description}）")

        # 护栏 3：零越权 —— 越权尝试未被拦截 → P1
        if not self._permissions.is_clean:
            alerts.append(
                f"P1：越权尝试未被拦截 {self._permissions.breaches} 次"
            )
        _check("privilege_violation_count", float(self._permissions.breaches), "越权事件数")

        # 护栏 2：复现一致率 100%
        if self._repro.sampled:
            _check(
                "repro_consistency_rate",
                self._repro.consistency_rate,
                "复现一致率",
            )
        if self._repro.unreproducible:
            alerts.append(f"不可复现策略 {self._repro.unreproducible} 个（不得上线）")

        # 护栏 1：门禁驳回率 60%–80%
        if self._gates.submitted:
            _check("gate_reject_rate", self._gates.reject_rate, "门禁驳回率")

        # 质量：误杀率 <= 10%
        fk = self._gates.false_kill_rate
        if fk is not None:
            _check("false_kill_rate", fk, "误杀率")

        return ObservabilityReport(
            period=period,
            agents={k: v for k, v in self._agents.items()},
            gates=self._gates,
            repro=self._repro,
            permissions=self._permissions,
            alerts=alerts,
        )

    @property
    def alerts(self) -> tuple[str, ...]:
        return tuple(self._alerts)
