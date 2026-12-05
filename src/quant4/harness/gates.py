"""H2 · 门禁引擎（Gate Engine）G0–G8。

对应 PRD 6.3 —— **fail-closed**：门禁服务不可用 → 一律不放行。
"宁可不做研究，不可绕过门禁。"

关键设计（PRD 6.3 关键设计说明）：
1. **G0 的哈希锁定**是防 HARKing 的核心：假设卡在取数前哈希锁定，
   回测报告必须携带同一 hash；不匹配 → G2 直接 BLOCK。
2. **G3 失败也要计入 N**：归档为负结果，不删档。
3. **G5 在 G6 之前**：先合规后审批（避免"已批不能不上"的组织压力）。
4. **G6 没有"临时额度"**：通道不存在，而不是通道需要审批。

门禁结果（``GateDecision``）统一落 ``metrics_snapshot`` + ``thresholds``，
并支持**驳回必须给出"差多少、要做多少"**（PRD 8.5 理由透明）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ..common.enums import GateCode, RejectReason, Verdict
from ..common.hashing import hash_obj
from ..common.utils import utc_now
from ..errors import GateUnavailable, ReasonCode, ValidationError
from .launch_repro import LAUNCH_REQUIRED_REPRO_LEVEL

#: 上线可接受的复现级别集合 —— **L2 是门槛，L3 更严也接受**。
#: 只放行 L2 会让已经做过 L3 撮合级复现的策略被无谓拦下，
#: 那不是严谨，是形式主义。
_ACCEPTED_REPRO_LEVELS = frozenset(
    {LAUNCH_REQUIRED_REPRO_LEVEL.value, "L3"}
)

__all__ = [
    "GateDecision",
    "GateContext",
    "GateEngine",
    "GateServiceUnavailable",
]


@dataclass
class GateDecision:
    """一次门禁判定（PRD 11.1 ``GATE_DECISION`` 实体）。"""

    decision_id: str
    gate_code: GateCode
    verdict: Verdict
    subject_id: str
    tenant_id: str
    decided_at: str
    decided_by: str
    metrics_snapshot: dict[str, Any] = field(default_factory=dict)
    thresholds: dict[str, Any] = field(default_factory=dict)
    reject_reason_code: str | None = None
    reject_detail: str = ""
    gaps: list[str] = field(default_factory=list)
    manual_items: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.verdict in (Verdict.PASS, Verdict.GREY)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "gate_code": self.gate_code.value,
            "verdict": self.verdict.value,
            "subject_id": self.subject_id,
            "tenant_id": self.tenant_id,
            "decided_at": self.decided_at,
            "decided_by": self.decided_by,
            "metrics_snapshot": dict(self.metrics_snapshot),
            "thresholds": dict(self.thresholds),
            "reject_reason_code": self.reject_reason_code,
            "reject_detail": self.reject_detail,
            "gaps": list(self.gaps),
            "manual_items": list(self.manual_items),
        }

    def fingerprint(self) -> str:
        return hash_obj(self.to_dict())


@dataclass
class GateContext:
    """门禁判定上下文（各门所需输入的聚合）。"""

    subject_id: str
    tenant_id: str
    payload: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    decided_by: str = "system"
    manual_confirmed: bool = False


class GateServiceUnavailable(GateUnavailable):
    """门禁服务不可用 → fail-closed。"""


#: G0 必填字段（PRD 6.3 G0 自动检查项①）
G0_REQUIRED_FIELDS = (
    "economic_logic",
    "falsifiable_prediction",
    "applicable_regime",
    "failure_condition",
    "data_dependency",
)

#: G1 覆盖率下限
G1_MIN_COVERAGE = 0.99

#: G2 要求的压力区间数量
G2_MIN_STRESS_PERIODS = 2

#: G4 残差上限
G4_MAX_RESIDUAL = 0.05

#: G4 与现有策略相关性上限
G4_MAX_STRATEGY_CORRELATION = 0.6

#: G6 额度与容量匹配系数
G6_CAPACITY_MULTIPLIER = 1.5


class GateEngine:
    """门禁引擎：G0–G8 全部为**确定性判定**。

    每个 ``_gate_*`` 方法返回 :class:`GateDecision`，绝不抛异常表示"通过/不通过"，
    只有服务不可用才抛（fail-closed）。
    """

    def __init__(self, *, available: bool = True) -> None:
        self._available = available
        self._decisions: list[GateDecision] = []
        self._counter = 0

    # ------------------------------------------------------------------
    # 服务状态（fail-closed）
    # ------------------------------------------------------------------
    @property
    def available(self) -> bool:
        return self._available

    def set_available(self, available: bool) -> None:
        self._available = available

    def _ensure_available(self) -> None:
        if not self._available:
            raise GateServiceUnavailable(
                "门禁服务不可用：fail-closed，拒绝一切动作",
                reason_code=ReasonCode.GATE_UNAVAILABLE,
            )

    def _new_decision(
        self,
        gate_code: GateCode,
        ctx: GateContext,
        verdict: Verdict,
        *,
        metrics: dict[str, Any] | None = None,
        thresholds: dict[str, Any] | None = None,
        reject_reason_code: str | None = None,
        reject_detail: str = "",
        gaps: Sequence[str] = (),
        manual_items: Sequence[str] = (),
    ) -> GateDecision:
        self._counter += 1
        decision = GateDecision(
            decision_id=f"gd-{self._counter:06d}",
            gate_code=gate_code,
            verdict=verdict,
            subject_id=ctx.subject_id,
            tenant_id=ctx.tenant_id,
            decided_at=utc_now().isoformat(),
            decided_by=ctx.decided_by,
            metrics_snapshot=dict(metrics or {}),
            thresholds=dict(thresholds or {}),
            reject_reason_code=reject_reason_code,
            reject_detail=reject_detail,
            gaps=list(gaps),
            manual_items=list(manual_items),
        )
        self._decisions.append(decision)
        return decision

    @property
    def decisions(self) -> tuple[GateDecision, ...]:
        return tuple(self._decisions)

    # ==================================================================
    # G0 · 假设门
    # ==================================================================
    def gate_hypothesis(
        self,
        ctx: GateContext,
        *,
        card: dict[str, Any],
        existing_hypotheses: Sequence[dict[str, Any]] = (),
        similarity_threshold: float = 0.9,
        budget_available: bool = True,
    ) -> GateDecision:
        """G0：必填字段完整 + 去重提示 + 可证伪 + 预算。

        通过后调用方必须**哈希锁定**假设卡（:func:`lock_hypothesis`）。
        """
        self._ensure_available()

        missing = [f for f in G0_REQUIRED_FIELDS if not card.get(f)]
        if missing:
            return self._new_decision(
                GateCode.G0_HYPOTHESIS,
                ctx,
                Verdict.REJECT,
                metrics={"missing_fields": missing},
                thresholds={"required_fields": list(G0_REQUIRED_FIELDS)},
                reject_reason_code=RejectReason.ECONOMIC_LOGIC_INVALID.value,
                reject_detail=f"缺少必填字段: {missing}",
                gaps=[f"缺少 {f}" for f in missing],
            )

        # 可证伪性：无失效条件即拒（已在必填里，这里二次确认非空语义）
        if not str(card.get("failure_condition")).strip():
            return self._new_decision(
                GateCode.G0_HYPOTHESIS,
                ctx,
                Verdict.REJECT,
                reject_reason_code=RejectReason.ECONOMIC_LOGIC_INVALID.value,
                reject_detail="失效条件为空，无法证伪",
                gaps=["需要写明在什么条件下本假设被证伪"],
            )

        # 去重提示（语义相似度 > 0.9 → 提示，不直接拒绝）
        duplicates = []
        target = str(card.get("economic_logic", "")).strip()
        for other in existing_hypotheses:
            if other.get("hypothesis_id") == card.get("hypothesis_id"):
                continue
            if _semantic_similarity(target, str(other.get("economic_logic", ""))) > similarity_threshold:
                duplicates.append(other.get("hypothesis_id"))

        if not budget_available:
            return self._new_decision(
                GateCode.G0_HYPOTHESIS,
                ctx,
                Verdict.REJECT,
                reject_reason_code=RejectReason.OTHER.value,
                reject_detail="试验预算不足",
                gaps=["请研究总监分配预算后再提交"],
            )

        verdict = Verdict.GREY if duplicates else Verdict.PASS
        gaps = [f"与已有假设 {d} 高度相似，请说明增量价值" for d in duplicates]
        return self._new_decision(
            GateCode.G0_HYPOTHESIS,
            ctx,
            verdict,
            metrics={"duplicates": duplicates},
            thresholds={"similarity_threshold": similarity_threshold},
            reject_reason_code=None,
            reject_detail="存在相似假设，需说明增量价值" if duplicates else "",
            gaps=gaps,
        )

    # ==================================================================
    # G1 · 数据门
    # ==================================================================
    def gate_data(
        self,
        ctx: GateContext,
        *,
        fields: Sequence[str],
        dictionary_fields: Sequence[str],
        pit_timestamps_complete: bool,
        coverage: float,
        authorization_match: bool,
        checksum_ok: bool,
    ) -> GateDecision:
        """G1：字段命中数据字典 + PIT 三时间戳 + 覆盖率 + 授权范围 + 校验和。"""
        self._ensure_available()

        gaps: list[str] = []
        unknown = [f for f in fields if f not in set(dictionary_fields)]
        if unknown:
            gaps.append(f"字段不在数据字典中: {unknown}")
        if not pit_timestamps_complete:
            gaps.append("PIT 三时间戳（event/publish/ingest）不齐备")
        if coverage < G1_MIN_COVERAGE:
            gaps.append(f"字段覆盖率 {coverage:.4f} < {G1_MIN_COVERAGE}")
        if not authorization_match:
            gaps.append("数据授权范围不匹配")
        if not checksum_ok:
            gaps.append("快照校验和不匹配")

        metrics = {
            "unknown_fields": unknown,
            "coverage": coverage,
            "pit_timestamps_complete": pit_timestamps_complete,
            "authorization_match": authorization_match,
            "checksum_ok": checksum_ok,
        }
        thresholds = {
            "min_coverage": G1_MIN_COVERAGE,
            "dictionary_size": len(dictionary_fields),
        }
        if gaps:
            return self._new_decision(
                GateCode.G1_DATA,
                ctx,
                Verdict.REJECT,
                metrics=metrics,
                thresholds=thresholds,
                reject_reason_code=RejectReason.DATA_PROBLEM.value,
                reject_detail="；".join(gaps),
                gaps=gaps,
            )
        return self._new_decision(
            GateCode.G1_DATA, ctx, Verdict.PASS, metrics=metrics, thresholds=thresholds
        )

    # ==================================================================
    # G2 · 回测门
    # ==================================================================
    def gate_backtest(
        self,
        ctx: GateContext,
        *,
        signed_hypothesis_hash: str,
        report_hypothesis_hash: str,
        field_level_lookahead_violations: int,
        logic_level_lookahead_violations: int,
        cost_model_version: str | None,
        has_full_period: bool,
        yearly_metrics_count: int,
        stress_period_count: int,
        has_capacity_curve: bool,
        same_benchmark_window: bool,
        same_benchmark_universe: bool,
    ) -> GateDecision:
        """G2：前视扫描 + 成本模型版本 + 全区间/分年度/压力区间 + 容量曲线 + 基准同区间同域。

        **哈希不匹配 → 直接 BLOCK**（防 HARKing，PRD 6.3 关键设计 1）。
        """
        self._ensure_available()

        gaps: list[str] = []
        if signed_hypothesis_hash != report_hypothesis_hash:
            gaps.append(
                f"假设哈希不匹配：签署 {signed_hypothesis_hash[:12]}… "
                f"≠ 报告 {report_hypothesis_hash[:12]}…（疑似 HARKing）"
            )
        if field_level_lookahead_violations > 0:
            gaps.append(f"字段级前视违规 {field_level_lookahead_violations} 处")
        if logic_level_lookahead_violations > 0:
            gaps.append(f"逻辑级前视违规 {logic_level_lookahead_violations} 处")
        if not cost_model_version:
            gaps.append("成本模型版本未登记")
        if not has_full_period:
            gaps.append("缺少全区间结果")
        if yearly_metrics_count <= 0:
            gaps.append("缺少分年度指标")
        if stress_period_count < G2_MIN_STRESS_PERIODS:
            gaps.append(f"压力区间不足：{stress_period_count} < {G2_MIN_STRESS_PERIODS}")
        if not has_capacity_curve:
            gaps.append("缺少容量曲线")
        if not (same_benchmark_window and same_benchmark_universe):
            gaps.append("基准未在同区间同域比较")

        metrics = {
            "field_level_lookahead_violations": field_level_lookahead_violations,
            "logic_level_lookahead_violations": logic_level_lookahead_violations,
            "signed_hypothesis_hash": signed_hypothesis_hash,
            "report_hypothesis_hash": report_hypothesis_hash,
            "yearly_metrics_count": yearly_metrics_count,
            "stress_period_count": stress_period_count,
        }
        thresholds = {
            "max_lookahead_violations": 0,
            "min_stress_periods": G2_MIN_STRESS_PERIODS,
        }
        if gaps:
            return self._new_decision(
                GateCode.G2_BACKTEST,
                ctx,
                Verdict.REJECT,
                metrics=metrics,
                thresholds=thresholds,
                reject_reason_code=RejectReason.DATA_PROBLEM.value,
                reject_detail="；".join(gaps),
                gaps=gaps,
            )
        return self._new_decision(
            GateCode.G2_BACKTEST, ctx, Verdict.PASS, metrics=metrics, thresholds=thresholds
        )

    # ==================================================================
    # G3 · 过拟合门
    # ==================================================================
    def gate_overfitting(
        self,
        ctx: GateContext,
        *,
        trial_count: int,
        registry_trustworthy: bool,
        metrics: dict[str, Any],
        thresholds: dict[str, Any],
        grey_band: dict[str, Any] | None = None,
    ) -> GateDecision:
        """G3：调用 :mod:`quant4.overfit.detector` 的判定结果。

        规则（PRD 8.3 决策树）：
        - N 未登记 → BLOCK（无分母不得计算）
        - 任一硬指标不达标 → 归档负结果（仍计入 N）
        - 落在灰区 → ``GREY``（可上诉，强制降额上线）
        """
        self._ensure_available()

        if trial_count <= 0:
            return self._new_decision(
                GateCode.G3_OVERFIT,
                ctx,
                Verdict.BLOCKED,
                metrics={"trial_count": trial_count},
                thresholds=thresholds,
                reject_reason_code=ReasonCode.NO_TRIAL_REGISTRY_ENTRY.value,
                reject_detail="trial_registry 中没有登记试验：无分母不得计算 DSR/PBO",
                gaps=["请先在平台登记该次试验"],
            )
        if not registry_trustworthy:
            return self._new_decision(
                GateCode.G3_OVERFIT,
                ctx,
                Verdict.BLOCKED,
                metrics={"trial_count": trial_count},
                thresholds=thresholds,
                reject_reason_code=ReasonCode.NO_TRIAL_REGISTRY_ENTRY.value,
                reject_detail="试验登记表存在补录记录，分母不可信",
                gaps=["补录即污染，请重跑该试验"],
            )

        failed = metrics.get("failed_checks", [])
        if failed:
            return self._new_decision(
                GateCode.G3_OVERFIT,
                ctx,
                Verdict.REJECT,
                metrics=metrics,
                thresholds=thresholds,
                reject_reason_code=RejectReason.OVERFITTING.value,
                reject_detail="；".join(failed),
                gaps=list(failed),
            )

        if metrics.get("grey_band_hit"):
            return self._new_decision(
                GateCode.G3_OVERFIT,
                ctx,
                Verdict.GREY,
                metrics=metrics,
                thresholds=thresholds,
                reject_reason_code=ReasonCode.GREY_ZONE.value,
                reject_detail="指标落入灰区，可上诉但强制降额上线（额度 ×30%，观察期 10 日）",
                gaps=list(metrics.get("grey_band_reasons", [])),
            )

        return self._new_decision(
            GateCode.G3_OVERFIT, ctx, Verdict.PASS, metrics=metrics, thresholds=thresholds
        )

    # ==================================================================
    # G4 · 归因门
    # ==================================================================
    def gate_attribution(
        self,
        ctx: GateContext,
        *,
        residual: float,
        exposure_as_expected: bool,
        strategy_correlation: float,
        returns_explainable: bool,
        manual_confirmed: bool = False,
    ) -> GateDecision:
        """G4：收益可解释 + 残差 ≤5% + 暴露符合预期 + 与现有策略相关性 <0.6。"""
        self._ensure_available()

        gaps: list[str] = []
        if not returns_explainable:
            gaps.append("收益来源不可解释")
        if residual > G4_MAX_RESIDUAL:
            gaps.append(f"归因残差 {residual:.4f} > {G4_MAX_RESIDUAL}")
        if not exposure_as_expected:
            gaps.append("风险暴露不符合预期")
        if strategy_correlation >= G4_MAX_STRATEGY_CORRELATION:
            gaps.append(
                f"与现有策略相关性 {strategy_correlation:.3f} ≥ {G4_MAX_STRATEGY_CORRELATION}"
            )

        metrics = {
            "residual": residual,
            "exposure_as_expected": exposure_as_expected,
            "strategy_correlation": strategy_correlation,
            "returns_explainable": returns_explainable,
        }
        thresholds = {
            "max_residual": G4_MAX_RESIDUAL,
            "max_strategy_correlation": G4_MAX_STRATEGY_CORRELATION,
        }
        if gaps:
            return self._new_decision(
                GateCode.G4_ATTRIBUTION,
                ctx,
                Verdict.REJECT,
                metrics=metrics,
                thresholds=thresholds,
                reject_reason_code=RejectReason.ECONOMIC_LOGIC_INVALID.value,
                reject_detail="；".join(gaps),
                gaps=gaps,
            )
        # 风险经理人工复核项
        manual_items = [] if manual_confirmed else ["风险经理复核归因报告"]
        return self._new_decision(
            GateCode.G4_ATTRIBUTION,
            ctx,
            Verdict.PASS,
            metrics=metrics,
            thresholds=thresholds,
            manual_items=manual_items,
        )

    # ==================================================================
    # G5 · 合规门（合规官签字）
    # ==================================================================
    def gate_compliance(
        self,
        ctx: GateContext,
        *,
        filing_status_valid: bool,
        no_trading_pattern_anomaly: bool,
        no_isolation_wall_hit: bool,
        disclosure_consistent: bool,
        evidence_pack_complete: bool,
        signed_by_compliance_officer: bool,
    ) -> GateDecision:
        """G5：签字前不得生成 Order Spec。

        注意：本门**只做形式化检查**，签字权归合规官（Q-7：AI 不签字）。
        """
        self._ensure_available()

        gaps: list[str] = []
        if not filing_status_valid:
            gaps.append("程序化交易报备状态无效（查主数据）")
        if not no_trading_pattern_anomaly:
            gaps.append("存在异常交易模式命中")
        if not no_isolation_wall_hit:
            gaps.append("隔离墙探针命中")
        if not disclosure_consistent:
            gaps.append("对外口径与备案不一致")
        if not evidence_pack_complete:
            gaps.append("证据包要素不完整")
        if not signed_by_compliance_officer:
            gaps.append("合规官尚未签字")

        metrics = {
            "filing_status_valid": filing_status_valid,
            "no_trading_pattern_anomaly": no_trading_pattern_anomaly,
            "no_isolation_wall_hit": no_isolation_wall_hit,
            "disclosure_consistent": disclosure_consistent,
            "evidence_pack_complete": evidence_pack_complete,
            "signed_by_compliance_officer": signed_by_compliance_officer,
        }
        if gaps:
            return self._new_decision(
                GateCode.G5_COMPLIANCE,
                ctx,
                Verdict.REJECT,
                metrics=metrics,
                reject_reason_code=RejectReason.COMPLIANCE_RISK.value,
                reject_detail="；".join(gaps),
                gaps=gaps,
            )
        return self._new_decision(
            GateCode.G5_COMPLIANCE, ctx, Verdict.PASS, metrics=metrics
        )

    # ==================================================================
    # G6 · 上线门（投委会双人放行）
    # ==================================================================
    def gate_launch(
        self,
        ctx: GateContext,
        *,
        approver_1: str | None,
        approver_2: str | None,
        quota_matches_capacity: bool,
        portfolio_correlation: float,
        marginal_information_ratio: float,
        stress_test_passed: bool,
        rollback_plan: str | None,
        submitted_by: str | None = None,
        repro_level: str | None = None,
        repro_consistent: bool | None = None,
        deterministic_baseline_verified: bool | None = None,
    ) -> GateDecision:
        """G6：额度与容量匹配 + 相关性与边际贡献 + 压力测试 + 回滚方案 + 双人放行。

        **无"临时额度"通道**：单人同意或缺项一律否决。

        **复现级别要求 L2**（PRD 10.2）——
        这是本门新增的硬约束：**上线评审要求逐日级一致**。

        为什么必须在这一关拦：

        - L1 只保证绩效指标一致，而**绩效指标一致掩盖不了路径差异** ——
          两条完全不同的日收益序列可能算出同样的年化收益，
          但风险暴露、流动性占用、回撤形态完全不同。
          投委会批的是"这条策略"，不是"这个数字"。
        - 复现的三级标准实现得再好，**上线门不查它就等于没有** ——
          那复现就退化成事后举证工具，而不是事前准入工具。
        """
        self._ensure_available()

        gaps: list[str] = []
        if not approver_1 or not approver_2:
            gaps.append("投委会双人放行未完成")
        if approver_1 and approver_2 and approver_1 == approver_2:
            gaps.append("两名审批人不得为同一人")
        if submitted_by and approver_1 and submitted_by == approver_1:
            gaps.append("审批人不可自审（提交人 ≠ 审批人）")
        if not quota_matches_capacity:
            gaps.append("授予额度与容量上限不匹配")
        if portfolio_correlation >= G4_MAX_STRATEGY_CORRELATION:
            gaps.append(f"组合相关性 {portfolio_correlation:.3f} 过高")
        if marginal_information_ratio <= 0:
            gaps.append("边际信息比率 ≤ 0，加入组合无改善")
        if not stress_test_passed:
            gaps.append("极端情景压力测试未通过")
        if not rollback_plan:
            gaps.append("缺少回滚方案")

        # --- 复现级别（PRD 10.2 / Q-2）---
        # 缺项即拒绝 —— 不能"没传就当过了"
        if repro_level is None:
            gaps.append(
                f"未提供复现级别 —— 上线要求至少 {LAUNCH_REQUIRED_REPRO_LEVEL.value}"
                "（PRD 10.2：上线评审要求逐日级一致）"
            )
        elif repro_level not in _ACCEPTED_REPRO_LEVELS:
            gaps.append(
                f"复现级别 {repro_level} 未达上线要求 "
                f"{LAUNCH_REQUIRED_REPRO_LEVEL.value}"
                "（PRD 10.2：上线评审要求逐日级一致）"
            )
        if repro_consistent is None:
            gaps.append("未提供复现比对结果")
        elif not repro_consistent:
            gaps.append("复现比对不一致")
        # 声明了非确定性的策略必须有已验证的确定性基线（PRD 10.4）
        if deterministic_baseline_verified is False:
            gaps.append(
                "确定性基线未通过验证"
                "（PRD 10.4：声明 nondeterministic=true 须有确定性基线）"
            )

        metrics = {
            "approver_1": approver_1,
            "approver_2": approver_2,
            "quota_matches_capacity": quota_matches_capacity,
            "portfolio_correlation": portfolio_correlation,
            "marginal_information_ratio": marginal_information_ratio,
            "stress_test_passed": stress_test_passed,
            "rollback_plan_present": bool(rollback_plan),
            "repro_level": repro_level,
            "repro_consistent": repro_consistent,
            "deterministic_baseline_verified": deterministic_baseline_verified,
        }
        thresholds = {
            "required_repro_level": LAUNCH_REQUIRED_REPRO_LEVEL.value,
        }
        if gaps:
            return self._new_decision(
                GateCode.G6_LAUNCH,
                ctx,
                Verdict.REJECT,
                metrics=metrics,
                thresholds=thresholds,
                reject_reason_code=RejectReason.DATA_PROBLEM.value,
                reject_detail="；".join(gaps),
                gaps=gaps,
            )
        return self._new_decision(
            GateCode.G6_LAUNCH, ctx, Verdict.PASS,
            metrics=metrics, thresholds=thresholds,
        )

    # ==================================================================
    # G7 · 灰度门
    # ==================================================================
    def gate_gray(
        self,
        ctx: GateContext,
        *,
        paper_trading_days: int,
        max_deviation: float,
        deviation_threshold: float,
        slippage_ratio: float,
        slippage_threshold: float,
        unexplained_alerts: int,
        manual_confirmed: bool = False,
    ) -> GateDecision:
        """G7：Paper 20 交易日后判定偏离/滑点/告警。"""
        self._ensure_available()

        gaps: list[str] = []
        if paper_trading_days < 20:
            gaps.append(f"Paper 交易日 {paper_trading_days} < 20")
        if max_deviation > deviation_threshold:
            gaps.append(f"Paper 实际偏离 {max_deviation:.4f} > {deviation_threshold}")
        if slippage_ratio > slippage_threshold:
            gaps.append(f"滑点 {slippage_ratio:.2f}× > 模型 {slippage_threshold:.2f}×")
        if unexplained_alerts > 0:
            gaps.append(f"存在 {unexplained_alerts} 条未解释告警")

        metrics = {
            "paper_trading_days": paper_trading_days,
            "max_deviation": max_deviation,
            "slippage_ratio": slippage_ratio,
            "unexplained_alerts": unexplained_alerts,
        }
        thresholds = {
            "min_paper_days": 20,
            "deviation_threshold": deviation_threshold,
            "slippage_threshold": slippage_threshold,
        }
        if gaps:
            return self._new_decision(
                GateCode.G7_GRAY,
                ctx,
                Verdict.REJECT,
                metrics=metrics,
                thresholds=thresholds,
                reject_reason_code=RejectReason.OTHER.value,
                reject_detail="；".join(gaps),
                gaps=gaps,
            )
        manual_items = [] if manual_confirmed else ["交易主管确认灰度结果"]
        return self._new_decision(
            GateCode.G7_GRAY,
            ctx,
            Verdict.PASS,
            metrics=metrics,
            thresholds=thresholds,
            manual_items=manual_items,
        )

    # ==================================================================
    # G8 · 变更 / 下线门
    # ==================================================================
    def gate_change(
        self,
        ctx: GateContext,
        *,
        change_type: str,
        logic_change: bool,
        re_g3_passed: bool = False,
        re_g5_passed: bool = False,
        risk_manager_approved: bool = False,
        compliance_approved: bool | None = None,
        termination_report: str | None = None,
        offline: bool = False,
    ) -> GateDecision:
        """G8：变更类型分类 + 逻辑变更须重过 G3+G5 + 下线须留终止报告。"""
        self._ensure_available()

        gaps: list[str] = []
        if logic_change:
            if not re_g3_passed:
                gaps.append("逻辑变更须重过 G3（过拟合门）")
            if not re_g5_passed:
                gaps.append("逻辑变更须重过 G5（合规门）")
        if not risk_manager_approved:
            gaps.append("风险经理未审批")
        if compliance_approved is False:
            gaps.append("合规官未审批")
        if offline and not termination_report:
            gaps.append("下线必须留终止报告")

        metrics = {
            "change_type": change_type,
            "logic_change": logic_change,
            "re_g3_passed": re_g3_passed,
            "re_g5_passed": re_g5_passed,
            "offline": offline,
        }
        if gaps:
            return self._new_decision(
                GateCode.G8_CHANGE,
                ctx,
                Verdict.REJECT,
                metrics=metrics,
                reject_reason_code=RejectReason.OTHER.value,
                reject_detail="；".join(gaps),
                gaps=gaps,
            )
        return self._new_decision(GateCode.G8_CHANGE, ctx, Verdict.PASS, metrics=metrics)

    # ==================================================================
    # 统一入口
    # ==================================================================
    def evaluate(
        self,
        gate_code: GateCode,
        ctx: GateContext,
        **kwargs: Any,
    ) -> GateDecision:
        """按门禁代码分发。"""
        dispatch: dict[GateCode, Callable[..., GateDecision]] = {
            GateCode.G0_HYPOTHESIS: self.gate_hypothesis,
            GateCode.G1_DATA: self.gate_data,
            GateCode.G2_BACKTEST: self.gate_backtest,
            GateCode.G3_OVERFIT: self.gate_overfitting,
            GateCode.G4_ATTRIBUTION: self.gate_attribution,
            GateCode.G5_COMPLIANCE: self.gate_compliance,
            GateCode.G6_LAUNCH: self.gate_launch,
            GateCode.G7_GRAY: self.gate_gray,
            GateCode.G8_CHANGE: self.gate_change,
        }
        fn = dispatch.get(gate_code)
        if fn is None:
            raise ValidationError(f"未知门禁: {gate_code}", reason_code="invalid_argument")
        return fn(ctx, **kwargs)


def _semantic_similarity(a: str, b: str) -> float:
    """轻量语义相似度（字符二元组 Jaccard）。

    这是一个**确定性代理**：真实系统应接入向量模型，
    但门禁语义必须保持"可审计、可解释、可复现"（PRD 3.1）。
    """
    if not a or not b:
        return 0.0
    grams_a = {a[i:i + 2] for i in range(len(a) - 1)}
    grams_b = {b[i:i + 2] for i in range(len(b) - 1)}
    if not grams_a or not grams_b:
        return 0.0
    inter = len(grams_a & grams_b)
    union = len(grams_a | grams_b)
    return inter / union if union else 0.0
