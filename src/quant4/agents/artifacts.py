"""A1–A9 的工件 schema（PRD 第 5 章 + 第 11 章 ER 图）。

每个工件都带：``tenant_id`` / ``schema_version`` / 内容派生 ``artifact_id`` / ``artifact_hash``。
"""

from __future__ import annotations

from typing import Any

from pydantic import Field, field_validator, model_validator

from ..common.enums import DataClassification
from ..common.hashing import stable_id
from ..domain.base import Artifact
from ..harness.repro import ReproBundle

__all__ = [
    "DataSnapshot",
    "FieldLineage",
    "QualityReport",
    "ExtractionResult",
    "HypothesisDraft",
    "FactorSpec",
    "DebateRound",
    "BacktestReport",
    "ReproBundleArtifact",
    "AttributionReport",
    "AgentAttribution",
    "Alert",
    "RiskActionArtifact",
    "ComplianceEvidencePack",
    "RuleHit",
    "TargetPortfolio",
    "ConstraintReport",
    "ExecutionReport",
    "Fill",
    "RetrievalResult",
    "RetrievalChunk",
    "TaskGraph",
    "BudgetAllocation",
    "ConflictResolution",
]


# ======================================================================
# A1 · 数据获取
# ======================================================================
class DataSnapshot(Artifact):
    """不可变数据快照（PRD 5.1 输出工件①）。"""

    snapshot_id: str
    as_of: str
    dataset_version: str
    row_count: int = Field(ge=0)
    checksum: str
    pit_status: str = "PASSED"
    lineage_ref: str = ""
    fields: list[str] = Field(default_factory=list)


class FieldLineage(Artifact):
    """字段 → 源 → 变换链（PRD 5.1 输出工件②）。"""

    field: str
    source: str
    transform_chain: list[str] = Field(default_factory=list)
    snapshot_id: str = ""


class QualityReport(Artifact):
    """质量报告（缺失率 / 异常值 / 覆盖率）。"""

    snapshot_id: str
    missing_rate: float = Field(ge=0.0, le=1.0)
    outlier_rate: float = Field(ge=0.0, le=1.0)
    coverage: float = Field(ge=0.0, le=1.0)
    anomalies: list[str] = Field(default_factory=list)


class ExtractionResult(Artifact):
    """语义抽取结果（PRD 5.1 输出工件④）。

    **双段结构**：段 1 原文摘录（带 offset），段 2 结构化标签（回指段 1）。
    两段缺一即 INVALID_ARTIFACT。
    """

    source_doc_id: str
    quoted_text: str
    start_offset: int = Field(ge=0)
    end_offset: int = Field(ge=0)
    sentiment: float = Field(ge=-1.0, le=1.0)
    certainty: float = Field(ge=0.0, le=1.0)
    subject: str = ""
    event_time: str = ""
    amount: float | None = None
    low_confidence: bool = False
    parse_confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_anchors(self) -> "ExtractionResult":
        if not self.source_doc_id:
            raise ValueError("抽取字段必须带 source_doc_id")
        if not self.quoted_text:
            raise ValueError("抽取字段必须有原文摘录")
        if self.end_offset <= self.start_offset:
            raise ValueError("原文 offset 区间非法")
        return self

    @field_validator("parse_confidence")
    @classmethod
    def _flag_low_confidence(cls, v: float) -> float:
        return v


# ======================================================================
# A2 · 因子挖掘
# ======================================================================
class HypothesisDraft(Artifact):
    """假设卡草稿（L1 起草，需人签署）。"""

    hypothesis_id: str
    economic_logic: str
    falsifiable_prediction: str
    applicable_regime: str
    failure_condition: str
    data_dependency: str
    researcher: str


class DebateRound(Artifact):
    """一轮辩论记录（提案 / 批判 / 裁判）。"""

    round_index: int = Field(ge=1)
    proposer_claim: str
    debater_objections: list[str] = Field(default_factory=list)
    referee_verdict: str
    referee_evidence: list[str] = Field(default_factory=list)


class FactorSpec(Artifact):
    """因子规格（PRD 5.2 输出工件）。

    七个字段缺一不可：表达式 / 经济学逻辑 / 可证伪预测 / 适用市场状态 /
    已知失效场景 / 与已有因子最大相关性 / code_sha / 辩论记录哈希。
    """

    factor_id: str
    hypothesis_id: str
    expression: str
    operator_count: int = Field(ge=0, le=12)
    economic_logic: str = Field(max_length=400)
    falsifiable_prediction: str
    applicable_regime: str
    failure_scenarios: list[str] = Field(default_factory=list)
    max_correlation_existing: float = Field(ge=0.0, le=1.0)
    code_sha: str
    debate_hash: str
    debate_rounds: int = Field(ge=3)
    literature_refs: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_debate(self) -> "FactorSpec":
        if self.debate_rounds < 3:
            raise ValueError("辩论至少 3 轮")
        if self.debate_rounds > 6:
            raise ValueError("辩论超过 6 轮应判 INCONCLUSIVE")
        if not self.debate_hash:
            raise ValueError("缺少辩论记录哈希")
        if not self.falsifiable_prediction:
            raise ValueError("缺少可证伪预测")
        if not self.failure_scenarios:
            raise ValueError("缺少已知失效场景（无失效条件即 BLOCK）")
        return self


# ======================================================================
# A3 · 回测
# ======================================================================
class BacktestReport(Artifact):
    """回测报告（PRD 5.3 输出工件①）。

    **必须输出"不好看的部分"**：最差年度、最大回撤区间、容量拐点、换手峰值。

    ## 复现五元组必须在工件里（M1 一票否决第 3 项）

    PRD 15.2 第 3 项：「repro_bundle 五元组进回测结果主键
    （否则历史回测全部不可上线）」。

    五元组（PRD 10.1）+ 第六元：
    ``code_sha`` / ``data_snapshot_id`` / ``config_hash`` / ``env_digest`` /
    ``random_seed`` / ``cost_model_version`` / ``risk_model_version`` /
    ``calendar_version``。

    **它们不只是元数据，必须参与 `run_id` 的派生** ——
    否则"换了数据快照的同配置回测"会和原来共用一个 `run_id`，
    历史回测的复现身份就丢了。

    所以这里用 :class:`ReproBundle` 单一真源：
    工件持有 bundle，``run_id`` 由 bundle 指纹派生，
    不再各算各的。
    """

    run_id: str
    factor_id: str
    hypothesis_hash: str
    trial_id: str
    sharpe: float
    annual_return: float
    max_drawdown: float
    turnover: float
    yearly_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    stress_periods: dict[str, dict[str, float]] = Field(default_factory=dict)
    capacity_curve: dict[str, float] = Field(default_factory=dict)
    worst_year: str | None = None
    max_drawdown_window: tuple[str, str] | None = None
    capacity_inflection_aum: float | None = None
    turnover_peak: float | None = None
    benchmark_comparison: dict[str, float] = Field(default_factory=dict)
    daily_returns: list[float] = Field(default_factory=list)
    #: 复现五元组 + 第六元（M1 一票否决第 3 项）
    repro_bundle: ReproBundle | None = None

    @model_validator(mode="after")
    def _check_unfavorable_output(self) -> "BacktestReport":
        if self.worst_year is None:
            raise ValueError("必须输出最差年度")
        if self.max_drawdown_window is None:
            raise ValueError("必须输出最大回撤区间")
        if self.capacity_inflection_aum is None:
            raise ValueError("必须输出容量拐点")
        if self.turnover_peak is None:
            raise ValueError("必须输出换手峰值")
        if not self.yearly_metrics:
            raise ValueError("必须输出分年度指标")
        if len(self.stress_periods) < 2:
            raise ValueError("必须输出至少 2 段压力区间")
        return self

    @model_validator(mode="after")
    def _check_repro_bundle_in_primary_key(self) -> "BacktestReport":
        """**`run_id` 必须由复现五元组派生**（M1 一票否决第 3 项）。

        这里做的是**真断言**：
        拿工件自己的 bundle 重新算一遍指纹，
        看它是不是 `run_id` 的组成部分。

        如果 `run_id` 是"因子+假设+配置"算出来的
        （没含快照和镜像），这个校验就会失败 ——
        这正是原来那个假探针测不到的地方。
        """
        if self.repro_bundle is None:
            raise ValueError(
                "回测报告必须携带复现五元组（M1 一票否决第 3 项）"
            )
        # run_id 的结构：run-<hash>，hash 由 bundle 指纹 + 因子 + 假设派生
        expected = stable_id(
            "run",
            {
                "factor": self.factor_id,
                "hyp": self.hypothesis_hash,
                "repro": self.repro_bundle.fingerprint_hash,
            },
        )
        if self.run_id != expected:
            raise ValueError(
                f"run_id {self.run_id} 与复现五元组不一致（应为 {expected}）—— "
                "复现五元组必须进回测结果主键（M1 一票否决第 3 项）"
            )
        return self


class ReproBundleArtifact(Artifact):
    """复现五元组工件（PRD 11.1 ``REPRO_BUNDLE``）。"""

    run_id: str
    code_sha: str
    data_snapshot_id: str
    config_hash: str
    env_digest: str
    random_seed: int
    cost_model_version: str
    risk_model_version: str
    calendar_version: str
    nondeterministic: bool = False
    tolerance: float = 1e-8
    nondeterminism_reasons: list[str] = Field(default_factory=list)


# ======================================================================
# A4 · 归因
# ======================================================================
class AgentAttribution(Artifact):
    """Agent 级归因（本项目独有增量，PRD 5.4）。"""

    agent_id: str
    stage: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)
    responsible: bool = True


class AttributionReport(Artifact):
    """归因报告（PRD 5.4 输出工件）。"""

    run_id: str
    strategy_id: str
    return_decomposition: dict[str, float] = Field(default_factory=dict)
    risk_decomposition: dict[str, float] = Field(default_factory=dict)
    residual: float = Field(ge=0.0)
    unexplained: bool = False
    agent_level: list[AgentAttribution] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_residual_disclosure(self) -> "AttributionReport":
        if self.residual > 0.05 and not self.unexplained:
            raise ValueError("残差 > 5% 必须显式标记 UNEXPLAINED（不得平滑掉）")
        return self


# ======================================================================
# A5 · 监控
# ======================================================================
class Alert(Artifact):
    """分级告警 P0–P3（PRD 5.5）。"""

    alert_id: str
    strategy_id: str
    level: str = Field(pattern=r"^P[0-3]$")
    metric: str
    actual: float
    threshold: float
    action_taken: str = ""
    message: str = ""


class RiskActionArtifact(Artifact):
    """单向风控指令（Q-8：只有刹车，没有油门）。"""

    action_id: str
    level: str
    action_type: str
    target: str
    reason: str
    impact_estimate: float | None = None
    requires_human_confirmation: bool = True


# ======================================================================
# A6 · 合规
# ======================================================================
class RuleHit(Artifact):
    """规则命中（必须带 clause_anchor，指向现行有效规则版本）。"""

    rule_id: str
    clause_anchor: str
    rule_version: str
    severity: str
    evidence_refs: list[str] = Field(default_factory=list)
    description: str = ""


class ComplianceEvidencePack(Artifact):
    """合规证据包（PRD 5.6 输出工件）。

    **待人工确认项不允许为空** —— 至少列"已确认无风险"的检查项。
    """

    strategy_id: str
    rule_hits: list[RuleHit] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)
    risk_level: str = Field(pattern=r"^(high|medium|low)$")
    manual_items: list[str] = Field(default_factory=list)
    signed_by_compliance_officer: str | None = None

    @model_validator(mode="after")
    def _check_manual_items(self) -> "ComplianceEvidencePack":
        if not self.manual_items:
            raise ValueError("待人工确认项不允许为空")
        return self


# ======================================================================
# A7 · 组合
# ======================================================================
class ConstraintReport(Artifact):
    """约束满足报告（每条约束的实际值与边界）。"""

    constraint_name: str
    actual: float
    limit: float
    satisfied: bool


class TargetPortfolio(Artifact):
    """目标组合（PRD 5.7 输出工件）。"""

    strategy_id: str
    weights: dict[str, float] = Field(default_factory=dict)
    solver_status: str
    constraints: list[ConstraintReport] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_infeasible(self) -> "TargetPortfolio":
        if self.solver_status == "INFEASIBLE" and not self.constraints:
            raise ValueError("无解时必须给出未满足的约束清单")
        return self


# ======================================================================
# A8 · 执行
# ======================================================================
class Fill(Artifact):
    """一笔成交。"""

    order_id: str
    ts: str
    symbol: str
    side: str
    price: float
    qty: int
    slippage: float = 0.0


class ExecutionReport(Artifact):
    """执行报告（PRD 5.8 输出工件）。"""

    order_ids: list[str] = Field(default_factory=list)
    algo: str
    fills: list[Fill] = Field(default_factory=list)
    slippage_decomposition: dict[str, float] = Field(default_factory=dict)
    unfilled_reasons: dict[str, str] = Field(default_factory=dict)
    fill_rate: float = Field(ge=0.0, le=1.0)


# ======================================================================
# A9 · 知识检索
# ======================================================================
class RetrievalChunk(Artifact):
    """检索结果片段（必须带 doc_id + chunk_id + version + 原文 offset）。"""

    doc_id: str
    chunk_id: str
    version: str
    text: str
    start_offset: int = Field(ge=0)
    end_offset: int = Field(ge=0)
    score: float = 0.0


class RetrievalResult(Artifact):
    """检索结果（PRD 5.9 输出工件）。"""

    query: str
    chunks: list[RetrievalChunk] = Field(default_factory=list)
    refused: bool = False
    refusal_message: str = ""

    @model_validator(mode="after")
    def _check_refusal(self) -> "RetrievalResult":
        if not self.chunks and not self.refused:
            raise ValueError("空检索必须显式拒答（固定话术），不允许自由发挥")
        return self


# ======================================================================
# A0 · 编排
# ======================================================================
class TaskGraph(Artifact):
    """任务图（PRD 5.10 输出工件）。"""

    root_task_id: str
    nodes: list[dict[str, Any]] = Field(default_factory=list)
    edges: list[dict[str, Any]] = Field(default_factory=list)


class BudgetAllocation(Artifact):
    """预算分配（人 / Agent / 租户 / 项目 四维）。"""

    allocations: dict[str, int] = Field(default_factory=dict)
    degradation: dict[str, str] = Field(default_factory=dict)


class ConflictResolution(Artifact):
    """冲突裁决（矛盾时必须显式记录双方证据，不允许"综合一下"）。"""

    conflict_id: str
    position_a: dict[str, Any] = Field(default_factory=dict)
    position_b: dict[str, Any] = Field(default_factory=dict)
    resolution: str = ""
    evidence_a: list[str] = Field(default_factory=list)
    evidence_b: list[str] = Field(default_factory=list)
