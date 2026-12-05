"""Agent 层：做事（不可绕过）。

对应 PRD 3.1 架构原则 1：**Agent 做事，Harness 管人**。

Agent 层**不得**：
- 直接访问数据库 / 交易所 / 券商接口（必须经 Harness）；
- 持有下单凭证；
- 自己决定是否通过门禁。
"""

from __future__ import annotations

from .artifacts import (
    AgentAttribution,
    Alert,
    AttributionReport,
    BacktestReport,
    BudgetAllocation,
    ComplianceEvidencePack,
    ConflictResolution,
    ConstraintReport,
    DataSnapshot,
    DebateRound,
    ExecutionReport,
    ExtractionResult,
    FactorSpec,
    Fill,
    FieldLineage,
    HypothesisDraft,
    QualityReport,
    ReproBundleArtifact,
    RetrievalChunk,
    RetrievalResult,
    RiskActionArtifact,
    RuleHit,
    TargetPortfolio,
    TaskGraph,
)
from .attribution_agent import AttributionAgent, BrinsonAttribution
from .backtest_agent import BacktestAgent, BacktestConfig, BacktestEngine, Bar, CostModel
from .base import (
    AgentResult,
    BaseAgent,
    DeterministicLLM,
    LLMBackend,
    Task,
    TraceSpan,
)
from .compliance_agent import ComplianceAgent, ComplianceRule
from .conflict_detection import (
    RESIDUAL_CONTRADICTION_THRESHOLD,
    ContradictionFinding,
    build_contradiction_positions,
    detect_factor_contradiction,
)
from .conflict_resolution import (
    EVIDENCE_WEIGHTS,
    ConflictAdjudication,
    ConflictCase,
    ConflictEvidence,
    ConflictPosition,
    ConflictRegistry,
    EvidenceType,
    ResolutionOutcome,
    suggest_outcome,
)
from .compliance_patterns import (
    DEFAULT_THRESHOLDS,
    DetectionHit,
    OrderEvent,
    PatternDetector,
    PatternThresholds,
    RelatedAccountMap,
    ViolationPattern,
)
from .data_agent import MISSING, DataAgent, DataRequest, DataSource
from .deviation_metrics import (
    DEVIATION_METRICS,
    DeviationCalculator,
    DeviationObservation,
    DeviationType,
)
from .health_metrics import (
    ANOMALY_METRICS,
    DECAY_METRICS,
    EXECUTION_METRICS,
    HEALTH_METRICS,
    HealthCalculator,
    MetricCategory,
    MetricObservation,
)
from .execution_slicing import (
    ExecutionSlice,
    ExecutionSlicer,
    SliceContext,
    SlicingError,
    SlicingPlan,
    largest_remainder_split,
)
from .execution_agent import ExecutionAgent, build_order_spec
from .factor_agent import (
    MAX_DEBATE_ROUNDS,
    MIN_DEBATE_ROUNDS,
    DebateOutcome,
    FactorAgent,
    FactorProposal,
)
from .monitoring_agent import ALERT_LEVELS, MONITORED_METRICS, MonitoringAgent
from .orchestrator import Orchestrator, TaskNode
from .portfolio_agent import PortfolioAgent, PortfolioConstraints
from .retrieval_agent import (
    REFUSAL_MESSAGE,
    Document,
    RetrievalAgent,
    SimpleKeywordIndex,
)

__all__ = [
    # base
    "BaseAgent",
    "Task",
    "AgentResult",
    "TraceSpan",
    "LLMBackend",
    "DeterministicLLM",
    # agents
    "Orchestrator",
    "TaskNode",
    "DataAgent",
    "DataSource",
    "DataRequest",
    "MISSING",
    "FactorAgent",
    "FactorProposal",
    "DebateOutcome",
    "MIN_DEBATE_ROUNDS",
    "MAX_DEBATE_ROUNDS",
    "BacktestAgent",
    "BacktestConfig",
    "BacktestEngine",
    "Bar",
    "CostModel",
    "AttributionAgent",
    "BrinsonAttribution",
    "MonitoringAgent",
    "ALERT_LEVELS",
    "MONITORED_METRICS",
    "ComplianceAgent",
    "ComplianceRule",
    # 六类违规模式检测（PRD 5.6）
    "PatternDetector",
    "PatternThresholds",
    "ViolationPattern",
    "Severity",
    "OrderEvent",
    "RelatedAccountMap",
    "DetectionHit",
    "ComplianceRule",
    "PortfolioAgent",
    "PortfolioConstraints",
    "ExecutionAgent",    "build_order_spec",
    # A8 执行算法切片（PRD 5.8）
    "ExecutionSlicer",
    "ExecutionSlice",
    "SliceContext",
    "SlicingPlan",
    "SlicingError",
    "largest_remainder_split",
    # A5 偏离类指标（PRD 5.5 ①）
    "DeviationCalculator",
    "DeviationObservation",
    "DeviationType",
    "HEALTH_METRICS",
    "DECAY_METRICS",
    "EXECUTION_METRICS",
    "ANOMALY_METRICS",
    "HealthCalculator",
    "MetricObservation",
    "MetricCategory",
    "DEVIATION_METRICS",
    # A0 冲突裁决（PRD 5.10）
    "ConflictAdjudication",
    "ConflictCase",
    "ConflictEvidence",
    "ConflictPosition",
    "ConflictRegistry",
    "EvidenceType",
    "ResolutionOutcome",
    "EVIDENCE_WEIGHTS",
    "suggest_outcome",
    "RESIDUAL_CONTRADICTION_THRESHOLD",
    "ContradictionFinding",
    "detect_factor_contradiction",
    "build_contradiction_positions",
    "RetrievalAgent",
    "SimpleKeywordIndex",
    "Document",
    "REFUSAL_MESSAGE",
    # artifacts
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
