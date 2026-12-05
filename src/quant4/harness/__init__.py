"""Harness 层：管人（不可绕过）。

对应 PRD 3.1 架构原则 1：**Agent 做事，Harness 管人**。
Harness 层不可绕过 —— Agent 与数据/交易之间**不存在直连网络路径**。
"""

from __future__ import annotations

from .acceptance import (
    ACCEPTANCE_GATES,
    VETO_ITEMS,
    AcceptanceDecision,
    AcceptanceGate,
    AcceptanceGateRunner,
    AcceptanceStage,
    VetoChecker,
    VetoCode,
    VetoItem,
    VetoReport,
)
from .appeal import (
    AppealCase,
    AppealChannel,
    AppealDecision,
    AppealStatus,
    FalseKillReview,
    FalseKillTracker,
    ScreenResult,
    ScreenStage,
    TwoStageScreener,
)
from .approval import ApprovalEvent, ApprovalStatus, ApprovalTask, ApprovalWorkflow
from .audit import (
    AuditEvent,
    AuditLog,
    BudgetGovernor,
    BudgetScope,
    CircuitBreakerLevel,
    DegradationLevel,
    KillSwitch,
    RiskAction,
    assert_unidirectional,
)
from .autonomy import (
    ACTION_AUTONOMY,
    ActionType,
    AutonomyPolicy,
    DUAL_APPROVAL_ACTIONS,
    TRADING_ACTION_TYPES,
)
from .gates import GateContext, GateDecision, GateEngine, GateServiceUnavailable
from .hypothesis import (
    HypothesisCard,
    HypothesisStatus,
    HypothesisVault,
    LockedHypothesis,
)
from .isolation import (
    DENY_SOURCES,
    MNPI_PROBE_PATTERNS,
    CrossTenantVisibility,
    TenantContext,
    TenantIsolation,
    VisibilityLevel,
    WallCrossingEvent,
    WallCrossingLog,
)
from .ledger import Decision, EventType, EvidenceLedger, LedgerEntry
from .master_data import (
    ClauseAnchor,
    ClauseAnchorTable,
    FilingElement,
    FilingReport,
    FilingReportBuilder,
    MasterDataRecord,
    MasterDataRegistry,
)
from .metrics import (
    GUARDRAILS,
    NORTH_STAR,
    FactorOutcome,
    FactorOutcomeRegistry,
    GuardrailBand,
    MetricRegistry,
    MetricStatus,
    MetricValue,
    MetricsReport,
)
from .operations import (
    CAPACITY_STAGES,
    DEGRADATION_PLANS,
    IMMUTABLE_ASPECTS,
    CapacityGuard,
    CapacityLevel,
    CapacityStage,
    DegradationAction,
    DegradationPlan,
    DegradationPlanLevel,
    DegradationTrigger,
    apply_degradation,
)
from .order_firewall import (
    AlgoType,
    Authorizer,
    DeterministicRiskEngine,
    OrderFirewall,
    OrderGrant,
    OrderSpec,
    PriceType,
    RiskCheck,
    Side,
    Urgency,
)
from .permission import (
    ISOLATION_MATRIX,
    ORDER_TOKEN_TTL_SECONDS,
    TOKEN_TTL_SECONDS,
    CapabilityToken,
    PermissionFabric,
)
from .release import (
    COOLDOWN_SECONDS,
    MAX_QUOTA_MULTIPLIER,
    QUOTA_RAMP_SCHEDULE,
    CooldownWindow,
    DualReleasePolicy,
    QuotaRampStep,
    ReleaseDecision,
    ReleaseScenario,
)
from .repro import (
    ReproBundle,
    ReproBundleArtifact,
    ReproComparison,
    ReproEngine,
    ReproLevel,
)
from .repro_ops import (
    INDEPENDENT_RERUN_ENV,
    DataSnapshotStore,
    FiveStep,
    FiveStepDiagnosis,
    ReproFailureTriage,
    ReproOrchestrator,
    RerunOutcome,
    RerunRequest,
    RerunRole,
    SnapshotManifest,
    SnapshotTier,
)
from .trials import (
    DEFAULT_MONTHLY_QUOTA,
    TrialOutcome,
    TrialQuota,
    TrialRecord,
    TrialRegistry,
)

__all__ = [
    # ledger
    "EvidenceLedger",
    "LedgerEntry",
    "EventType",
    "Decision",
    # repro
    "ReproEngine",
    "ReproBundle",
    "ReproBundleArtifact",
    "ReproLevel",
    "ReproComparison",
    # trials
    "TrialRegistry",
    "TrialRecord",
    "TrialOutcome",
    "TrialQuota",
    "DEFAULT_MONTHLY_QUOTA",
    # permission
    "PermissionFabric",
    "CapabilityToken",
    "ISOLATION_MATRIX",
    "TOKEN_TTL_SECONDS",
    "ORDER_TOKEN_TTL_SECONDS",
    # order firewall
    "OrderFirewall",
    "OrderSpec",
    "OrderGrant",
    "Authorizer",
    "DeterministicRiskEngine",
    "RiskCheck",
    "Side",
    "PriceType",
    "AlgoType",
    "Urgency",
    # gates
    "GateEngine",
    "GateDecision",
    "GateContext",
    "GateServiceUnavailable",
    # hypothesis
    "HypothesisCard",
    "HypothesisVault",
    "HypothesisStatus",
    "LockedHypothesis",
    # approval
    "ApprovalWorkflow",
    "ApprovalTask",
    "ApprovalEvent",
    "ApprovalStatus",
    # audit / kill switch / budget
    "AuditLog",
    "AuditEvent",
    "KillSwitch",
    "RiskAction",
    "CircuitBreakerLevel",
    "assert_unidirectional",
    "BudgetGovernor",
    "BudgetScope",
    "DegradationLevel",
    # autonomy
    "AutonomyPolicy",
    "ActionType",
    "ACTION_AUTONOMY",
    "TRADING_ACTION_TYPES",
    "DUAL_APPROVAL_ACTIONS",
    # isolation wall / tenancy (FR-H10)
    "TenantIsolation",
    "TenantContext",
    "WallCrossingLog",
    "WallCrossingEvent",
    "CrossTenantVisibility",
    "VisibilityLevel",
    "DENY_SOURCES",
    "MNPI_PROBE_PATTERNS",
    # dual release / time lock (PRD 9.5)
    "DualReleasePolicy",
    "ReleaseScenario",
    "ReleaseDecision",
    "QuotaRampStep",
    "CooldownWindow",
    "COOLDOWN_SECONDS",
    "QUOTA_RAMP_SCHEDULE",
    "MAX_QUOTA_MULTIPLIER",
    # repro ops (PRD 10.3 / 10.5 / 10.6)
    "ReproOrchestrator",
    "RerunRole",
    "RerunRequest",
    "RerunOutcome",
    "ReproFailureTriage",
    "FiveStep",
    "FiveStepDiagnosis",
    "DataSnapshotStore",
    "SnapshotManifest",
    "SnapshotTier",
    "INDEPENDENT_RERUN_ENV",
    # master data / filing (PRD 6.12 / 14.1)
    "MasterDataRegistry",
    "MasterDataRecord",
    "FilingReportBuilder",
    "FilingReport",
    "FilingElement",
    "ClauseAnchorTable",
    "ClauseAnchor",
    # appeal / false-kill control (PRD 8.5)
    "AppealChannel",
    "AppealCase",
    "AppealDecision",
    "AppealStatus",
    "TwoStageScreener",
    "ScreenResult",
    "ScreenStage",
    "FalseKillTracker",
    "FalseKillReview",
    # metrics / guardrails (PRD 15.4)
    "MetricRegistry",
    "MetricsReport",
    "MetricValue",
    "MetricStatus",
    "GuardrailBand",
    "GUARDRAILS",
    "NORTH_STAR",
    "FactorOutcome",
    "FactorOutcomeRegistry",
    # operations / degradation / capacity (PRD 18.1 / 18.3)
    "apply_degradation",
    "DEGRADATION_PLANS",
    "DegradationPlan",
    "DegradationPlanLevel",
    "DegradationTrigger",
    "DegradationAction",
    "CapacityGuard",
    "CapacityLevel",
    "CapacityStage",
    "CAPACITY_STAGES",
    "IMMUTABLE_ASPECTS",
    # M1 veto checklist / acceptance gates (PRD 15.2 / 15.3)
    "VetoChecker",
    "VetoItem",
    "VetoReport",
    "VetoCode",
    "VETO_ITEMS",
    "AcceptanceStage",
    "AcceptanceGate",
    "AcceptanceGateRunner",
    "AcceptanceDecision",
    "ACCEPTANCE_GATES",
]
