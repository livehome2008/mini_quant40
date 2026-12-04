"""Harness 层：管人（不可绕过）。

对应 PRD 3.1 架构原则 1：**Agent 做事，Harness 管人**。
Harness 层不可绕过 —— Agent 与数据/交易之间**不存在直连网络路径**。
"""

from __future__ import annotations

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
from .ledger import Decision, EventType, EvidenceLedger, LedgerEntry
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
from .repro import (
    ReproBundle,
    ReproBundleArtifact,
    ReproComparison,
    ReproEngine,
    ReproLevel,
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
]
