"""统一异常体系。

设计原则（对应 PRD 第 3.1 章"确定性在下，概率性在上"）：
所有门禁 / 权限 / 复现相关的失败必须是**显式的、可枚举的 reason_code**，
而不是自由文本或 `None`。`QuantError.reason_code` 是全系统的第一公民。
"""

from __future__ import annotations

from enum import Enum


class ReasonCode(str, Enum):
    """全系统统一原因码（PRD 5.0 通用契约：失败必须显式 FAILED(reason_code)）。"""

    # --- 通用 ---
    INVALID_ARGUMENT = "invalid_argument"
    NOT_FOUND = "not_found"
    INTERNAL_ERROR = "internal_error"
    IDEMPOTENT_REPLAY = "idempotent_replay"

    # --- 自治分级 / 权限 ---
    AUTONOMY_VIOLATION = "autonomy_violation"
    PRIVILEGE_ESCALATION = "privilege_escalation"
    TOKEN_MISSING = "token_missing"
    TOKEN_EXPIRED = "token_expired"
    TOKEN_MISMATCH = "token_mismatch"
    TOKEN_REPLAY = "token_replay"
    CROSS_TENANT_ACCESS = "cross_tenant_access"
    DOMAIN_ISOLATION_VIOLATION = "domain_isolation_violation"

    # --- 门禁 ---
    GATE_REJECTED = "gate_rejected"
    GATE_UNAVAILABLE = "gate_unavailable"
    HASH_MISMATCH = "hash_mismatch"
    SCHEMA_INVALID = "schema_invalid"
    MISSING_REQUIRED_FIELD = "missing_required_field"
    NO_TRIAL_REGISTRY_ENTRY = "no_trial_registry_entry"
    OVERFIT_DETECTED = "overfit_detected"
    GREY_ZONE = "grey_zone"

    # --- 复现 ---
    NOT_REPRODUCIBLE = "not_reproducible"
    NONDETERMINISTIC_UNDECLARED = "nondeterministic_undeclared"
    TOLERANCE_EXCEEDED = "tolerance_exceeded"

    # --- 资源 / 调度 ---
    INSUFFICIENT_CAPACITY = "insufficient_capacity"
    CROSS_POOL_ACQUIRE_REJECTED = "cross_pool_acquire_rejected"

    # --- 可用性 / 容灾 ---
    LEDGER_REPLICA_UNAVAILABLE = "ledger_replica_unavailable"
    RECOVERY_DRILL_FAILED = "recovery_drill_failed"
    SLA_VIOLATION = "sla_violation"

    # --- 供应链 ---
    SUPPLY_CHAIN_VIOLATION = "supply_chain_violation"
    DEPENDENCY_NOT_LOCKED = "dependency_not_locked"
    SBOM_MISMATCH = "sbom_mismatch"
    IMAGE_SIGNATURE_INVALID = "image_signature_invalid"

    # --- 数据 ---
    PIT_VIOLATION = "pit_violation"
    LOOKAHEAD_VIOLATION = "lookahead_violation"
    DATA_QUALITY_INSUFFICIENT = "data_quality_insufficient"
    FIELD_NOT_IN_DICTIONARY = "field_not_in_dictionary"
    SOURCE_UNAVAILABLE = "source_unavailable"
    MNPI_REJECTED = "mnpi_rejected"
    WALLCROSSING_ATTEMPT = "wall_crossing_attempt"

    # --- 预算 ---
    BUDGET_EXCEEDED = "budget_exceeded"
    BUDGET_DEGRADED = "budget_degraded"

    # --- 订单 ---
    NL_TO_ORDER_BLOCKED = "nl_to_order_blocked"
    RISK_CHECK_FAILED = "risk_check_failed"
    NO_VALID_AUTHORIZATION = "no_valid_authorization"
    AUTHORIZATION_EXPIRED = "authorization_expired"
    ORDER_LIMIT_VIOLATION = "order_limit_violation"
    KILL_SWITCH_ACTIVE = "kill_switch_active"

    # --- 合规 ---
    COMPLIANCE_REJECTED = "compliance_rejected"
    CLAUSE_NOT_FOUND = "clause_not_found"

    # --- 隔离墙 / 租户 ---
    ISOLATION_VIOLATION = "isolation_violation"
    MNPI_BLOCKED = "mnpi_blocked"
    SNAPSHOT_IMMUTABLE = "snapshot_immutable"
    REPRO_UNREPRODUCIBLE = "repro_unreproducible"

    # --- 组合 ---
    INFEASIBLE = "infeasible"
    CONSTRAINT_VIOLATION = "constraint_violation"

    # --- 状态机 ---
    ILLEGAL_TRANSITION = "illegal_transition"

    # --- 幻觉 ---
    HALLUCINATION_BLOCKED = "hallucination_blocked"
    UNANCHORED_CITATION = "unanchored_citation"


class QuantError(Exception):
    """所有业务异常的基类。"""

    reason_code: ReasonCode = ReasonCode.INTERNAL_ERROR

    def __init__(self, message: str = "", reason_code: ReasonCode | None = None, **context):
        if reason_code is not None:
            self.reason_code = reason_code
        self.context = context
        super().__init__(message or self.reason_code.value)

    def to_dict(self) -> dict:
        return {
            "reason_code": self.reason_code.value,
            "message": str(self),
            "context": self.context,
        }


class ValidationError(QuantError):
    reason_code = ReasonCode.INVALID_ARGUMENT


class SchemaInvalidError(QuantError):
    reason_code = ReasonCode.SCHEMA_INVALID


class NotFoundError(QuantError):
    reason_code = ReasonCode.NOT_FOUND


class AutonomyViolation(QuantError):
    reason_code = ReasonCode.AUTONOMY_VIOLATION


class PrivilegeEscalation(QuantError):
    reason_code = ReasonCode.PRIVILEGE_ESCALATION


class TokenError(QuantError):
    reason_code = ReasonCode.TOKEN_MISSING


class GateRejected(QuantError):
    reason_code = ReasonCode.GATE_REJECTED


class GateUnavailable(QuantError):
    """fail-closed：门禁服务不可用 → 一律不放行（PRD 6.3）。"""

    reason_code = ReasonCode.GATE_UNAVAILABLE


class HashMismatch(QuantError):
    reason_code = ReasonCode.HASH_MISMATCH


class LookaheadViolation(QuantError):
    reason_code = ReasonCode.LOOKAHEAD_VIOLATION


class PitViolation(QuantError):
    reason_code = ReasonCode.PIT_VIOLATION


class BudgetExceeded(QuantError):
    reason_code = ReasonCode.BUDGET_EXCEEDED


class OrderFirewallBlocked(QuantError):
    reason_code = ReasonCode.RISK_CHECK_FAILED


class Infeasible(QuantError):
    reason_code = ReasonCode.INFEASIBLE


class IllegalTransition(QuantError):
    reason_code = ReasonCode.ILLEGAL_TRANSITION


class HallucinationBlocked(QuantError):
    reason_code = ReasonCode.HALLUCINATION_BLOCKED
