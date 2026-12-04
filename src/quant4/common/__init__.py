"""通用基础设施：哈希、枚举、工具。"""

from __future__ import annotations

from .enums import (
    Action,
    AutonomyLevel,
    DataClassification,
    Domain,
    GateCode,
    LifecycleState,
    RejectReason,
    Role,
    Verdict,
)
from .hashing import canonical_json, hash_obj, new_id, sha256_hex, stable_id
from .utils import (
    clamp,
    correlation_matrix,
    mean,
    percentile,
    safe_div,
    stdev,
    utc_now,
)

__all__ = [
    "Action",
    "AutonomyLevel",
    "DataClassification",
    "Domain",
    "GateCode",
    "LifecycleState",
    "RejectReason",
    "Role",
    "Verdict",
    "canonical_json",
    "hash_obj",
    "new_id",
    "sha256_hex",
    "stable_id",
    "clamp",
    "correlation_matrix",
    "mean",
    "percentile",
    "safe_div",
    "stdev",
    "utc_now",
]
