"""Phase 0：哈希、枚举、工件基础。"""

from __future__ import annotations

import pytest

from quant4.common.enums import AutonomyLevel, Domain, GateCode, LifecycleState
from quant4.common.hashing import canonical_json, hash_obj, new_id, stable_id
from quant4.domain.base import Artifact
from quant4.errors import QuantError, ReasonCode


def test_canonical_json_is_key_order_independent():
    a = {"b": 1, "a": {"z": 2, "y": [1, 2]}}
    b = {"a": {"y": [1, 2], "z": 2}, "b": 1}
    assert canonical_json(a) == canonical_json(b)
    assert hash_obj(a) == hash_obj(b)


def test_canonical_json_handles_enum_datetime_decimal():
    from datetime import datetime, timezone
    from decimal import Decimal

    payload = {
        "domain": Domain.PROD,
        "ts": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "amount": Decimal("1.50"),
    }
    text = canonical_json(payload)
    assert "prod" in text
    assert "1.50" in text


def test_hash_obj_rejects_unserializable():
    with pytest.raises(TypeError):
        hash_obj({"x": object()})


def test_stable_id_is_idempotent():
    payload = {"factor": "mom_20", "params": {"w": 3}}
    assert stable_id("fs", payload) == stable_id("fs", payload)
    assert stable_id("fs", payload) != stable_id("fs", {**payload, "params": {"w": 4}})


def test_new_id_unique():
    ids = {new_id("x") for _ in range(100)}
    assert len(ids) == 100


def test_enums_carry_prd_codes():
    assert Domain.RESEARCH.value == "research"
    assert Domain.PROD.value == "prod"
    assert GateCode.G0_HYPOTHESIS.value == "G0"
    assert GateCode.G8_CHANGE.value == "G8"
    assert AutonomyLevel.L2_CONTROLLED.rank == 2
    assert LifecycleState.HYPOTHESIS_LOCKED.value == "HypothesisLocked"


def test_reason_code_is_serializable():
    assert ReasonCode.AUTONOMY_VIOLATION.value == "autonomy_violation"
    err = QuantError("boom", reason_code=ReasonCode.NOT_FOUND)
    assert err.to_dict()["reason_code"] == "not_found"


def test_artifact_hash_is_deterministic_and_verifiable():
    class Demo(Artifact):
        tenant_id: str
        value: int

    a = Demo(tenant_id="t1", value=42)
    b = Demo(tenant_id="t1", value=42)
    assert a.artifact_hash == b.artifact_hash
    assert a.artifact_id == b.artifact_id
    assert a.verify_integrity() is True


def test_artifact_id_changes_with_content():
    class Demo(Artifact):
        tenant_id: str
        value: int

    a = Demo(tenant_id="t1", value=42)
    b = Demo(tenant_id="t1", value=43)
    assert a.artifact_id != b.artifact_id
