"""Phase 1：H1 证据链账本 / H3 复现引擎 / H4 试验登记。"""

from __future__ import annotations

import pytest

from quant4.errors import BudgetExceeded, HashMismatch, ReasonCode, ValidationError
from quant4.harness.ledger import (
    GENESIS_HASH,
    Decision,
    EventType,
    EvidenceLedger,
)
from quant4.harness.repro import ReproBundle, ReproEngine, ReproLevel
from quant4.harness.trials import TrialOutcome, TrialRegistry


# ======================================================================
# H1 · 证据链
# ======================================================================
def _seed(ledger: EvidenceLedger) -> str:
    snap = ledger.append(
        event_type=EventType.DATA_SNAPSHOT,
        actor="agent:A1",
        tenant_id="t1",
        artifact_id="snap-1",
        artifact_hash="h-snap",
        evidence_refs=(),
    )
    hyp = ledger.append(
        event_type=EventType.HYPOTHESIS_SIGNED,
        actor="R2:director",
        tenant_id="t1",
        artifact_id="hyp-1",
        artifact_hash="h-hyp",
        evidence_refs=(snap.event_id,),
        decision=Decision.PASS,
    )
    bt = ledger.append(
        event_type=EventType.BACKTEST_RUN,
        actor="agent:A3",
        tenant_id="t1",
        artifact_id="run-1",
        artifact_hash="h-run",
        evidence_refs=(hyp.event_id,),
    )
    ledger.append(
        event_type=EventType.GATE_DECISION,
        actor="system",
        tenant_id="t1",
        artifact_id="run-1",
        artifact_hash="h-run",
        evidence_refs=(bt.event_id,),
        decision=Decision.PASS,
    )
    return snap.event_id


def test_ledger_first_entry_links_to_genesis():
    ledger = EvidenceLedger()
    entry = ledger.append(
        event_type=EventType.DATA_SNAPSHOT,
        actor="a",
        tenant_id="t",
        artifact_id="x",
        artifact_hash="y",
    )
    assert entry.prev_hash == GENESIS_HASH
    assert len(ledger) == 1


def test_ledger_chain_links_successively():
    ledger = EvidenceLedger()
    _seed(ledger)
    entries = ledger.entries
    for prev, cur in zip(entries, entries[1:]):
        assert cur.prev_hash == prev.entry_hash


def test_ledger_verify_chain_detects_tampering():
    ledger = EvidenceLedger()
    _seed(ledger)
    assert ledger.verify_chain() is True

    # 篡改历史记录（模拟删除/修改）
    tampered = list(ledger.entries)
    original = tampered[1]
    tampered[1] = type(original)(
        **{
            **original.__dict__,
            "artifact_hash": "HACKED",
        }
    )
    ledger._entries = tampered
    assert ledger.verify_chain() is False
    with pytest.raises(HashMismatch):
        ledger.assert_chain_valid()


def test_ledger_has_no_update_or_delete_api():
    ledger = EvidenceLedger()
    assert not hasattr(ledger, "update")
    assert not hasattr(ledger, "delete")
    assert not hasattr(ledger, "remove")


def test_ledger_correction_is_append_only():
    ledger = EvidenceLedger()
    _seed(ledger)
    before = len(ledger)
    target = ledger.entries[0].event_id
    ledger.append_correction(target_event_id=target, actor="R2:director", tenant_id="t1", reason="数据修订")
    assert len(ledger) == before + 1
    # 原始记录未被修改
    assert ledger.entries[0].event_id == target
    assert ledger.verify_chain() is True


def test_ledger_trace_lineage_reaches_snapshot():
    ledger = EvidenceLedger()
    _seed(ledger)
    lineage = ledger.trace_lineage("run-1")
    assert "snap-1" in lineage
    assert lineage.index("snap-1") < lineage.index("hyp-1")
    assert ledger.find_snapshot_ids("run-1") == ["snap-1"]


def test_ledger_tenant_filtering():
    ledger = EvidenceLedger()
    ledger.append(
        event_type=EventType.DATA_SNAPSHOT,
        actor="a",
        tenant_id="t1",
        artifact_id="x",
        artifact_hash="y",
    )
    ledger.append(
        event_type=EventType.DATA_SNAPSHOT,
        actor="a",
        tenant_id="t2",
        artifact_id="z",
        artifact_hash="w",
    )
    assert len(ledger.by_tenant("t1")) == 1
    assert len(ledger.by_tenant("t2")) == 1


# ======================================================================
# H3 · 复现引擎
# ======================================================================
def _bundle(engine: ReproEngine, **overrides) -> ReproBundle:
    kwargs = dict(
        run_id="run-1",
        code_sha="abc123",
        data_snapshot_id="snap-1",
        config={
            "start_date": "2020-01-01",
            "end_date": "2024-12-31",
            "rebalance": "M",
            "holding_period": 20,
            "cost_model_version": "v3",
            "calendar_version": "cn-v2",
        },
        env_digest="registry/image@sha256:deadbeef",
        random_seed=42,
        cost_model_version="v3",
        risk_model_version="barra-v1",
        calendar_version="cn-v2",
    )
    kwargs.update(overrides)
    return engine.build_bundle(**kwargs)


def test_repro_bundle_contains_five_tuple_plus_extras():
    engine = ReproEngine()
    bundle = _bundle(engine)
    fp = bundle.fingerprint()
    for key in (
        "code_sha",
        "data_snapshot_id",
        "config_hash",
        "env_digest",
        "random_seed",
        "cost_model_version",
        "risk_model_version",
    ):
        assert key in fp
    assert len(bundle.bundle_hash()) == 64


def test_repro_config_hash_requires_key_fields():
    engine = ReproEngine()
    with pytest.raises(ValidationError):
        engine.build_config_hash({"start_date": "2020-01-01"})


def test_repro_rejects_tag_instead_of_digest():
    engine = ReproEngine()
    with pytest.raises(ValidationError):
        _bundle(engine, env_digest="latest")


def test_repro_nondeterministic_requires_reason():
    engine = ReproEngine()
    with pytest.raises(ValidationError) as exc:
        _bundle(engine, nondeterministic=True)
    assert exc.value.reason_code == ReasonCode.NONDETERMINISTIC_UNDECLARED


def test_repro_fingerprint_mismatch_detected():
    engine = ReproEngine()
    a = _bundle(engine)
    b = _bundle(engine, random_seed=43)
    cmp = engine.compare_fingerprints(a, b)
    assert cmp.consistent is False
    assert "random_seed" in cmp.mismatched_items


def test_repro_l1_result_tolerance():
    engine = ReproEngine()
    cmp = engine.compare_results({"sharpe": 2.0}, {"sharpe": 2.0 + 1e-9})
    assert cmp.consistent is True
    cmp2 = engine.compare_results({"sharpe": 2.0}, {"sharpe": 2.1})
    assert cmp2.consistent is False
    assert cmp2.reason_code == ReasonCode.NOT_REPRODUCIBLE


def test_repro_l2_daily_series_tolerance():
    engine = ReproEngine()
    base = [0.001, -0.002, 0.003]
    assert engine.compare_daily_series(base, list(base)).consistent is True
    assert engine.compare_daily_series(base, [0.001, -0.002, 0.0031]).consistent is False
    assert engine.compare_daily_series(base, base[:2]).consistent is False


def test_repro_l3_fill_equality():
    engine = ReproEngine()
    fills = [{"ts": 1, "price": 10.0, "qty": 100}]
    assert engine.compare_fills(fills, [dict(fills[0])]).consistent is True
    assert engine.compare_fills(fills, [{"ts": 1, "price": 10.1, "qty": 100}]).consistent is False


def test_repro_failure_classification():
    assert ReproEngine.classify_failure(1e-12) == "tolerance_ok"
    assert ReproEngine.classify_failure(1e-6) == "P2"
    assert ReproEngine.classify_failure(1e-2) == "P1"


# ======================================================================
# H4 · 试验登记
# ======================================================================
def _register(registry: TrialRegistry, **overrides):
    kwargs = dict(
        hypothesis_id="hyp-1",
        hypothesis_hash="hh-1",
        snapshot_id="snap-1",
        config_hash="cfg-1",
        researcher="R1:alice",
    )
    kwargs.update(overrides)
    return registry.register(**kwargs)


def test_trial_index_is_server_side_monotonic():
    registry = TrialRegistry()
    _register(registry)
    _register(registry)
    _register(registry)
    assert [r.trial_index for r in registry.records] == [1, 2, 3]
    assert registry.total_trials() == 3


def test_failed_trials_count_toward_denominator():
    registry = TrialRegistry()
    _register(registry, outcome=TrialOutcome.FAILED)
    _register(registry, outcome=TrialOutcome.INCONCLUSIVE)
    _register(registry, outcome=TrialOutcome.ABANDONED)
    assert registry.total_trials() == 3
    assert registry.failed_count() == 2


def test_param_scan_counts_each_group():
    registry = TrialRegistry(default_quota=5000)
    registry.register_batch(
        1000,
        hypothesis_id="hyp-1",
        hypothesis_hash="hh",
        snapshot_id="s",
        config_hash="c",
        researcher="R1:alice",
    )
    assert registry.total_trials() == 1000


def test_param_scan_beyond_quota_requires_approval():
    registry = TrialRegistry(default_quota=10)
    with pytest.raises(BudgetExceeded):
        registry.register_batch(
            1000,
            hypothesis_id="hyp-1",
            hypothesis_hash="hh",
            snapshot_id="s",
            config_hash="c",
            researcher="R1:alice",
        )


def test_backfilled_trials_excluded_from_denominator():
    registry = TrialRegistry()
    _register(registry)
    _register(registry, backfilled=True)
    assert registry.total_trials() == 1
    assert registry.total_trials(include_backfilled=True) == 2
    assert registry.backfilled_count() == 1
    assert registry.is_denominator_trustworthy() is False


def test_quota_exhaustion_blocks_and_requires_approval():
    registry = TrialRegistry(default_quota=2)
    _register(registry)
    _register(registry)
    with pytest.raises(BudgetExceeded):
        _register(registry)

    registry.grant_quota_override("R1:alice", "R2:director")
    rec = _register(registry)
    assert rec.trial_index == 3


def test_reconciliation_detects_missing_runs():
    registry = TrialRegistry()
    _register(registry, run_id="run-1")
    ok, missing = registry.reconcile_with_runs(["run-1"])
    assert ok is True and missing == []
    ok, missing = registry.reconcile_with_runs(["run-1", "run-2"])
    assert ok is False and missing == ["run-2"]


def test_hypothesis_hash_is_mandatory():
    registry = TrialRegistry()
    with pytest.raises(ValidationError):
        _register(registry, hypothesis_hash="")
