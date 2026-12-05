"""共享测试夹具。"""

from __future__ import annotations

import pytest

from quant4.harness.permission import PermissionFabric
from quant4.harness.topology import (
    DeploymentTopology,
    PermissionSnapshot,
    reference_topology,
)
from quant4.common.enums import Action, Domain


@pytest.fixture
def fabric() -> PermissionFabric:
    f = PermissionFabric(secret="test-secret")
    f.grant("agent:A1", Domain.RESEARCH, {Action.READ_DATA, Action.WRITE_ARTIFACT, Action.COMPUTE})
    f.grant("agent:A3", Domain.RESEARCH, {Action.READ_DATA, Action.WRITE_ARTIFACT, Action.COMPUTE})
    f.grant("agent:A8", Domain.PROD, {Action.SUBMIT_ORDER})
    f.grant("agent:A8", Domain.PAPER, {Action.SUBMIT_ORDER})
    return f


# ----------------------------------------------------------------------
# 部署拓扑（PRD 9.1 / 15.2 第 4 项）
# ----------------------------------------------------------------------
@pytest.fixture
def signed_topology() -> DeploymentTopology:
    """已签署的合规部署拓扑（PRD 9.1 参考形态）。"""
    return reference_topology().sign(signed_by="test-ciso", signed_at="2026-01-01")


@pytest.fixture
def unsigned_topology() -> DeploymentTopology:
    """未签署的部署拓扑 —— 视为未部署（fail-closed）。"""
    return reference_topology()


# ----------------------------------------------------------------------
# 权限快照（PRD 9.4）
# ----------------------------------------------------------------------
@pytest.fixture
def permission_snapshot_base() -> PermissionSnapshot:
    """基准权限快照。"""
    f = PermissionFabric(secret="test-secret")
    f.grant("agent:A3", Domain.RESEARCH, {Action.READ_DATA, Action.COMPUTE})
    return PermissionSnapshot.capture(
        f,
        snapshot_id="snap-1",
        taken_at="2026-01-01",
        subjects=["agent:A3"],
        domains=list(Domain),
    )
