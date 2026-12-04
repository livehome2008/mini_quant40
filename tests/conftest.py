"""共享测试夹具。"""

from __future__ import annotations

import pytest

from quant4.harness.permission import PermissionFabric
from quant4.common.enums import Action, Domain


@pytest.fixture
def fabric() -> PermissionFabric:
    f = PermissionFabric(secret="test-secret")
    f.grant("agent:A1", Domain.RESEARCH, {Action.READ_DATA, Action.WRITE_ARTIFACT, Action.COMPUTE})
    f.grant("agent:A3", Domain.RESEARCH, {Action.READ_DATA, Action.WRITE_ARTIFACT, Action.COMPUTE})
    f.grant("agent:A8", Domain.PROD, {Action.SUBMIT_ORDER})
    f.grant("agent:A8", Domain.PAPER, {Action.SUBMIT_ORDER})
    return f
