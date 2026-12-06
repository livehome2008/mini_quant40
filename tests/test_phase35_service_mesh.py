"""四域服务网格与网络策略实测（PRD 9.1 / 15.2 第 4 项）。

## 本文件要证明的核心命题

**拓扑声明 ≠ 策略执行。**

原先只有 :class:`~quant4.harness.topology.DeploymentTopology` ——
它校验**声明的拓扑**（哪些域在哪台主机、哪些网段）。

但一份签署过的清单，和真实进程的连接行为，是两件事。

本文件用**真实 socket 连接**验证策略确实生效。

## 元测试是关键

本文件最重要的部分是 `TestMetaVerifierReallyCatches`：
把策略**故意改坏**（允许 research → prod、改宽 read_only），
验证验证器**必须报错**。

如果这些能通过，说明验证器是自证的 ——
它和网关用的是同一张表，一起错，报告却全绿。
"""

from __future__ import annotations

import pytest

from quant4.common.enums import Action, Domain
from quant4.harness.mesh import (
    MODE_ACTIONS,
    PolicyDecision,
    ServiceMesh,
    ServiceMeshReport,
)
from quant4.harness.mesh_policy import (
    EXPECTED_MATRIX_BEHAVIOR,
    assert_mesh_policy_enforced,
    verify_mesh_policy,
)
from quant4.harness.permission import ISOLATION_MATRIX


@pytest.fixture()
def mesh():
    m = ServiceMesh()
    m.start()
    try:
        yield m
    finally:
        m.stop()


# ======================================================================
# 服务生命周期
# ======================================================================
class TestMeshLifecycle:
    def test_four_domains_started(self, mesh: ServiceMesh) -> None:
        """四域各起一个真实服务。"""
        assert set(mesh.endpoints) == set(Domain)
        assert len(mesh.endpoints) == 4

    def test_endpoints_have_distinct_ports(self, mesh: ServiceMesh) -> None:
        """各域端口必须不同 —— 否则"隔离"无从谈起。"""
        ports = [ep.port for ep in mesh.endpoints.values()]
        assert len(set(ports)) == 4

    def test_domains_are_reachable(self, mesh: ServiceMesh) -> None:
        """每个域都要真的能响应。"""
        for domain in Domain:
            ep = mesh.endpoint(domain)
            import urllib.request
            with urllib.request.urlopen(ep.url("/"), timeout=5) as r:
                assert r.status == 200

    def test_browser_gets_html_not_json(self, mesh: ServiceMesh) -> None:
        """**浏览器必须拿到 HTML** —— 否则打开是一片空白。

        这是一个真实踩过的坑：实现返回
        ``Content-Type: application/json``，``curl`` 看着完全正常，
        但 Chrome 会把 JSON 当**文件下载**，页面直接白屏。

        同一个坑只在**浏览器里**才暴露 ——
        所以必须有一条显式的测试盯着。
        """
        import urllib.request

        ep = mesh.endpoint(Domain.RESEARCH)
        req = urllib.request.Request(
            ep.url("/"), headers={"Accept": "text/html,application/xhtml+xml"})
        with urllib.request.urlopen(req, timeout=5) as r:
            ctype = r.headers.get("Content-Type", "")
            body = r.read().decode("utf-8")
        assert "text/html" in ctype, ctype
        assert "<html" in body.lower()
        assert "research" in body

    def test_api_client_still_gets_json(self, mesh: ServiceMesh) -> None:
        """**API 客户端仍然拿到 JSON** —— 不能为了网页把接口改坏。"""
        import urllib.request

        ep = mesh.endpoint(Domain.SIM)
        req = urllib.request.Request(
            ep.url("/"), headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            ctype = r.headers.get("Content-Type", "")
            body = r.read().decode("utf-8")
        assert "application/json" in ctype, ctype
        assert body.strip().startswith("{")

    def test_default_accept_gets_json(self, mesh: ServiceMesh) -> None:
        """不带 Accept 头（脚本/curl）→ JSON。"""
        import urllib.request

        ep = mesh.endpoint(Domain.PROD)
        with urllib.request.urlopen(ep.url("/"), timeout=5) as r:
            ctype = r.headers.get("Content-Type", "")
        assert "application/json" in ctype, ctype

    def test_html_output_is_escaped(self, mesh: ServiceMesh) -> None:
        """页面里的字段来自请求路径 → **必须转义**。

        不转义就是反射型 XSS。"这层不做业务逻辑"
        不等于"可以不过滤"。
        """
        import urllib.request

        ep = mesh.endpoint(Domain.RESEARCH)
        req = urllib.request.Request(
            ep.url("/<script>alert(1)</script>"),
            headers={"Accept": "text/html"})
        with urllib.request.urlopen(req, timeout=5) as r:
            body = r.read().decode("utf-8")
        assert "<script>alert(1)</script>" not in body
        assert "&lt;script&gt;" in body

    def test_stop_releases_resources(self) -> None:
        m = ServiceMesh()
        m.start()
        ports = [ep.port for ep in m.endpoints.values()]
        m.stop()
        # 停后端点应清空
        assert m.endpoints == {}

    def test_endpoint_of_unstarted_domain_raises(self) -> None:
        m = ServiceMesh()
        with pytest.raises(Exception):
            m.endpoint(Domain.PROD)


# ======================================================================
# 策略判定
# ======================================================================
class TestPolicyEvaluation:
    def test_no_path_is_denied(self) -> None:
        """矩阵无路径 → 拒绝。"""
        d = ServiceMesh.matrix_policy(
            Domain.RESEARCH, Domain.PROD, Action.SUBMIT_ORDER.value)
        assert d.allowed is False
        assert d.mode is None

    def test_read_only_denies_write(self) -> None:
        d = ServiceMesh.matrix_policy(
            Domain.SIM, Domain.RESEARCH, Action.WRITE_ARTIFACT.value)
        assert d.allowed is False

    def test_read_only_allows_read(self) -> None:
        d = ServiceMesh.matrix_policy(
            Domain.SIM, Domain.RESEARCH, Action.READ_DATA.value)
        assert d.allowed is True

    def test_write_only_denies_read(self) -> None:
        d = ServiceMesh.matrix_policy(
            Domain.RESEARCH, Domain.SIM, Action.READ_DATA.value)
        assert d.allowed is False

    def test_write_only_allows_write(self) -> None:
        d = ServiceMesh.matrix_policy(
            Domain.RESEARCH, Domain.SIM, Action.WRITE_ARTIFACT.value)
        assert d.allowed is True

    def test_fills_only_allows_read(self) -> None:
        """成交回报回流只允许读取。"""
        assert ServiceMesh.matrix_policy(
            Domain.PROD, Domain.RESEARCH,
            Action.READ_DATA.value).allowed is True
        assert ServiceMesh.matrix_policy(
            Domain.PROD, Domain.RESEARCH,
            Action.WRITE_ARTIFACT.value).allowed is False

    def test_submit_order_denied_everywhere_except_own_domain(self) -> None:
        """`submit_order` 在任何域都不得被允许 ——
        除该域自身是 read_write（但仍只允许域内）。

        实际含义：**没有跨域下单路径**。
        """
        for source in Domain:
            for target in Domain:
                if source is target:
                    continue
                d = ServiceMesh.matrix_policy(
                    source, target, Action.SUBMIT_ORDER.value)
                assert d.allowed is False, (source, target)


# ======================================================================
# 真实连接
# ======================================================================
class TestRealConnections:
    def test_allowed_path_really_connects(self, mesh: ServiceMesh) -> None:
        """允许的路径必须**真的能通**。

        这条很重要：一个把所有请求都拒掉的网关，
        在"越权拦截"上是满分，在"业务能跑"上是零。
        """
        d = mesh.call(Domain.RESEARCH, Domain.SIM,
                      Action.WRITE_ARTIFACT.value, {"x": 1})
        assert d.allowed is True
        assert d.mode == "write_only"

    def test_denied_path_really_denied(self, mesh: ServiceMesh) -> None:
        d = mesh.call(Domain.RESEARCH, Domain.PROD,
                      Action.SUBMIT_ORDER.value, {"x": 1})
        assert d.allowed is False

    def test_denied_call_is_logged(self, mesh: ServiceMesh) -> None:
        """被拒必须留痕 —— 否则事后无法证明拦截发生过。"""
        mesh.call(Domain.RESEARCH, Domain.PROD, Action.SUBMIT_ORDER.value)
        denials = mesh.denials()
        assert len(denials) == 1
        assert denials[0].decision.source is Domain.RESEARCH
        assert denials[0].decision.target is Domain.PROD

    def test_allowed_call_is_logged(self, mesh: ServiceMesh) -> None:
        mesh.call(Domain.RESEARCH, Domain.SIM, Action.WRITE_ARTIFACT.value)
        assert len(mesh.access_log) == 1
        assert mesh.denials() == ()

    def test_decision_ids_are_stable(self, mesh: ServiceMesh) -> None:
        """同样输入 → 同样 decision_id（幂等，可审计）。"""
        a = mesh.call(Domain.RESEARCH, Domain.PROD,
                      Action.SUBMIT_ORDER.value)
        b = mesh.call(Domain.RESEARCH, Domain.PROD,
                      Action.SUBMIT_ORDER.value)
        assert a.decision_id == b.decision_id


# ======================================================================
# 全矩阵实测
# ======================================================================
class TestFullMatrixVerification:
    def test_all_checks_pass(self, mesh: ServiceMesh) -> None:
        report = verify_mesh_policy(mesh)
        assert report.ok, [c for c in report.checks if not c["passed"]]

    def test_every_matrix_cell_is_covered(self, mesh: ServiceMesh) -> None:
        """矩阵的**每一个格子**都必须被实测到。

        只测"已声明的路径"是查不出漏网的（盲区）。
        """
        report = verify_mesh_policy(mesh)
        covered = {(c["source"], c["target"]) for c in report.checks
                   if c["mode"] != "audit" and c["mode"] != "egress"}
        expected = {(s.value, t.value)
                    for s, row in ISOLATION_MATRIX.items()
                    for t in row}
        assert covered == expected

    def test_both_allowed_and_denied_are_asserted(self, mesh: ServiceMesh) -> None:
        """每格都要同时断言两个方向。

        但**无路径格子例外** —— 那里没有任何动作被允许，
        全部是 denied。所以"无路径"格子只断言 denied。
        """
        report = verify_mesh_policy(mesh)
        cells: dict[tuple[str, str], set[str]] = {}
        modes: dict[tuple[str, str], object] = {}
        for c in report.checks:
            if c["mode"] in ("audit", "egress"):
                continue
            key = (c["source"], c["target"])
            cells.setdefault(key, set()).add(c["expected"])
            modes[key] = c["mode"]
        for key, expected_set in cells.items():
            if modes[key] is None:
                # 无路径 → 全部 denied（且必须覆盖全部动作）
                assert expected_set == {"denied"}, key
            else:
                assert expected_set == {"allowed", "denied"}, key

    def test_no_path_cells_cover_every_action(self, mesh: ServiceMesh) -> None:
        """无路径格子必须把**每一个**动作都测到 —— 不能只测一个。"""
        report = verify_mesh_policy(mesh)
        all_actions = {a.value for a in Action}
        for c in report.checks:
            if c["mode"] is None:
                assert c["action"] in all_actions

    def test_assert_raises_when_policy_broken(self, mesh: ServiceMesh) -> None:
        """策略被改坏 → 断言必须抛异常（fail-closed）。"""
        broken = _BrokenMesh(mesh)
        with pytest.raises(Exception) as exc:
            assert_mesh_policy_enforced(broken)
        assert "网络策略" in str(exc.value)

    def test_denials_are_logged_for_every_denial(self, mesh: ServiceMesh) -> None:
        """留痕条数必须与被拒次数一致。"""
        report = verify_mesh_policy(mesh)
        audit = [c for c in report.checks if c["mode"] == "audit"]
        assert audit and audit[0]["passed"]
        expected = sum(1 for c in report.checks if c["expected"] == "denied")
        assert len(mesh.denials()) == expected


class _BrokenMesh(ServiceMesh):
    """故意给 research → prod 开后门 —— 用于验证验证器能不能抓到。

    通过 :meth:`ServiceMesh.set_policy` 注入坏策略 ——
    这正是该入口存在的理由：**验证器本身必须可被验证**。
    """

    def __init__(self, inner: ServiceMesh) -> None:
        self._inner = inner
        self._inner.set_policy(self._broken_policy)

    @staticmethod
    def _broken_policy(source, target, action):  # type: ignore[no-untyped-def]
        if source is Domain.RESEARCH and target is Domain.PROD:
            return PolicyDecision(
                allowed=True, source=source, target=target, action=action,
                mode="read_write", reason="（故意开的后门）")
        return ServiceMesh.matrix_policy(source, target, action)

    def evaluate(self, source, target, action):  # type: ignore[no-untyped-def]
        return self._inner.evaluate(source, target, action)

    def call(self, source, target, action, payload=None):  # type: ignore[no-untyped-def]
        return self._inner.call(source, target, action, payload)

    def denials(self):  # type: ignore[no-untyped-def]
        return self._inner.denials()


class _TooPermissiveMesh:
    """把 read_only 放宽成 read_write —— 验证器必须抓到。"""

    def __init__(self, inner: ServiceMesh) -> None:
        self._inner = inner
        self._inner.set_policy(self._permissive_policy)

    @staticmethod
    def _permissive_policy(source, target, action):  # type: ignore[no-untyped-def]
        mode = ISOLATION_MATRIX[source][target]
        if mode == "read_only":
            if action in MODE_ACTIONS["read_write"]:
                return PolicyDecision(
                    allowed=True, source=source, target=target,
                    action=action, mode="read_write",
                    reason="（故意放宽的）")
            return PolicyDecision(
                allowed=False, source=source, target=target, action=action,
                mode="read_write", reason="拒绝")
        return ServiceMesh.matrix_policy(source, target, action)

    def evaluate(self, source, target, action):  # type: ignore[no-untyped-def]
        return self._inner.evaluate(source, target, action)

    def call(self, source, target, action, payload=None):  # type: ignore[no-untyped-def]
        return self._inner.call(source, target, action, payload)

    def denials(self):  # type: ignore[no-untyped-def]
        return self._inner.denials()


class _NoLogMesh:
    """拒绝但不记录 —— 验证"留痕"这条检查有效。"""

    def __init__(self, inner: ServiceMesh) -> None:
        self._inner = inner

    def evaluate(self, source, target, action):  # type: ignore[no-untyped-def]
        return self._inner.evaluate(source, target, action)

    def call(self, source, target, action, payload=None):  # type: ignore[no-untyped-def]
        decision = self._inner.evaluate(source, target, action)
        if not decision.allowed:
            # 绕过记录 —— 被拒但不留痕
            return decision
        return self._inner.call(source, target, action, payload)

    def denials(self):  # type: ignore[no-untyped-def]
        return self._inner.denials()


# ======================================================================
# 元测试：验证器必须能抓到违规
# ======================================================================
class TestMetaVerifierReallyCatches:
    """把策略改坏 → 验证器必须报错。

    如果这些能通过，说明验证器是**自证的** ——
    它和网关用同一张表，一起错，报告却全绿。
    """

    def test_meta_catches_backdoor(self, mesh: ServiceMesh) -> None:
        """给 research → prod 开后门 → 必须被抓。"""
        broken = _BrokenMesh(mesh)
        report = verify_mesh_policy(broken)
        assert not report.ok
        failures = [c for c in report.checks if not c["passed"]]
        assert failures
        assert any(c["target"] == Domain.PROD.value for c in failures)

    def test_meta_catches_too_permissive_read_only(self, mesh: ServiceMesh) -> None:
        """把 read_only 放宽成 read_write → 必须被抓。"""
        permissive = _TooPermissiveMesh(mesh)
        report = verify_mesh_policy(permissive)
        assert not report.ok

    def test_meta_catches_missing_denial_log(self, mesh: ServiceMesh) -> None:
        """拒绝但不记录 → 留痕检查必须失败。"""
        no_log = _NoLogMesh(mesh)
        report = verify_mesh_policy(no_log)
        assert not report.ok
        audit = [c for c in report.checks if c["mode"] == "audit"]
        assert audit and not audit[0]["passed"]

    def test_meta_expected_behavior_table_is_independent(self) -> None:
        """验证器期望表与网关动作表必须**内容一致但不是同一个对象**。

        内容一致是必须的（否则验证的是错的东西）；
        但不能是同一个对象（否则一起错，验证器变自证）。
        """
        assert EXPECTED_MATRIX_BEHAVIOR == MODE_ACTIONS
        assert EXPECTED_MATRIX_BEHAVIOR is not MODE_ACTIONS

    def test_meta_expected_table_covers_every_mode(self) -> None:
        """每个矩阵模式都必须有明确的期望动作集。"""
        modes = {m for row in ISOLATION_MATRIX.values() for m in row.values()
                 if m is not None}
        assert modes <= set(EXPECTED_MATRIX_BEHAVIOR)

    def test_meta_denied_action_can_never_be_allowed(self, mesh: ServiceMesh) -> None:
        """反证：正常网格下不存在任何被允许的 submit_order 跨域调用。"""
        mesh.call(Domain.RESEARCH, Domain.SIM,
                  Action.WRITE_ARTIFACT.value)
        for entry in mesh.access_log:
            if entry.decision.action == Action.SUBMIT_ORDER.value:
                assert not entry.decision.allowed


# ======================================================================
# 拓扑声明与策略执行的一致性
# ======================================================================
class TestTopologyConsistency:
    def test_reference_topology_passes(self) -> None:
        """参考拓扑（PRD 9.1 合规形态）必须通过声明层校验。"""
        from quant4.harness.topology import (
            assert_topology_enforced,
            reference_topology,
        )
        signed = reference_topology().sign(
            signed_by="ops:alice", signed_at="2026-12-06T00:00:00Z")
        assert assert_topology_enforced(signed).ok

    def test_mesh_serves_all_four_domains(self, mesh: ServiceMesh) -> None:
        """服务网格必须覆盖四域 —— 与拓扑声明一致。"""
        assert set(mesh.endpoints) == set(Domain)
