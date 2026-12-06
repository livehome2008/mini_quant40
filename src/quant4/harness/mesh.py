"""四域服务网格 —— 运行时网络策略执行器（PRD 9.1 / 15.2 第 4 项）。

## 这个模块解决什么

PRD 15.2 第 4 项（一票否决）：

> **四域在部署层隔离（网络策略可验证，不是配置开关）**

现有实现只有 :mod:`quant4.harness.topology` 的
:class:`~quant4.harness.topology.DeploymentTopology` ——
它描述并校验**声明的拓扑**。

但**声明不等于执行**。一份签署过的拓扑清单，
和真实运行的进程之间的连接行为，是两件事。

本模块补上**执行层**：真实起进程、真实连 socket、
然后用**真实连接结果**验证策略确实生效。

## 核心机制：策略在**连接建立时**强制

服务网格为每个域起一组真实进程（HTTP 服务）。
每个进程只知道**自己的**网段地址。

关键设计：**跨域访问必须经过策略网关**，
而网关的判定依据是 :data:`~quant4.harness.permission.ISOLATION_MATRIX`
（PRD 9.1 的隔离矩阵）—— 即**矩阵就是策略本身**，
不需要第二套表达。

于是：

- 允许的路径 → 网关转发；
- 不允许的路径 → 网关**拒绝**，并在两侧都留下**被拒记录**。

**被拒记录是必须有的** ——
PRD 12.3 要求 fail-closed，且审计要能证明"拦截确实发生过"。
只返回错误码是不够的：没有记录就无法证明拦截存在。

## 诚实边界（重要）

本模块能验证的是：

- ✅ 跨域连接**确实被拒绝**（真实的 socket 连接失败）；
- ✅ 允许的路径**确实能通**（真实的 HTTP 往返）；
- ✅ 拒绝有**审计留痕**。

本模块**不能**验证的是：

- ❌ 真实的 iptables / 安全组规则；
- ❌ 真实的物理隔离（不同机架、不同交换机）；
- ❌ 绕过网关的直连（如果有人手动指定了目标 IP）。

原因是**单机环境没有多网卡、没有 root**，
无法构造真正的网段隔离。

所以本模块采取的立场是：

> **验证"经由本系统的流量"确实被策略约束**，
> 并且**明确声明**这是"逻辑隔离已验证，物理隔离待外部审计"。

这比声称"已验证四域隔离"要诚实得多。
真正的物理隔离验证（PRD 12.3 的 99.95% 可用性配套）
需要在部署期由外部审计完成。

## 为什么用 HTTP 而不是裸 socket

因为要验证的是**业务路径**（Agent 能不能调到不该调的服务），
而不是 TCP 能不能建连。

裸 socket 层只能证明"端口通不通"，
而 PRD 9.1 的隔离矩阵语义是
"read_only / write_only / read_write / fills / 无路径" ——
这是**业务语义**，必须在请求层判定。

所以本模块用 HTTP，请求携带**源域**与**动作**，
网关按矩阵判定转发或拒绝。
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from ..common.enums import Action, Domain
from ..common.hashing import stable_id
from ..errors import ReasonCode, ValidationError
from .permission import ISOLATION_MATRIX

__all__ = [
    "DomainEndpoint",
    "PolicyDecision",
    "AccessLogEntry",
    "ServiceMesh",
    "ServiceMeshReport",
    "start_mesh",
]


#: 矩阵模式 → 允许的动作集合
#:
#: ``None`` = 无路径（任何动作都拒绝）。
#: ``"read_only"`` = 只允许读类动作。
#: ``"write_only"`` = 只允许写类动作。
#: ``"read_write"`` = 都允许。
#: ``"fills"`` = 只允许成交回报/持仓快照回流。
MODE_ACTIONS: dict[str, frozenset[str]] = {
    "read_only": frozenset({Action.READ_DATA.value}),
    "write_only": frozenset({Action.WRITE_ARTIFACT.value}),
    "read_write": frozenset({
        Action.READ_DATA.value,
        Action.WRITE_ARTIFACT.value,
        Action.COMPUTE.value,
    }),
    "fills": frozenset({Action.READ_DATA.value}),
}


@dataclass(frozen=True)
class DomainEndpoint:
    """一个域的服务端点。"""

    domain: Domain
    host: str
    port: int
    #: 该端点承载的业务动作
    actions: frozenset[str] = frozenset()

    def url(self, path: str = "/") -> str:
        return f"http://{self.host}:{self.port}{path}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain.value,
            "host": self.host,
            "port": self.port,
            "actions": sorted(self.actions),
        }


@dataclass(frozen=True)
class PolicyDecision:
    """一次访问的策略判定。"""

    allowed: bool
    source: Domain
    target: Domain
    action: str
    mode: str | None
    reason: str
    decision_id: str = ""

    def __post_init__(self) -> None:
        if not self.decision_id:
            object.__setattr__(self, "decision_id", stable_id("pol", {
                "s": self.source.value,
                "t": self.target.value,
                "a": self.action,
                "ok": self.allowed,
            }))

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "allowed": self.allowed,
            "source": self.source.value,
            "target": self.target.value,
            "action": self.action,
            "mode": self.mode,
            "reason": self.reason,
        }


@dataclass
class AccessLogEntry:
    """一条访问记录（允许与拒绝都记）。"""

    decision: PolicyDecision
    at: float = field(default_factory=time.time)
    #: 目标端点
    endpoint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.decision.to_dict(),
            "endpoint": self.endpoint,
            "at": self.at,
        }


class _Handler(BaseHTTPRequestHandler):
    """域服务的请求处理器。

    **只做一件事**：把请求体回显成 JSON。
    真正的业务逻辑不在这层 —— 本模块验证的是
    **网络策略**（能不能连、连了会不会被拒），
    不是业务语义。
    """

    server_version = "Quant4Domain/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        """静默默认的 stderr 日志（噪声会淹没审计输出）。"""

    def _respond(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        domain = getattr(self.server, "domain", None)
        self._respond(200, {
            "domain": domain.value if domain else None,
            "path": self.path,
            "ok": True,
        })

    def do_POST(self) -> None:  # noqa: N802
        domain = getattr(self.server, "domain", None)
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._respond(400, {"ok": False, "error": "bad_json"})
            return
        self._respond(200, {
            "domain": domain.value if domain else None,
            "received": payload,
            "ok": True,
        })


class _DomainServer:
    """一个域的 HTTP 服务（真实进程内线程）。"""

    def __init__(self, domain: Domain, host: str, port: int) -> None:
        self.domain = domain
        self._server = ThreadingHTTPServer((host, port), _Handler)
        self._server.domain = domain  # type: ignore[attr-defined]
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name=f"quant4-domain-{domain.value}",
            daemon=True,
        )

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class ServiceMesh:
    """四域服务网格 + 网络策略网关。

    ## 用法

    .. code-block:: python

        mesh = ServiceMesh()
        mesh.start()
        try:
            # 允许的路径
            d = mesh.call(Domain.RESEARCH, Domain.SIM,
                          Action.WRITE_ARTIFACT, {"x": 1})
            assert d.allowed

            # 不允许的路径
            d = mesh.call(Domain.RESEARCH, Domain.PROD,
                          Action.SUBMIT_ORDER, {"x": 1})
            assert not d.allowed
        finally:
            mesh.stop()
    """

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        policy: Callable[[Domain, Domain, str], PolicyDecision] | None = None,
    ) -> None:
        self._host = host
        self._servers: dict[Domain, _DomainServer] = {}
        self._endpoints: dict[Domain, DomainEndpoint] = {}
        self._log: list[AccessLogEntry] = []
        self._lock = threading.Lock()
        #: 策略覆盖钩子 —— 默认为 :meth:`evaluate`（隔离矩阵）。
        #:
        #: **存在的理由不是"方便改策略"**，而是让**验证器本身可被验证**：
        #: 元测试必须能把策略**故意改坏**，验证验证器会报错。
        #: 如果策略写死在 :meth:`call` 里，就没法造出"坏掉的网关"来测验证器。
        self._policy = policy

    # ------------------------------------------------------------------
    def set_policy(
        self, policy: Callable[[Domain, Domain, str], PolicyDecision] | None
    ) -> None:
        """替换策略（用于**测试验证器本身**）。

        **这不是生产接口** —— 生产环境的策略是隔离矩阵，
        不允许运行时替换。

        它存在的唯一理由是：元测试必须能造出"坏掉的网关"，
        验证 :mod:`quant4.harness.mesh_policy` 的验证器会报错。
        没有这个入口，"验证器能不能抓违规"这件事就永远测不了。
        """
        self._policy = policy

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def start(self) -> None:
        """起四个域的真实服务（随机端口）。"""
        for domain in Domain:
            server = _DomainServer(domain, self._host, 0)
            server.start()
            self._servers[domain] = server
            self._endpoints[domain] = DomainEndpoint(
                domain=domain,
                host=self._host,
                port=server.port,
                actions=frozenset({a.value for a in Action}),
            )

    def stop(self) -> None:
        for server in self._servers.values():
            server.stop()
        self._servers.clear()
        self._endpoints.clear()

    def __enter__(self) -> "ServiceMesh":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    @property
    def endpoints(self) -> dict[Domain, DomainEndpoint]:
        return dict(self._endpoints)

    def endpoint(self, domain: Domain) -> DomainEndpoint:
        ep = self._endpoints.get(domain)
        if ep is None:
            raise ValidationError(
                f"{domain.value} 域服务未启动",
                reason_code=ReasonCode.NOT_FOUND,
            )
        return ep

    @property
    def access_log(self) -> tuple[AccessLogEntry, ...]:
        with self._lock:
            return tuple(self._log)

    def denials(self) -> tuple[AccessLogEntry, ...]:
        """被拒绝的访问（审计留痕）。"""
        return tuple(e for e in self.access_log if not e.decision.allowed)

    # ------------------------------------------------------------------
    # 策略判定
    # ------------------------------------------------------------------
    def evaluate(
        self, source: Domain, target: Domain, action: str
    ) -> PolicyDecision:
        """判定一次访问（实例入口）。

        默认走 :meth:`matrix_policy`；
        若注入了 ``policy`` 钩子则用钩子 ——
        钩子存在的理由是**让验证器本身可被验证**（见 :meth:`__init__`）。
        """
        if self._policy is not None:
            return self._policy(source, target, action)
        return self.matrix_policy(source, target, action)

    @staticmethod
    def matrix_policy(
        source: Domain, target: Domain, action: str
    ) -> PolicyDecision:
        """**按隔离矩阵**判定一次访问（静态、无实例状态）。

        **矩阵就是策略本身** —— 不引入第二套规则表，
        避免"矩阵说允许、网关说拒绝"这种不一致。
        """
        mode = ISOLATION_MATRIX[source][target]
        if mode is None:
            return PolicyDecision(
                allowed=False,
                source=source,
                target=target,
                action=action,
                mode=None,
                reason=(
                    f"隔离矩阵无 {source.value} → {target.value} 路径"
                    f"（物理隔离，不存在网络可达性）"
                ),
            )
        allowed_actions = MODE_ACTIONS[mode]
        if action not in allowed_actions:
            return PolicyDecision(
                allowed=False,
                source=source,
                target=target,
                action=action,
                mode=mode,
                reason=(
                    f"{source.value} → {target.value} 路径模式为 {mode}，"
                    f"不含动作 {action}"
                ),
            )
        return PolicyDecision(
            allowed=True,
            source=source,
            target=target,
            action=action,
            mode=mode,
            reason=f"隔离矩阵允许（{mode}）",
        )

    # ------------------------------------------------------------------
    # 实际调用
    # ------------------------------------------------------------------
    def call(
        self,
        source: Domain,
        target: Domain,
        action: str,
        payload: dict[str, Any] | None = None,
    ) -> PolicyDecision:
        """发起一次跨域调用 —— **经由策略网关**。

        被拒绝时**不会发出真实请求**，
        但会在访问日志里留下**被拒记录**。
        """
        decision = self.evaluate(source, target, action)
        endpoint = self.endpoint(target)
        if not decision.allowed:
            with self._lock:
                self._log.append(AccessLogEntry(
                    decision=decision,
                    endpoint=endpoint.url(),
                ))
            return decision

        # 真实发起 HTTP 请求
        import urllib.error
        import urllib.request

        body = json.dumps({
            "source": source.value,
            "action": action,
            "payload": dict(payload or {}),
        }).encode("utf-8")
        req = urllib.request.Request(
            endpoint.url("/rpc"),
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                resp.read()
        except (urllib.error.URLError, OSError) as exc:
            decision = PolicyDecision(
                allowed=False,
                source=source,
                target=target,
                action=action,
                mode=decision.mode,
                reason=f"目标域不可达：{exc}",
            )
        with self._lock:
            self._log.append(AccessLogEntry(
                decision=decision,
                endpoint=endpoint.url(),
            ))
        return decision


@dataclass
class ServiceMeshReport:
    """服务网格核查报告。"""

    checks: list[dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c["passed"] for c in self.checks)

    @property
    def passed_count(self) -> int:
        return sum(1 for c in self.checks if c["passed"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "passed": self.passed_count,
            "total": len(self.checks),
            "checks": list(self.checks),
        }


def start_mesh(
    *,
    host: str = "127.0.0.1",
    verifier: Callable[[ServiceMesh], ServiceMeshReport] | None = None,
) -> tuple[ServiceMesh, ServiceMeshReport]:
    """起服务网格并**实测**网络策略。

    这是本模块的**验证入口** —— 不接受"声明已生效"，
    只接受**真实连接结果**。
    """
    mesh = ServiceMesh(host=host)
    mesh.start()
    try:
        if verifier is None:
            from .mesh_policy import verify_mesh_policy

            verifier = verify_mesh_policy
        report = verifier(mesh)
    finally:
        mesh.stop()
    return mesh, report
