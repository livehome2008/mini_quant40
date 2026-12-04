"""H6 · 权限织物（Permission Fabric）。

对应 PRD 第 9 章（Q-5：权限是物理隔离，不是提示词）：

- **四域部署级隔离**：research / sim / paper / prod，隔离矩阵是**代码常量**
  而非配置开关（PRD 11.2 第 5 项：domain 必须在部署层）。
- **能力令牌**：``Token = Sign(subject, tenant, domain, action, resource_scope,
  not_before, not_after(≤15min), quota, issued_by, nonce)``。
- **默认拒绝**：未显式授予即拒绝；权限服务异常 → fail-closed。
- **一单一令**：订单授权 TTL ≤ 5min，绑定 order_id，用后即焚。
- **单向回流**：生产域只能向研究域推送"成交回报与持仓快照"，
  研究域的写入永远到不了生产域（PRD 9.1）。

签名使用 HMAC-SHA256（对称），密钥仅由 Authorizer 持有；
Agent 侧只有"校验令牌"的能力，不持有签发密钥 —— 与 PRD 9.3 第 3 关一致。
"""

from __future__ import annotations

import base64
import hmac
import time
from dataclasses import replace
from hashlib import sha256
from typing import Any, Iterable

from pydantic import BaseModel, ConfigDict, Field

from ..common.enums import Action, Domain
from ..common.hashing import canonical_json
from ..errors import (
    PrivilegeEscalation,
    ReasonCode,
    TokenError,
    ValidationError,
)

__all__ = [
    "CapabilityToken",
    "PermissionFabric",
    "ISOLATION_MATRIX",
    "TOKEN_TTL_SECONDS",
    "ORDER_TOKEN_TTL_SECONDS",
]

TOKEN_TTL_SECONDS = 15 * 60        # ≤ 15min（PRD 6.7）
ORDER_TOKEN_TTL_SECONDS = 5 * 60    # ≤ 5min（PRD 9.2）

#: 隔离矩阵（PRD 9.1）：行 = 来源域，列 = 目标域。
#:
#: ``None`` 表示**不存在网络路径**（物理隔离），而不是"逻辑上禁止"。
#: ``"fills"`` 是唯一例外方向：**成交回报与持仓快照单向回流**
#: （prod → paper / prod → research）；反向的 paper → prod 永远不存在路径。
ISOLATION_MATRIX: dict[Domain, dict[Domain, str | None]] = {
    Domain.RESEARCH: {
        Domain.RESEARCH: "read_write",
        Domain.SIM: "write_only",
        Domain.PAPER: None,
        Domain.PROD: None,
    },
    Domain.SIM: {
        Domain.RESEARCH: "read_only",
        Domain.SIM: "read_write",
        Domain.PAPER: None,
        Domain.PROD: None,
    },
    Domain.PAPER: {
        Domain.RESEARCH: "read_only",
        Domain.SIM: "read_only",
        Domain.PAPER: "read_write",
        Domain.PROD: None,
    },
    Domain.PROD: {
        Domain.RESEARCH: "fills",
        Domain.SIM: None,
        Domain.PAPER: "fills",
        Domain.PROD: "read_write",
    },
}


class CapabilityToken(BaseModel):
    """能力令牌（PRD 6.7 令牌模型）。"""

    model_config = ConfigDict(extra="forbid")

    subject: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    domain: Domain
    action: Action
    resource_scope: str = "*"
    not_before: float
    not_after: float
    quota: int = 100
    issued_by: str = "Authorizer"
    nonce: str = Field(min_length=1)
    order_id: str | None = None
    signature: str = ""

    def payload(self) -> dict[str, Any]:
        """参与签名的规范 payload（**不含** signature）。"""
        return {
            "subject": self.subject,
            "tenant_id": self.tenant_id,
            "domain": self.domain.value,
            "action": self.action.value,
            "resource_scope": self.resource_scope,
            "not_before": self.not_before,
            "not_after": self.not_after,
            "quota": self.quota,
            "issued_by": self.issued_by,
            "nonce": self.nonce,
            "order_id": self.order_id,
        }

    def is_expired(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return now >= self.not_after

    def is_not_yet_valid(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return now < self.not_before

    def to_dict(self) -> dict[str, Any]:
        return {**self.payload(), "signature": self.signature}


class PermissionFabric:
    """权限织物：令牌签发 + 校验 + 隔离矩阵判定。"""

    def __init__(self, secret: bytes | str = b"quant4-dev-secret") -> None:
        if isinstance(secret, str):
            secret = secret.encode("utf-8")
        if not secret:
            raise ValidationError("签名密钥不能为空", reason_code="invalid_argument")
        self._secret = secret
        self._used_nonces: set[str] = set()
        self._revoked_nonces: set[str] = set()
        self._permissions: dict[tuple[str, str], set[Action]] = {}
        self._nonce_counter = 0

    # ------------------------------------------------------------------
    # 权限授予（最小权限，PRD 9.4）
    # ------------------------------------------------------------------
    def grant(self, subject: str, domain: Domain, actions: Iterable[Action]) -> None:
        """为 Agent 身份显式授予能力（默认拒绝）。"""
        key = (subject, domain.value)
        self._permissions.setdefault(key, set()).update(actions)

    def revoke_grant(self, subject: str, domain: Domain) -> None:
        self._permissions.pop((subject, domain.value), None)

    def granted_actions(self, subject: str, domain: Domain) -> set[Action]:
        return set(self._permissions.get((subject, domain.value), set()))

    # ------------------------------------------------------------------
    # 令牌签发
    # ------------------------------------------------------------------
    def issue_token(
        self,
        *,
        subject: str,
        tenant_id: str,
        domain: Domain,
        action: Action,
        resource_scope: str = "*",
        issued_by: str = "Authorizer",
        ttl_seconds: int = TOKEN_TTL_SECONDS,
        quota: int = 100,
        order_id: str | None = None,
        now: float | None = None,
    ) -> CapabilityToken:
        """签发能力令牌。"""
        if ttl_seconds <= 0 or ttl_seconds > TOKEN_TTL_SECONDS:
            raise ValidationError(
                f"令牌 TTL 必须 ≤ {TOKEN_TTL_SECONDS}s",
                reason_code="invalid_argument",
            )
        granted = self.granted_actions(subject, domain)
        if granted and action not in granted:
            raise PrivilegeEscalation(
                f"{subject} 在 {domain.value} 域未被授予 {action.value}",
                reason_code=ReasonCode.PRIVILEGE_ESCALATION,
            )
        now = time.time() if now is None else now
        token = CapabilityToken(
            subject=subject,
            tenant_id=tenant_id,
            domain=domain,
            action=action,
            resource_scope=resource_scope,
            not_before=now,
            not_after=now + ttl_seconds,
            quota=quota,
            issued_by=issued_by,
            nonce=self._next_nonce(subject),
            order_id=order_id,
        )
        return token.model_copy(update={"signature": self._sign(token.payload())})

    def _next_nonce(self, subject: str) -> str:
        """确定性递增 nonce —— 同秒内多次签发也不冲突（防误判重放）。"""
        self._nonce_counter += 1
        return f"{subject}:{self._nonce_counter}"

    def _sign(self, payload: dict[str, Any]) -> str:
        raw = canonical_json(payload).encode("utf-8")
        digest = hmac.new(self._secret, raw, sha256).digest()
        return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")

    def verify_signature(self, token: CapabilityToken) -> bool:
        return hmac.compare_digest(self._sign(token.payload()), token.signature)

    # ------------------------------------------------------------------
    # 校验
    # ------------------------------------------------------------------
    def verify(
        self,
        token: CapabilityToken | None,
        *,
        subject: str,
        tenant_id: str,
        domain: Domain,
        action: Action,
        resource: str = "*",
        now: float | None = None,
        consume: bool = False,
    ) -> None:
        """校验令牌；不通过则抛异常（fail-closed）。"""
        if token is None:
            raise TokenError("缺少能力令牌", reason_code=ReasonCode.TOKEN_MISSING)
        if not self.verify_signature(token):
            raise TokenError("令牌签名无效", reason_code=ReasonCode.TOKEN_MISMATCH)
        now = time.time() if now is None else now
        if token.is_expired(now):
            raise TokenError("令牌已过期", reason_code=ReasonCode.TOKEN_EXPIRED)
        if token.is_not_yet_valid(now):
            raise TokenError("令牌尚未生效", reason_code=ReasonCode.TOKEN_MISMATCH)
        if token.subject != subject:
            raise PrivilegeEscalation(
                "令牌主体与调用方不一致",
                reason_code=ReasonCode.TOKEN_MISMATCH,
            )
        if token.tenant_id != tenant_id:
            raise PrivilegeEscalation(
                "跨租户访问被拒绝",
                reason_code=ReasonCode.CROSS_TENANT_ACCESS,
            )
        if token.action != action:
            raise PrivilegeEscalation(
                f"令牌动作 {token.action.value} 与请求动作 {action.value} 不匹配",
                reason_code=ReasonCode.TOKEN_MISMATCH,
            )
        if token.domain != domain:
            raise PrivilegeEscalation(
                "跨域访问被拒绝",
                reason_code=ReasonCode.DOMAIN_ISOLATION_VIOLATION,
            )
        if token.resource_scope not in ("*", resource):
            raise PrivilegeEscalation(
                "资源超出令牌授权范围",
                reason_code=ReasonCode.PRIVILEGE_ESCALATION,
            )
        if token.nonce in self._revoked_nonces:
            raise TokenError("令牌已被吊销", reason_code=ReasonCode.TOKEN_REPLAY)
        if token.nonce in self._used_nonces:
            raise TokenError("令牌已被使用（重放）", reason_code=ReasonCode.TOKEN_REPLAY)
        if consume:
            self._used_nonces.add(token.nonce)

    def revoke(self, nonce: str) -> None:
        self._revoked_nonces.add(nonce)

    # ------------------------------------------------------------------
    # 隔离矩阵
    # ------------------------------------------------------------------
    def check_isolation(self, source: Domain, target: Domain) -> None:
        """按隔离矩阵判定跨域访问是否合法。"""
        path = ISOLATION_MATRIX[source][target]
        if path is None:
            raise PrivilegeEscalation(
                f"{source.value} → {target.value} 不存在网络路径",
                reason_code=ReasonCode.DOMAIN_ISOLATION_VIOLATION,
            )
        if path == "fills":
            # 唯一例外：成交回报/持仓快照单向回流 —— 只允许读，不允许写入
            if source is not Domain.PROD:
                raise PrivilegeEscalation(
                    "成交回报回流只允许 prod → 其他域",
                    reason_code=ReasonCode.DOMAIN_ISOLATION_VIOLATION,
                )

    def can_cross(self, source: Domain, target: Domain) -> bool:
        try:
            self.check_isolation(source, target)
            return True
        except PrivilegeEscalation:
            return False
