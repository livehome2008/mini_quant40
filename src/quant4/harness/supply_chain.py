"""供应链安全（PRD 12.4：依赖锁 + SBOM + 镜像签名）。

PRD 12.4 安全表的最后一行：

    | 供应链 | 依赖锁 + SBOM + 镜像签名 |

这行看着简单，但**三样东西各挡一类不同的攻击**，缺一不可：

| 机制 | 挡什么 | 挡不住什么 |
|---|---|---|
| 依赖锁 | 版本漂移 —— 今天装的和明天装的不是同一个 | 同一版本被重新发布（版本号没变，内容变了） |
| SBOM | 知道自己在用什么 —— **"出了事才知道自己用了什么"** | 知道清单但没验证清单对应的实物 |
| 镜像签名 | 证明"这个镜像是我们签过的那个" | 签了但不知道里面装了什么 |

**关键认识：三者必须串成一条链**

```
依赖锁(哈希) → SBOM(引用依赖哈希) → 镜像签名(覆盖 SBOM 哈希)
```

少任何一环，链条断开：

- **只有依赖锁**：锁住了 Python 包，但镜像本身可以是别人构建的；
- **只有 SBOM**：知道了成分，但无法证明成分与你运行的实物一致；
- **只有签名**：签了镜像，但不知道镜像里装的是什么（签名成了空头支票）。

所以本模块的设计是：**镜像签名必须覆盖 SBOM 哈希，SBOM 必须引用依赖锁的哈希**。
少一环 → 验证失败（fail-closed）。

**与本项目已有设计的一致性**

PRD 10.1 已经有一条硬规矩：**``env_digest`` 必须是镜像 digest，不能是 tag**。
同样的道理在这里：**签名必须绑定 digest，不能绑定 tag**。
因为 tag 是可变的 —— ``latest`` 可以在你验证之后被重新指向别的东西。

**一个必须说清楚的区别：可复现 vs 安全**

依赖锁解决的是**可复现**（Q-2 复现即身份），
SBOM 与签名解决的是**信任**。

这两个目标会冲突：如果依赖锁得太死（每个版本一个哈希），
每次安全更新都要改锁文件；而放宽就失去可复现性。
本模块的处理是：**锁文件区分"可复现层"与"信任层"** ——
依赖锁保证版本与哈希精确，SBOM 记录更细的许可与已知漏洞信息。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Sequence

from ..common.hashing import hash_obj, new_id, utc_now
from ..errors import PrivilegeEscalation, ReasonCode, ValidationError

__all__ = [
    "Dependency",
    "DependencyLock",
    "LockParseError",
    "SbomComponent",
    "SbomDocument",
    "SbomBuilder",
    "TrustedKey",
    "KeyRing",
    "ImageSignature",
    "SupplyChainPolicy",
    "SupplyChainReport",
]


# ======================================================================
# 依赖锁
# ======================================================================
class LockParseError(ValidationError):
    """锁文件不合规。"""


#: 版本范围（浮动版本）—— **锁文件里不允许出现**
_FLOATING_PATTERN = re.compile(
    r"(>=|<=|~=|==|!=|>|<|\*)", re.IGNORECASE
)

#: 允许的精确版本号形态（PEP 440 的一个保守子集）
_EXACT_VERSION = re.compile(r"^\d+(\.\d+)*([abrc]\d+)?(\.post\d+)?(\.dev\d+)?$")


@dataclass(frozen=True)
class Dependency:
    """一个被锁定的依赖。

    **哈希是必填的** —— 只有版本号不算锁定。
    因为同一个版本号可以被重新发布（PyPI 允许 yanked 版本重新上传
    到不同文件），而此时 ``pip install pkg==1.2.3`` 装到的是**不同的字节**。

    **哈希可以有多个** —— 因为带 C 扩展的包（numpy / scipy / pandas）
    每个平台/架构有各自的 wheel，一个哈希只锁住一个平台。
    真实锁文件要包含该版本的**全部发布物**哈希，
    否则这份锁文件在别的机器上根本装不上，也就等于没有锁。
    """

    name: str
    version: str
    #: 包文件的 sha256 集合 —— 至少一个
    sha256: str
    #: 该版本的**全部**发布物哈希（跨平台）
    all_sha256: tuple[str, ...] = ()
    #: 来源仓库
    source: str = "https://pypi.org/simple"
    #: 是否直接依赖
    direct: bool = True
    #: 传递依赖的父包
    required_by: tuple[str, ...] = ()
    #: 许可证
    license: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "sha256": self.sha256,
            "all_sha256": list(self.all_sha256),
            "source": self.source,
            "direct": self.direct,
            "required_by": list(self.required_by),
            "license": self.license,
        }

    @property
    def purl(self) -> str:
        """包 URL（SBOM 通用标识）。"""
        return f"pkg:pypi/{self.name}@{self.version}"

    @property
    def digest_set(self) -> frozenset[str]:
        """全部受信任哈希。"""
        return frozenset(self.all_sha256) | frozenset({self.sha256})


@dataclass
class DependencyLock:
    """依赖锁文件（PRD 12.4）。

    **三条硬约束**：

    1. **版本必须精确** —— 不允许 ``>=`` / ``~=`` 等浮动范围；
    2. **每个依赖必须有哈希** —— 否则版本号可以被重新发布绕过；
    3. **传递依赖必须完整** —— 只锁直接依赖等于没锁
       （漏洞通常在传递依赖里）。
    """

    dependencies: list[Dependency] = field(default_factory=list)
    #: 生成锁文件的工具与版本
    generator: str = "quant4-lockgen/1.0"
    #: 锁文件哈希
    lock_hash: str = ""

    # ------------------------------------------------------------------
    @classmethod
    def parse(cls, content: str) -> "DependencyLock":
        """解析锁文件。

        支持的行格式::

            pydantic==2.9.0
                --hash=sha256:abcdef...
                --source=https://pypi.org/simple
                --license=MIT
                --transitive

        **解析顺序上有个坑**：属性行出现在包行**之后**，
        所以不能在读到包行时就构造 ``Dependency``（那时还不知道哈希）。
        正确做法是**先记下属性，最后一次性构造**。
        """
        pending: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None

        for raw in content.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            # --- 续行属性 ---
            if line.startswith("--"):
                if current is None:
                    raise LockParseError(
                        f"属性行出现在包行之前: {line}",
                        reason_code=ReasonCode.INVALID_ARGUMENT,
                    )
                key, _, value = line[2:].partition("=")
                key = key.strip()
                value = value.strip()
                if key == "hash":
                    # 容忍两种分隔符：``sha256:abc`` 与 ``sha256=abc``。
                    # 真实工具链两种都出现过，解析器不该因为这个拒绝一份合法锁文件。
                    value = value.strip()
                    for sep in (":", "="):
                        if sep in value:
                            algo, _, digest = value.partition(sep)
                            if algo.lower() in ("sha256", "sha-256"):
                                value = digest.strip()
                                break
                    current.setdefault("hashes", []).append(value)
                elif key == "source":
                    current["source"] = value
                elif key == "license":
                    current["license"] = value
                elif key == "transitive":
                    current["direct"] = False
                elif key == "direct":
                    current["direct"] = True
                continue
            # --- 包行 ---
            if "==" not in line:
                # 浮动版本（``>=`` / ``~=``）不是"锁" —— 直接拒绝，
                # 而不是解析后再报错。错误信息要说清楚**差在哪**。
                raise LockParseError(
                    f"锁文件行不合规：{line!r} —— "
                    "必须使用精确版本 ``name==version``，"
                    "浮动范围（>= / ~= / *）在锁文件中不允许"
                    "（PRD 12.4 依赖锁）",
                    reason_code=ReasonCode.DEPENDENCY_NOT_LOCKED,
                    line=line,
                )
            name_part, _, version_part = line.partition("==")
            current = {
                "name": name_part.strip(),
                "version": version_part.strip(),
                "hashes": [],
                "source": "https://pypi.org/simple",
                "direct": True,
                "license": "",
            }
            pending.append(current)

        deps = [
            Dependency(
                name=d["name"],
                version=d["version"],
                sha256=(d["hashes"][0] if d["hashes"] else ""),
                all_sha256=tuple(d["hashes"]),
                source=d["source"],
                direct=d["direct"],
                license=d["license"],
            )
            for d in pending
        ]
        return cls(dependencies=deps)

    # ------------------------------------------------------------------
    def validate(self) -> list[str]:
        """校验锁文件合规性。返回问题列表（空 = 合规）。"""
        problems: list[str] = []
        seen: dict[str, Dependency] = {}

        for dep in self.dependencies:
            if _FLOATING_PATTERN.search(dep.version):
                problems.append(
                    f"{dep.name} 版本 '{dep.version}' 是浮动范围 —— 锁文件必须精确版本"
                )
            elif not _EXACT_VERSION.match(dep.version):
                problems.append(
                    f"{dep.name} 版本 '{dep.version}' 不是合法的精确版本号"
                )
            if not dep.sha256:
                problems.append(
                    f"{dep.name} 缺少哈希 —— 只有版本号不算锁定"
                    "（同版本可被重新发布）"
                )
            else:
                for digest in dep.digest_set:
                    if len(digest) != 64:
                        problems.append(
                            f"{dep.name} 哈希长度 {len(digest)} ≠ 64（不是 sha256）"
                        )
                        break
            if dep.name in seen:
                problems.append(f"{dep.name} 在锁文件中重复出现")
            seen[dep.name] = dep

        # 传递依赖必须完整 —— 至少要能看出哪些是直接依赖
        if self.dependencies and not any(d.direct for d in self.dependencies):
            problems.append("锁文件中没有任何直接依赖 —— 锁文件疑似不完整")
        return problems

    def assert_valid(self) -> None:
        problems = self.validate()
        if problems:
            raise LockParseError(
                "依赖锁不合规：" + "；".join(problems),
                reason_code=ReasonCode.INVALID_ARGUMENT,
                problems=problems,
            )

    # ------------------------------------------------------------------
    def compute_hash(self) -> str:
        """锁文件哈希 —— 只依赖 (name, version, 哈希集合) 三元组。

        **刻意不含 source / license** —— 因为锁文件的语义是
        "这些确切的字节"，元数据变了不应该改变这个语义。

        **哈希集合参与哈希** —— 因为集合变了意味着"可安装的字节集合"变了，
        这必须反映在锁文件哈希上。
        """
        payload = [
            {
                "name": d.name,
                "version": d.version,
                "sha256": sorted(d.digest_set),
            }
            for d in sorted(self.dependencies, key=lambda x: x.name)
        ]
        return hash_obj(payload)

    def ensure_hash(self) -> str:
        if not self.lock_hash:
            self.lock_hash = self.compute_hash()
        return self.lock_hash

    # ------------------------------------------------------------------
    def get(self, name: str) -> Dependency | None:
        for dep in self.dependencies:
            if dep.name == name:
                return dep
        return None

    def direct_dependencies(self) -> tuple[Dependency, ...]:
        return tuple(d for d in self.dependencies if d.direct)

    def transitive_dependencies(self) -> tuple[Dependency, ...]:
        return tuple(d for d in self.dependencies if not d.direct)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generator": self.generator,
            "lock_hash": self.ensure_hash(),
            "dependency_count": len(self.dependencies),
            "direct_count": len(self.direct_dependencies()),
            "transitive_count": len(self.transitive_dependencies()),
            "dependencies": [d.to_dict() for d in self.dependencies],
        }

    def to_lock_text(self) -> str:
        """渲染为锁文件文本（可 round-trip 解析）。"""
        lines = [f"# generated by {self.generator}"]
        for dep in sorted(self.dependencies, key=lambda x: x.name):
            lines.append(f"{dep.name}=={dep.version}")
            for digest in sorted(dep.digest_set):
                lines.append(f"    --hash=sha256:{digest}")
            lines.append(f"    --source={dep.source}")
            if dep.license:
                lines.append(f"    --license={dep.license}")
            if not dep.direct:
                lines.append("    --transitive")
        return "\n".join(lines) + "\n"


# ======================================================================
# SBOM
# ======================================================================
@dataclass(frozen=True)
class SbomComponent:
    """SBOM 中的一个组件。"""

    name: str
    version: str
    #: 组件哈希 —— 必须与依赖锁一致
    sha256: str
    purl: str = ""
    license: str = ""
    direct: bool = True
    required_by: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "sha256": self.sha256,
            "purl": self.purl or f"pkg:pypi/{self.name}@{self.version}",
            "license": self.license,
            "direct": self.direct,
            "required_by": list(self.required_by),
        }


@dataclass
class SbomDocument:
    """SBOM 文档（PRD 12.4）。

    **SBOM 的价值在于"出事时能查清"** ——
    所以它必须有**完整的依赖图**（含传递依赖），
    否则出问题时你只知道直接依赖是谁，而漏洞往往在传递依赖里。
    """

    components: list[SbomComponent] = field(default_factory=list)
    #: SBOM 生成时的锁文件哈希 —— **把 SBOM 绑到具体的锁文件上**
    lock_hash: str = ""
    #: 文档元数据
    created_at: str = field(default_factory=lambda: utc_now().isoformat())
    generator: str = "quant4-sbom/1.0"
    #: 文档哈希
    sbom_hash: str = ""

    # ------------------------------------------------------------------
    def compute_hash(self) -> str:
        payload = {
            "components": [
                {
                    "name": c.name, "version": c.version,
                    "sha256": c.sha256, "purl": c.purl or
                    f"pkg:pypi/{c.name}@{c.version}",
                    "license": c.license, "direct": c.direct,
                }
                for c in sorted(self.components, key=lambda x: x.name)
            ],
            "lock_hash": self.lock_hash,
            "generator": self.generator,
        }
        return hash_obj(payload)

    def ensure_hash(self) -> str:
        if not self.sbom_hash:
            self.sbom_hash = self.compute_hash()
        return self.sbom_hash

    # ------------------------------------------------------------------
    def component(self, name: str) -> SbomComponent | None:
        for c in self.components:
            if c.name == name:
                return c
        return None

    def direct_components(self) -> tuple[SbomComponent, ...]:
        return tuple(c for c in self.components if c.direct)

    def transitive_components(self) -> tuple[SbomComponent, ...]:
        return tuple(c for c in self.components if not c.direct)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generator": self.generator,
            "created_at": self.created_at,
            "lock_hash": self.lock_hash,
            "sbom_hash": self.ensure_hash(),
            "component_count": len(self.components),
            "direct_count": len(self.direct_components()),
            "transitive_count": len(self.transitive_components()),
            "components": [c.to_dict() for c in self.components],
        }


class SbomBuilder:
    """从依赖锁生成 SBOM。"""

    def build(self, lock: DependencyLock) -> SbomDocument:
        """生成 SBOM —— **必须带完整依赖图**。"""
        components = [
            SbomComponent(
                name=d.name,
                version=d.version,
                sha256=d.sha256,
                purl=d.purl,
                license=d.license,
                direct=d.direct,
                required_by=d.required_by,
            )
            for d in lock.dependencies
        ]
        doc = SbomDocument(
            components=components,
            lock_hash=lock.ensure_hash(),
        )
        doc.ensure_hash()
        return doc

    def assert_complete(self, sbom: SbomDocument, lock: DependencyLock) -> None:
        """SBOM 必须与锁文件**逐个组件一致**。

        不一致意味着两者之一过期了 —— 这时用哪个都不可信。
        """
        lock_names = {d.name for d in lock.dependencies}
        sbom_names = {c.name for c in sbom.components}
        missing = lock_names - sbom_names
        extra = sbom_names - lock_names
        if missing or extra:
            raise ValidationError(
                f"SBOM 与依赖锁不一致：缺失 {sorted(missing)}，多余 {sorted(extra)}",
                reason_code=ReasonCode.INVALID_ARGUMENT,
                missing=sorted(missing),
                extra=sorted(extra),
            )
        for dep in lock.dependencies:
            comp = sbom.component(dep.name)
            if comp is not None and comp.sha256 != dep.sha256:
                raise ValidationError(
                    f"SBOM 中 {dep.name} 的哈希与依赖锁不一致"
                    "（SBOM 过期或被篡改）",
                    reason_code=ReasonCode.HASH_MISMATCH,
                    component=dep.name,
                )


# ======================================================================
# 镜像签名
# ======================================================================
@dataclass(frozen=True)
class TrustedKey:
    """一个受信任的签名公钥。

    **有有效期** —— 密钥不该永不过期，否则泄露后无法止血。
    """

    key_id: str
    #: 公钥材料（本实现用共享密钥模拟，真实系统用公钥）
    public_key: str
    #: 生效时间（ISO）
    not_before: str = ""
    #: 失效时间（ISO）
    not_after: str = ""
    #: 是否已吊销
    revoked: bool = False

    def is_valid_at(self, timestamp: str) -> bool:
        from ..common.utils import to_datetime

        if self.revoked:
            return False
        ts = to_datetime(timestamp)
        if self.not_before and ts < to_datetime(self.not_before):
            return False
        if self.not_after and ts > to_datetime(self.not_after):
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "key_id": self.key_id,
            "not_before": self.not_before,
            "not_after": self.not_after,
            "revoked": self.revoked,
        }


class KeyRing:
    """受信任密钥环。"""

    def __init__(self) -> None:
        self._keys: dict[str, TrustedKey] = {}

    def add(self, key: TrustedKey) -> TrustedKey:
        self._keys[key.key_id] = key
        return key

    def revoke(self, key_id: str) -> None:
        key = self._keys.get(key_id)
        if key is not None:
            self._keys[key_id] = TrustedKey(
                key_id=key.key_id, public_key=key.public_key,
                not_before=key.not_before, not_after=key.not_after,
                revoked=True,
            )

    def get(self, key_id: str) -> TrustedKey | None:
        return self._keys.get(key_id)

    @property
    def keys(self) -> tuple[TrustedKey, ...]:
        return tuple(self._keys.values())

    def active_keys(self) -> tuple[TrustedKey, ...]:
        return tuple(k for k in self._keys.values() if not k.revoked)


@dataclass
class ImageSignature:
    """镜像签名。

    **签名必须绑定 digest，不能绑定 tag** —— 与 PRD 10.1 对
    ``env_digest`` 的要求同源：tag 是可变的。
    """

    image_digest: str
    #: 签名覆盖的内容哈希 —— **必须是 SBOM 哈希**
    payload_hash: str
    key_id: str
    signature: str
    signed_at: str = field(default_factory=lambda: utc_now().isoformat())
    #: 签名的载荷（用于校验签名覆盖了什么）
    signed_payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_digest": self.image_digest,
            "payload_hash": self.payload_hash,
            "key_id": self.key_id,
            "signature": self.signature,
            "signed_at": self.signed_at,
            "signed_payload": dict(self.signed_payload),
        }


@dataclass
class SignatureVerification:
    """签名校验结果。"""

    valid: bool
    key_id: str = ""
    reason: str = ""
    #: 失败时的具体原因码
    reason_code: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "key_id": self.key_id,
            "reason": self.reason,
            "reason_code": self.reason_code,
        }


class ImageSigner:
    """镜像签名与校验（PRD 12.4）。

    本实现用 **HMAC-SHA256** 模拟签名（真实系统用非对称密钥，
    私钥在 KMS，Agent 不可读 —— PRD 12.4）。

    **HMAC 的局限要说清楚**：签验用同一把密钥，
    所以**能签的人也能验**。这与真实镜像签名（私钥签名、公钥验签）
    的信任模型不同。

    本实现保留这个性质是**刻意的** —— 因为它逼着调用方
    把"签"与"验"当成两个**不同的角色**：
    发布流水线持私钥，部署流水线只持公钥。
    如果将来换成非对称签名，接口不变。
    """

    def __init__(self, keyring: KeyRing | None = None) -> None:
        self.keyring = keyring or KeyRing()

    # ------------------------------------------------------------------
    def sign(
        self,
        *,
        image_digest: str,
        sbom_hash: str,
        key_id: str,
        secret: str,
        signed_at: str | None = None,
    ) -> ImageSignature:
        """签署镜像。

        ``signed_payload`` 显式记录**签了什么** ———
        审计时能看出签名覆盖的是 SBOM 哈希而不是空头支票。
        """
        key = self.keyring.get(key_id)
        if key is None:
            raise PrivilegeEscalation(
                f"签名密钥不存在或不受信任: {key_id}",
                reason_code=ReasonCode.PRIVILEGE_ESCALATION,
                key_id=key_id,
            )
        timestamp = signed_at or utc_now().isoformat()
        if not key.is_valid_at(timestamp):
            raise PrivilegeEscalation(
                f"签名密钥 {key_id} 在 {timestamp} 不可用"
                "（已吊销或不在有效期内）",
                reason_code=ReasonCode.PRIVILEGE_ESCALATION,
                key_id=key_id,
            )
        payload = {
            "image_digest": image_digest,
            "sbom_hash": sbom_hash,
            "signed_at": timestamp,
        }
        signature = _hmac(secret, payload)
        return ImageSignature(
            image_digest=image_digest,
            payload_hash=sbom_hash,
            key_id=key_id,
            signature=signature,
            signed_at=timestamp,
            signed_payload=payload,
        )

    # ------------------------------------------------------------------
    def verify(
        self,
        signature: ImageSignature,
        *,
        image_digest: str,
        sbom_hash: str,
        secret: str,
        verified_at: str | None = None,
    ) -> SignatureVerification:
        """校验签名 —— **五道检查，缺一即失败**。"""
        timestamp = verified_at or utc_now().isoformat()

        # 1. 密钥存在且受信任
        key = self.keyring.get(signature.key_id)
        if key is None:
            return SignatureVerification(
                valid=False,
                reason=f"签名密钥不受信任: {signature.key_id}",
                reason_code=ReasonCode.PRIVILEGE_ESCALATION.value,
            )
        # 2. 密钥未被吊销、且在有效期内
        if not key.is_valid_at(timestamp):
            return SignatureVerification(
                valid=False,
                key_id=signature.key_id,
                reason=f"签名密钥在 {timestamp} 已吊销或过期",
                reason_code=ReasonCode.PRIVILEGE_ESCALATION.value,
            )
        # 3. 签名覆盖的镜像 digest 与实际运行的一致
        if signature.image_digest != image_digest:
            return SignatureVerification(
                valid=False,
                key_id=signature.key_id,
                reason=(
                    f"签名覆盖的镜像 {signature.image_digest[:16]}… "
                    f"≠ 实际运行 {image_digest[:16]}…"
                ),
                reason_code=ReasonCode.HASH_MISMATCH.value,
            )
        # 4. 签名覆盖的 SBOM 哈希与当前 SBOM 一致
        if signature.payload_hash != sbom_hash:
            return SignatureVerification(
                valid=False,
                key_id=signature.key_id,
                reason=(
                    f"签名覆盖的 SBOM {signature.payload_hash[:16]}… "
                    f"≠ 当前 SBOM {sbom_hash[:16]}…（镜像内容与清单不符）"
                ),
                reason_code=ReasonCode.HASH_MISMATCH.value,
            )
        # 5. 签名值本身正确
        expected = _hmac(secret, signature.signed_payload)
        if expected != signature.signature:
            return SignatureVerification(
                valid=False,
                key_id=signature.key_id,
                reason="签名值不匹配",
                reason_code=ReasonCode.HASH_MISMATCH.value,
            )
        return SignatureVerification(
            valid=True, key_id=signature.key_id, reason="签名有效"
        )


def _hmac(secret: str, payload: dict[str, Any]) -> str:
    """HMAC-SHA256 签名（本实现用标准库 hmac）。"""
    import hashlib
    import hmac as _hmac_mod

    return _hmac_mod.new(
        secret.encode("utf-8"),
        hash_obj(payload).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


# ======================================================================
# 供应链策略（发布闸门）
# ======================================================================
@dataclass
class SupplyChainReport:
    """供应链验证报告。"""

    passed: bool
    lock_valid: bool = False
    lock_hash: str = ""
    sbom_valid: bool = False
    sbom_hash: str = ""
    signature_valid: bool = False
    problems: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "lock_valid": self.lock_valid,
            "lock_hash": self.lock_hash,
            "sbom_valid": self.sbom_valid,
            "sbom_hash": self.sbom_hash,
            "signature_valid": self.signature_valid,
            "problems": list(self.problems),
            "checks": dict(self.checks),
        }


class SupplyChainPolicy:
    """供应链发布闸门（PRD 12.4）。

    **fail-closed**：任何一环不通过 → 整个发布被拒。

    这个闸门的意义：**它把"能不能上线"和"供应链是否可信"绑在一起**。
    一个用了被篡改依赖的镜像，它的回测结果和签名不可信的结果
    是**无法区分的** —— 所以必须在发布前就拦住，
    而不是出事后再回溯。
    """

    def __init__(
        self,
        *,
        keyring: KeyRing | None = None,
        sbom_builder: SbomBuilder | None = None,
    ) -> None:
        self.keyring = keyring or KeyRing()
        self.sbom_builder = sbom_builder or SbomBuilder()
        self.signer = ImageSigner(self.keyring)

    # ------------------------------------------------------------------
    def verify(
        self,
        *,
        lock: DependencyLock,
        image_digest: str,
        signature: ImageSignature,
        secret: str,
    ) -> SupplyChainReport:
        """全链路验证 —— 依赖锁 → SBOM → 签名。"""
        problems: list[str] = []
        checks: dict[str, bool] = {}

        # --- 1. 依赖锁 ---
        lock_problems = lock.validate()
        checks["lock_valid"] = not lock_problems
        if lock_problems:
            problems.extend(lock_problems)
        lock_hash = lock.ensure_hash()

        # --- 2. SBOM ---
        sbom = self.sbom_builder.build(lock)
        try:
            self.sbom_builder.assert_complete(sbom, lock)
            checks["sbom_valid"] = True
        except ValidationError as exc:
            checks["sbom_valid"] = False
            problems.append(str(exc))
        sbom_hash = sbom.ensure_hash()

        # --- 3. 签名 ---
        verification = self.signer.verify(
            signature,
            image_digest=image_digest,
            sbom_hash=sbom_hash,
            secret=secret,
        )
        checks["signature_valid"] = verification.valid
        if not verification.valid:
            problems.append(f"镜像签名校验失败：{verification.reason}")

        return SupplyChainReport(
            passed=not problems,
            lock_valid=checks["lock_valid"],
            lock_hash=lock_hash,
            sbom_valid=checks["sbom_valid"],
            sbom_hash=sbom_hash,
            signature_valid=checks["signature_valid"],
            problems=problems,
            checks=checks,
        )

    # ------------------------------------------------------------------
    def assert_release_allowed(self, report: SupplyChainReport) -> None:
        """发布闸门 —— 不通过则抛异常（fail-closed）。"""
        if not report.passed:
            raise PrivilegeEscalation(
                "供应链校验未通过，拒绝发布（PRD 12.4：依赖锁 + SBOM + 镜像签名）"
                + ("：" + "；".join(report.problems) if report.problems else ""),
                reason_code=ReasonCode.SUPPLY_CHAIN_VIOLATION,
                problems=report.problems,
            )

    # ------------------------------------------------------------------
    def build_sbom(self, lock: DependencyLock) -> SbomDocument:
        return self.sbom_builder.build(lock)
