"""供应链安全测试（PRD 12.4：依赖锁 + SBOM + 镜像签名）。

核心命题：
- **三者必须串成一条链** —— 少一环链条就断；
- **锁文件必须含哈希** —— 只有版本号可以被重新发布绕过；
- **必须含全部平台哈希** —— 只锁一个平台的锁等于自断手脚；
- **签名必须绑定 digest，不能绑 tag**。
"""

from __future__ import annotations

import pytest

from quant4.errors import PrivilegeEscalation, ReasonCode
from quant4.harness.supply_chain import (
    Dependency,
    DependencyLock,
    KeyRing,
    LockParseError,
    SbomBuilder,
    SbomComponent,
    SupplyChainPolicy,
    TrustedKey,
)

HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_C = "c" * 64
DIGEST = "sha256:" + "d" * 64
SECRET = "test-secret"


def _lock() -> DependencyLock:
    return DependencyLock.parse(f"""
pydantic==2.12.3
    --hash=sha256:{HASH_A}
    --source=https://pypi.org/simple
    --license=MIT
numpy==1.26.4
    --hash=sha256:{HASH_B}
    --source=https://pypi.org/simple
    --transitive
""")


def _keyring() -> KeyRing:
    keyring = KeyRing()
    keyring.add(TrustedKey(key_id="k1", public_key="pub"))
    return keyring


def _policy() -> SupplyChainPolicy:
    return SupplyChainPolicy(keyring=_keyring())


class TestDependencyLock:
    def test_parses_packages(self) -> None:
        lock = _lock()
        assert len(lock.dependencies) == 2
        assert lock.get("pydantic").version == "2.12.3"

    def test_parses_hash(self) -> None:
        lock = _lock()
        assert lock.get("pydantic").sha256 == HASH_A

    def test_parses_transitive_flag(self) -> None:
        lock = _lock()
        assert lock.get("numpy").direct is False
        assert lock.get("pydantic").direct is True

    def test_parses_license(self) -> None:
        lock = _lock()
        assert lock.get("pydantic").license == "MIT"

    def test_valid_lock_has_no_problems(self) -> None:
        assert _lock().validate() == []

    def test_floating_version_rejected(self) -> None:
        """浮动范围不是锁 —— 解析阶段就拒绝。"""
        with pytest.raises(LockParseError) as exc:
            DependencyLock.parse(f"pydantic>=2.0\n    --hash=sha256:{HASH_A}")
        assert exc.value.reason_code is ReasonCode.DEPENDENCY_NOT_LOCKED

    def test_floating_version_detected_in_validate(self) -> None:
        """即使绕过解析，validate 也要能查出浮动版本。"""
        lock = DependencyLock(dependencies=[
            Dependency(name="pydantic", version=">=2.0", sha256=HASH_A),
        ])
        problems = lock.validate()
        assert any("浮动" in p for p in problems)

    def test_floating_version_raises_on_parse(self) -> None:
        with pytest.raises(LockParseError):
            DependencyLock.parse(f"pydantic>=2.0\n    --hash=sha256:{HASH_A}")

    def test_missing_hash_rejected(self) -> None:
        """只有版本号不算锁定 —— 同版本可被重新发布。"""
        lock = DependencyLock.parse("pydantic==2.12.3")
        problems = lock.validate()
        assert any("缺少哈希" in p for p in problems)

    def test_short_hash_rejected(self) -> None:
        lock = DependencyLock.parse(
            f"pydantic==2.12.3\n    --hash=sha256:abc"
        )
        assert any("哈希长度" in p for p in lock.validate())

    def test_duplicate_rejected(self) -> None:
        lock = DependencyLock.parse(
            f"pydantic==2.12.3\n    --hash=sha256:{HASH_A}\n"
            f"pydantic==2.12.3\n    --hash=sha256:{HASH_B}"
        )
        assert any("重复" in p for p in lock.validate())

    def test_assert_valid_raises(self) -> None:
        lock = DependencyLock.parse("pydantic==2.12.3")
        with pytest.raises(LockParseError):
            lock.assert_valid()

    def test_multiple_hashes_supported(self) -> None:
        """带 C 扩展的包每个平台一个 wheel —— 锁文件必须全收。"""
        lock = DependencyLock.parse(
            f"numpy==1.26.4\n"
            f"    --hash=sha256:{HASH_A}\n"
            f"    --hash=sha256:{HASH_B}"
        )
        assert lock.get("numpy").digest_set == frozenset({HASH_A, HASH_B})
        assert lock.validate() == []

    def test_hash_set_participates_in_lock_hash(self) -> None:
        """哈希集合变了 → "可安装的字节集合"变了 → 锁文件哈希必须变。"""
        a = DependencyLock.parse(f"numpy==1.26.4\n    --hash=sha256:{HASH_A}")
        b = DependencyLock.parse(f"numpy==1.26.4\n    --hash=sha256:{HASH_A}\n    --hash=sha256:{HASH_B}")
        assert a.ensure_hash() != b.ensure_hash()

    def test_lock_hash_excludes_metadata(self) -> None:
        """source/license 变了不应该改变锁文件语义。"""
        a = DependencyLock.parse(
            f"numpy==1.26.4\n    --hash=sha256:{HASH_A}\n    --source=https://a"
        )
        b = DependencyLock.parse(
            f"numpy==1.26.4\n    --hash=sha256:{HASH_A}\n    --source=https://b"
        )
        assert a.ensure_hash() == b.ensure_hash()

    def test_round_trip_preserves_hash(self) -> None:
        lock = _lock()
        rt = DependencyLock.parse(lock.to_lock_text())
        assert rt.ensure_hash() == lock.ensure_hash()
        assert rt.validate() == []

    def test_real_lock_file_is_valid(self) -> None:
        """本项目自己的锁文件必须合规。"""
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "requirements.lock"
        lock = DependencyLock.parse(path.read_text())
        assert lock.validate() == []
        assert len(lock.dependencies) >= 5

    def test_real_lock_file_covers_all_platforms(self) -> None:
        """numpy/scipy/pandas 必须含多个平台哈希。"""
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "requirements.lock"
        lock = DependencyLock.parse(path.read_text())
        for name in ("numpy", "scipy", "pandas"):
            dep = lock.get(name)
            assert dep is not None
            assert len(dep.digest_set) > 5, f"{name} 只锁了 {len(dep.digest_set)} 个平台"

    def test_project_pyproject_has_no_floating_ranges(self) -> None:
        """pyproject 浮动版本会让锁文件失去意义。"""
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "pyproject.toml"
        content = path.read_text()
        assert "pydantic>=" not in content
        assert "numpy>=" not in content
        assert "pandas>=" not in content
        assert "scipy>=" not in content


class TestSbom:
    def test_builds_from_lock(self) -> None:
        sbom = SbomBuilder().build(_lock())
        assert len(sbom.components) == 2

    def test_sbom_binds_to_lock_hash(self) -> None:
        """SBOM 必须绑到具体的锁文件上。"""
        lock = _lock()
        sbom = SbomBuilder().build(lock)
        assert sbom.lock_hash == lock.ensure_hash()

    def test_sbom_includes_transitive(self) -> None:
        """**完整依赖图** —— 漏洞往往在传递依赖里。"""
        sbom = SbomBuilder().build(_lock())
        assert len(sbom.transitive_components()) == 1
        assert len(sbom.direct_components()) == 1

    def test_sbom_hash_is_stable(self) -> None:
        lock = _lock()
        a = SbomBuilder().build(lock).ensure_hash()
        b = SbomBuilder().build(lock).ensure_hash()
        assert a == b

    def test_sbom_hash_changes_with_lock(self) -> None:
        a = SbomBuilder().build(_lock()).ensure_hash()
        other = DependencyLock.parse(
            f"pydantic==2.12.3\n    --hash=sha256:{HASH_C}"
        )
        b = SbomBuilder().build(other).ensure_hash()
        assert a != b

    def test_consistency_check_passes(self) -> None:
        lock = _lock()
        sbom = SbomBuilder().build(lock)
        SbomBuilder().assert_complete(sbom, lock)

    def test_consistency_detects_missing_component(self) -> None:
        lock = _lock()
        sbom = SbomBuilder().build(lock)
        sbom.components = sbom.components[:1]
        with pytest.raises(Exception):
            SbomBuilder().assert_complete(sbom, lock)

    def test_consistency_detects_hash_mismatch(self) -> None:
        """SBOM 过期或被篡改 —— 必须检出。"""
        lock = _lock()
        sbom = SbomBuilder().build(lock)
        # 组件是 frozen 的 —— 用替换模拟"SBOM 被改过"
        sbom.components[0] = SbomComponent(
            name=sbom.components[0].name,
            version=sbom.components[0].version,
            sha256=HASH_C,
        )
        with pytest.raises(Exception) as exc:
            SbomBuilder().assert_complete(sbom, lock)
        assert "hash" in str(exc.value).lower() or "哈希" in str(exc.value)


class TestImageSignature:
    def _signed(self, policy: SupplyChainPolicy, lock: DependencyLock):
        sbom = policy.build_sbom(lock)
        sig = policy.signer.sign(
            image_digest=DIGEST,
            sbom_hash=sbom.ensure_hash(),
            key_id="k1",
            secret=SECRET,
        )
        return sbom, sig

    def test_sign_and_verify_succeeds(self) -> None:
        policy = _policy()
        lock = _lock()
        sbom, sig = self._signed(policy, lock)
        result = policy.signer.verify(
            sig, image_digest=DIGEST,
            sbom_hash=sbom.ensure_hash(), secret=SECRET,
        )
        assert result.valid is True

    def test_signature_records_what_it_covers(self) -> None:
        """签名不能是空头支票 —— 要记录签了什么。"""
        policy = _policy()
        _, sig = self._signed(policy, _lock())
        assert sig.signed_payload["image_digest"] == DIGEST
        assert sig.signed_payload["sbom_hash"]

    def test_wrong_digest_rejected(self) -> None:
        """签名绑定的是 digest，不是 tag。"""
        policy = _policy()
        lock = _lock()
        sbom, sig = self._signed(policy, lock)
        result = policy.signer.verify(
            sig, image_digest="sha256:" + "e" * 64,
            sbom_hash=sbom.ensure_hash(), secret=SECRET,
        )
        assert result.valid is False
        assert "镜像" in result.reason

    def test_wrong_sbom_rejected(self) -> None:
        """镜像内容与清单不符 —— 必须检出。"""
        policy = _policy()
        lock = _lock()
        _, sig = self._signed(policy, lock)
        result = policy.signer.verify(
            sig, image_digest=DIGEST,
            sbom_hash=HASH_C, secret=SECRET,
        )
        assert result.valid is False
        assert "SBOM" in result.reason

    def test_wrong_secret_rejected(self) -> None:
        policy = _policy()
        lock = _lock()
        sbom, sig = self._signed(policy, lock)
        result = policy.signer.verify(
            sig, image_digest=DIGEST,
            sbom_hash=sbom.ensure_hash(), secret="wrong",
        )
        assert result.valid is False
        assert "签名值" in result.reason

    def test_unknown_key_rejected(self) -> None:
        policy = _policy()
        lock = _lock()
        sbom, sig = self._signed(policy, lock)
        sig.key_id = "unknown"
        result = policy.signer.verify(
            sig, image_digest=DIGEST,
            sbom_hash=sbom.ensure_hash(), secret=SECRET,
        )
        assert result.valid is False

    def test_revoked_key_rejected(self) -> None:
        """密钥吊销后必须立即失效 —— 否则泄露后无法止血。"""
        policy = _policy()
        lock = _lock()
        sbom, sig = self._signed(policy, lock)
        policy.keyring.revoke("k1")
        result = policy.signer.verify(
            sig, image_digest=DIGEST,
            sbom_hash=sbom.ensure_hash(), secret=SECRET,
        )
        assert result.valid is False
        assert "吊销" in result.reason

    def test_expired_key_rejected(self) -> None:
        keyring = KeyRing()
        keyring.add(TrustedKey(
            key_id="k1", public_key="pub",
            not_before="2020-01-01T00:00:00+00:00",
            not_after="2021-01-01T00:00:00+00:00",
        ))
        policy = SupplyChainPolicy(keyring=keyring)
        lock = _lock()
        sbom = policy.build_sbom(lock)
        with pytest.raises(PrivilegeEscalation):
            policy.signer.sign(
                image_digest=DIGEST, sbom_hash=sbom.ensure_hash(),
                key_id="k1", secret=SECRET,
            )

    def test_sign_with_unknown_key_raises(self) -> None:
        policy = _policy()
        with pytest.raises(PrivilegeEscalation):
            policy.signer.sign(
                image_digest=DIGEST, sbom_hash=HASH_A,
                key_id="nope", secret=SECRET,
            )


class TestSupplyChainPolicy:
    def test_full_chain_passes(self) -> None:
        policy = _policy()
        lock = _lock()
        sbom = policy.build_sbom(lock)
        sig = policy.signer.sign(
            image_digest=DIGEST, sbom_hash=sbom.ensure_hash(),
            key_id="k1", secret=SECRET,
        )
        report = policy.verify(
            lock=lock, image_digest=DIGEST, signature=sig, secret=SECRET
        )
        assert report.passed is True
        assert report.checks == {
            "lock_valid": True, "sbom_valid": True, "signature_valid": True
        }

    def test_invalid_lock_fails_chain(self) -> None:
        """任一环断了，整条链就断。"""
        policy = _policy()
        bad_lock = DependencyLock.parse("pydantic==2.12.3")
        sbom = policy.build_sbom(bad_lock)
        sig = policy.signer.sign(
            image_digest=DIGEST, sbom_hash=sbom.ensure_hash(),
            key_id="k1", secret=SECRET,
        )
        report = policy.verify(
            lock=bad_lock, image_digest=DIGEST, signature=sig, secret=SECRET
        )
        assert report.passed is False
        assert report.lock_valid is False

    def test_tampered_image_fails_chain(self) -> None:
        policy = _policy()
        lock = _lock()
        sbom = policy.build_sbom(lock)
        sig = policy.signer.sign(
            image_digest=DIGEST, sbom_hash=sbom.ensure_hash(),
            key_id="k1", secret=SECRET,
        )
        report = policy.verify(
            lock=lock, image_digest="sha256:" + "f" * 64,
            signature=sig, secret=SECRET,
        )
        assert report.passed is False
        assert report.signature_valid is False

    def test_release_gate_blocks_on_failure(self) -> None:
        policy = _policy()
        bad_lock = DependencyLock.parse("pydantic==2.12.3")
        sbom = policy.build_sbom(bad_lock)
        sig = policy.signer.sign(
            image_digest=DIGEST, sbom_hash=sbom.ensure_hash(),
            key_id="k1", secret=SECRET,
        )
        report = policy.verify(
            lock=bad_lock, image_digest=DIGEST, signature=sig, secret=SECRET
        )
        with pytest.raises(PrivilegeEscalation) as exc:
            policy.assert_release_allowed(report)
        assert exc.value.reason_code is ReasonCode.SUPPLY_CHAIN_VIOLATION

    def test_release_gate_allows_on_success(self) -> None:
        policy = _policy()
        lock = _lock()
        sbom = policy.build_sbom(lock)
        sig = policy.signer.sign(
            image_digest=DIGEST, sbom_hash=sbom.ensure_hash(),
            key_id="k1", secret=SECRET,
        )
        report = policy.verify(
            lock=lock, image_digest=DIGEST, signature=sig, secret=SECRET
        )
        policy.assert_release_allowed(report)

    def test_report_shape(self) -> None:
        policy = _policy()
        lock = _lock()
        sbom = policy.build_sbom(lock)
        sig = policy.signer.sign(
            image_digest=DIGEST, sbom_hash=sbom.ensure_hash(),
            key_id="k1", secret=SECRET,
        )
        report = policy.verify(
            lock=lock, image_digest=DIGEST, signature=sig, secret=SECRET
        ).to_dict()
        assert set(report) >= {
            "passed", "lock_valid", "sbom_valid", "signature_valid",
            "problems", "checks", "lock_hash", "sbom_hash",
        }
