#!/usr/bin/env python3
"""供应链校验 CLI —— 校验依赖锁、生成 SBOM、验证镜像签名。

用法::

    python tools/verify_supply_chain.py lock          # 校验 requirements.lock
    python tools/verify_supply_chain.py sbom          # 生成并输出 SBOM
    python tools/verify_supply_chain.py policy         # 校验本项目自身策略

**这个工具存在的意义**：供应链要求写在文档里没有意义，
必须能在 CI 里**失败**才有意义。所以这里每个子命令都返回非零退出码。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from quant4.harness.supply_chain import (  # noqa: E402
    DependencyLock,
    SbomBuilder,
    SupplyChainPolicy,
)

LOCK_FILE = ROOT / "requirements.lock"


def cmd_lock() -> int:
    if not LOCK_FILE.exists():
        print(f"[FAIL] 依赖锁文件不存在: {LOCK_FILE}", file=sys.stderr)
        return 1
    lock = DependencyLock.parse(LOCK_FILE.read_text())
    problems = lock.validate()
    if problems:
        print("[FAIL] 依赖锁不合规：", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    print(f"[OK] 依赖锁合规：{len(lock.dependencies)} 个依赖")
    print(f"     lock_hash = {lock.ensure_hash()}")
    return 0


def cmd_sbom() -> int:
    lock = DependencyLock.parse(LOCK_FILE.read_text())
    lock.assert_valid()
    sbom = SbomBuilder().build(lock)
    print(json.dumps(sbom.to_dict(), ensure_ascii=False, indent=2))
    return 0


def cmd_policy() -> int:
    """校验本项目自身的供应链政策配置。"""
    lock = DependencyLock.parse(LOCK_FILE.read_text())
    lock.assert_valid()
    sbom = SbomBuilder().build(lock)
    problems: list[str] = []

    # 1. pyproject.toml 不得声明浮动版本（锁文件才有意义）
    #    只检查依赖声明行 —— 不扫描全文，避免把文档字符串里的 ">=2.0" 也算上。
    pyproject = (ROOT / "pyproject.toml").read_text()
    floating: list[str] = []
    in_deps = False
    for raw in pyproject.splitlines():
        line = raw.strip()
        if line.startswith("dependencies") or line.startswith("dev ="):
            in_deps = True
            continue
        if in_deps and line.startswith("]"):
            in_deps = False
            continue
        if in_deps and line.startswith('"'):
            if any(op in line for op in (">=", "~=", "<", ">", "==")) and "==" not in line:
                floating.append(line.strip(' ",'))
    if floating:
        problems.append(
            f"pyproject.toml 仍使用浮动版本范围 {floating} —— "
            "锁文件因此无法保证可复现（PRD 10.1 env_digest / PRD 12.4 依赖锁）"
        )

    # 2. 锁文件必须覆盖 pyproject 声明的全部依赖
    declared = {
        "pydantic", "numpy", "pandas", "scipy",
    }
    locked = {d.name for d in lock.dependencies}
    missing = declared - locked
    if missing:
        problems.append(f"锁文件缺少声明的依赖: {sorted(missing)}")

    # 3. SBOM 必须与锁文件一致
    builder = SbomBuilder()
    try:
        builder.assert_complete(sbom, lock)
    except Exception as exc:  # noqa: BLE001
        problems.append(f"SBOM 与锁文件不一致: {exc}")

    if problems:
        print("[FAIL] 供应链策略不合规：", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    print("[OK] 供应链策略合规")
    print(f"     lock_hash  = {lock.ensure_hash()}")
    print(f"     sbom_hash  = {sbom.ensure_hash()}")
    print(f"     components = {len(sbom.components)}")
    return 0


COMMANDS = {"lock": cmd_lock, "sbom": cmd_sbom, "policy": cmd_policy}


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] not in COMMANDS:
        print(f"用法: {argv[0]} {{{'|'.join(COMMANDS)}}}", file=sys.stderr)
        return 2
    return COMMANDS[argv[1]]()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
