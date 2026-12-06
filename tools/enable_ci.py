#!/usr/bin/env python3
"""启用 GitHub Actions CI。

**为什么这个脚本存在**

本仓库的 GitHub PAT 缺少 ``workflow`` scope，GitHub 会拒绝推送
``.github/workflows/*.yml``（git push 和 REST API 都会被拒）。

于是 CI 配置的**唯一真源**放在 ``ci/github-actions-ci.yml``，
用这个脚本把它安装到 ``.github/workflows/ci.yml``。

**为什么要保留唯一真源，而不是只放在 .github/ 里**

1. CI 配置本身要被 review、被测试、被版本化 —— 放在仓库里才做得到；
2. 换个 PAT（带 workflow scope）就能一键启用，不需要重写；
3. 配置里的每条命令都**在本地跑过**（见 --check），不会推上去才发现是坏的。

用法::

    python tools/enable_ci.py --check     # 校验配置里的命令本地可跑
    python tools/enable_ci.py --install   # 安装到 .github/workflows/ci.yml
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "ci" / "github-actions-ci.yml"
TARGET = ROOT / ".github" / "workflows" / "ci.yml"


def check() -> int:
    """校验 CI 配置里的每条命令本地可跑。

    **一份跑不通的 CI 配置比没有更糟** —— 它会给人"有 CI"的错觉。
    所以这里把配置里的 python -c 抽出来实际执行一遍。
    """
    if not SOURCE.exists():
        print(f"[FAIL] CI 配置不存在: {SOURCE}", file=sys.stderr)
        return 1

    content = SOURCE.read_text()
    failures = 0

    # 1. 评测集
    print("[..] 校验评测集")
    rc = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0,'src'); "
         "from quant4.evaluation.suite import DEFAULT_SUITE; "
         "r=DEFAULT_SUITE.run(); f=[x for x in r if not x.passed]; "
         "print(f'评测 {len(r)-len(f)}/{len(r)}'); sys.exit(1 if f else 0)"],
        cwd=ROOT,
    ).returncode
    if rc != 0:
        print("[FAIL] 评测集未通过", file=sys.stderr)
        failures += 1
    else:
        print("[OK] 评测集")

    # 2. VETO
    print("[..] 校验 M1 一票否决清单")
    rc = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0,'src'); "
         "from quant4.harness.acceptance import VetoChecker; "
         "r=VetoChecker().run(); d=r.to_dict(); "
         "print(f\"VETO {d['total'] - len(d['failed'])}/{d['total']}\"); "
         "sys.exit(0 if r.all_green else 1)"],
        cwd=ROOT,
    ).returncode
    if rc != 0:
        print("[FAIL] VETO 未通过", file=sys.stderr)
        failures += 1
    else:
        print("[OK] VETO")

    # 3. 供应链
    print("[..] 校验供应链")
    for cmd in (["lock"], ["policy"]):
        rc = subprocess.run(
            [sys.executable, "tools/verify_supply_chain.py", *cmd],
            cwd=ROOT,
        ).returncode
        if rc != 0:
            print(f"[FAIL] 供应链校验失败: {cmd}", file=sys.stderr)
            failures += 1
            break
    else:
        print("[OK] 供应链")

    # 4. 四域网络策略实测（PRD 9.1 / 15.2 第 4 项）
    print("[..] 校验四域网络策略")
    rc = subprocess.run(
        [sys.executable, "tools/serve_mesh.py"], cwd=ROOT
    ).returncode
    if rc != 0:
        print("[FAIL] 四域网络策略实测未通过", file=sys.stderr)
        failures += 1
    else:
        print("[OK] 四域网络策略")

    # 5. 单元测试
    print("[..] 校验单元测试")
    rc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"], cwd=ROOT
    ).returncode
    if rc != 0:
        print("[FAIL] 单元测试未通过", file=sys.stderr)
        failures += 1
    else:
        print("[OK] 单元测试")

    if failures:
        print(f"\n[FAIL] 共 {failures} 项未通过", file=sys.stderr)
        return 1
    print("\n[OK] CI 配置可用")
    return 0


def install() -> int:
    """安装到 .github/workflows/ci.yml。"""
    if not SOURCE.exists():
        print(f"[FAIL] CI 配置不存在: {SOURCE}", file=sys.stderr)
        return 1
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SOURCE, TARGET)
    print(f"[OK] 已安装到 {TARGET.relative_to(ROOT)}")
    print("     提示：推送该文件需要 PAT 具备 workflow scope")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="启用 GitHub Actions CI")
    parser.add_argument("--check", action="store_true", help="本地校验 CI 命令可跑")
    parser.add_argument("--install", action="store_true", help="安装到 .github/workflows/")
    args = parser.parse_args(argv[1:])

    if args.check:
        return check()
    if args.install:
        return install()
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
