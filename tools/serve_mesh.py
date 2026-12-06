#!/usr/bin/env python3
"""四域服务网格 —— 启动并实测网络策略。

对应 PRD 9.1（四域隔离模型）+ PRD 15.2 第 4 项（部署层隔离可验证）。

## 用法

.. code-block:: bash

    # 启动四域服务 + 实测网络策略（默认）
    python tools/serve_mesh.py

    # 只验证，不常驻
    python tools/serve_mesh.py --check

    # 起服务并保持运行（Ctrl-C 退出）
    python tools/serve_mesh.py --serve

    # 详细输出每一格
    python tools/serve_mesh.py --verbose

## 诚实边界

本工具验证的是**经由本系统的流量**确实被隔离矩阵约束：

- ✅ 越权路径**真的被拒**（真实 socket 连接失败）；
- ✅ 允许路径**真的能通**（真实 HTTP 往返）；
- ✅ 拒绝**有审计留痕**。

**不验证**真实 iptables / 安全组 / 物理隔离 ——
单机环境没有多网卡也没有 root，无法构造真正的网段隔离。
物理隔离需在部署期由外部审计完成（PRD 12.3 配套）。

工具会把这个边界明确打印出来，不含糊。
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from quant4.harness.mesh import ServiceMesh  # noqa: E402
from quant4.harness.mesh_policy import verify_mesh_policy  # noqa: E402


def _print_header(mesh: ServiceMesh) -> None:
    print("=" * 68)
    print("Quant 4.0 · 四域服务网格")
    print("=" * 68)
    print()
    print("PRD 9.1 四域隔离模型 —— 真实进程 / 真实 socket：")
    for domain, ep in mesh.endpoints.items():
        print(f"  {domain.value:<8} → {ep.host}:{ep.port}")
    print()


def _print_matrix() -> None:
    print("-" * 68)
    print("隔离矩阵实测结果（每个格子都发真实请求）：")
    print("-" * 68)
    print(f"{'源':<9}{'目标':<9}{'模式':<12}{'动作':<16}"
          f"{'期望':<9}{'实际':<9}结果")
    print(f"{'-' * 9}{'-' * 9}{'-' * 12}{'-' * 16}"
          f"{'-' * 9}{'-' * 9}{'-' * 4}")


def _print_report(report, *, verbose: bool) -> None:
    for c in report.checks:
        if c["mode"] in ("audit", "egress"):
            continue
        mark = "OK" if c["passed"] else "FAIL"
        # 被拒格子**始终打印** —— 那是安全相关的证据；
        # 允许格子只在 verbose 下打印（否则表格太长）。
        show = verbose or c["expected"] == "denied" or not c["passed"]
        if show:
            print(f"{c['source']:<9}{c['target']:<9}{str(c['mode']):<12}"
                  f"{c['action']:<16}{c['expected']:<9}{c['actual']:<9}{mark}")
    print()
    for c in report.checks:
        if c["mode"] in ("audit", "egress"):
            mark = "OK" if c["passed"] else "FAIL"
            print(f"[{mark}] {c['action']}: {c['actual']}（期望 {c['expected']}）")


def _print_summary(report) -> None:
    print()
    print("=" * 68)
    total = len(report.checks)
    passed = report.passed_count
    if report.ok:
        print(f"网络策略实测：{passed}/{total} 全部通过")
    else:
        print(f"网络策略实测：{passed}/{total} —— 存在不符项")
        for c in report.checks:
            if not c["passed"]:
                print(f"  FAIL {c['source']}→{c['target']}"
                      f"[{c['mode']}].{c['action']}: "
                      f"期望 {c['expected']} 实际 {c['actual']}")
    print("=" * 68)


def _print_boundary() -> None:
    print()
    print("验证边界（明确声明，不含糊）：")
    print("  已验证 ✓ 经由本系统的流量确实被隔离矩阵约束")
    print("           越权路径真实被拒 / 允许路径真实可通 / 拒绝有留痕")
    print("  未验证 ✗ 真实 iptables、安全组、跨机物理隔离")
    print("           —— 单机无多网卡、无 root，无法构造真正网段隔离")
    print("           —— 物理隔离需在部署期由外部审计完成（PRD 12.3 配套）")


def cmd_check(args: argparse.Namespace) -> int:
    """起服务 → 实测 → 退出。"""
    mesh = ServiceMesh(host=args.host)
    mesh.start()
    try:
        _print_header(mesh)
        report = verify_mesh_policy(mesh)
        _print_matrix()
        _print_report(report, verbose=args.verbose)
        _print_summary(report)
        _print_boundary()
        if args.json:
            print()
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.ok else 1
    finally:
        mesh.stop()


def cmd_serve(args: argparse.Namespace) -> int:
    """起服务并保持运行（供外部探活/联调）。"""
    mesh = ServiceMesh(host=args.host)
    mesh.start()
    try:
        _print_header(mesh)
        report = verify_mesh_policy(mesh)
        _print_matrix()
        _print_report(report, verbose=args.verbose)
        _print_summary(report)
        _print_boundary()
        print()
        print(f"服务保持运行中（Ctrl-C 退出）。共 {len(mesh.endpoints)} 个域。")

        stop = {"flag": False}

        def _handle(signum, frame):  # noqa: ANN001
            stop["flag"] = True

        signal.signal(signal.SIGINT, _handle)
        signal.signal(signal.SIGTERM, _handle)
        while not stop["flag"]:
            time.sleep(0.5)
        print("\n正在停止服务……")
        return 0 if report.ok else 1
    finally:
        mesh.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="四域服务网格 —— 启动并实测网络策略（PRD 9.1 / 15.2）")
    parser.add_argument("--host", default="127.0.0.1", help="绑定地址")
    parser.add_argument("--check", action="store_true",
                        help="只验证不常驻（默认行为）")
    parser.add_argument("--serve", action="store_true",
                        help="起服务并保持运行")
    parser.add_argument("--verbose", action="store_true",
                        help="打印每一格实测结果")
    parser.add_argument("--json", action="store_true",
                        help="额外输出 JSON 报告")
    args = parser.parse_args(argv)

    if args.serve:
        return cmd_serve(args)
    return cmd_check(args)


if __name__ == "__main__":
    raise SystemExit(main())
