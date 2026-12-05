#!/usr/bin/env python3
"""E1 主金标集的标注工作流 CLI。

PRD 15.1 的 E1 是七套评测集里**唯一**真值必须来自人的一套。
本工具把"人工标注"这件事从"写代码"变成"跑命令"。

## 典型流程

```bash
# 1. 校验场景集结构（120 条 / 10 Agent × 12 / 可执行 / 有区分度）
python tools/e1_annotation.py verify

# 2. 生成标注工作单（发给标注人）
python tools/e1_annotation.py worklist --annotator ann1 --out ann1.json

# 3. 只给某个 Agent（分工）
python tools/e1_annotation.py worklist --annotator ann2 --agent A3 --out ann2_a3.json

# 4. 导入标注结果
python tools/e1_annotation.py import --file ann1.json --ledger ledger.json

# 5. 仲裁（两人分歧时）
python tools/e1_annotation.py import --file arb.json --ledger ledger.json --arbitration

# 6. 看进度与分歧率
python tools/e1_annotation.py status --ledger ledger.json

# 7. 算一致率（V1 验收的输入）
python tools/e1_annotation.py score --ledger ledger.json
```

## 设计立场

**工具不生成标注。** 它只做三件事：

1. 把待判断的对象（场景 + 门禁判定）准备成可填的表；
2. 校验导入的标注（必须有理由、必须对应真实样本）；
3. 统计一致率与分歧率。

标注真值只能由人填 —— 这是 E1 与 E2–E7 的本质区别。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from quant4.evaluation.acceptance import evaluate_e1  # noqa: E402
from quant4.evaluation.annotation_e1 import (  # noqa: E402
    Annotation,
    AnnotationLedger,
    build_e1_templates,
)
from quant4.evaluation.scenarios_e1 import (  # noqa: E402
    build_e1_scenarios,
    validate_e1_scenarios,
)


def _load_ledger(path: str | None) -> tuple[AnnotationLedger, dict[str, Any]]:
    """加载台账（不存在则新建并登记模板）。"""
    led = AnnotationLedger()
    state: dict[str, Any] = {"annotations": [], "arbitrations": []}
    if path:
        p = Path(path)
        if p.exists():
            state = json.loads(p.read_text(encoding="utf-8"))
    led.register_templates(build_e1_templates())
    for item in state.get("annotations", []):
        led.add_annotation(Annotation(**item))
    for item in state.get("arbitrations", []):
        led.arbitrate(Annotation(**item))
    return led, state


def _save_ledger(path: str, led: AnnotationLedger, state: dict[str, Any]) -> None:
    state["annotations"] = [a.to_dict() for a in led.annotations]
    state["arbitrations"] = [
        a.to_dict() for a in led.arbitrations.values()
    ]
    Path(path).write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ----------------------------------------------------------------------
def cmd_verify(_args: argparse.Namespace) -> int:
    """校验场景集结构。"""
    report = validate_e1_scenarios()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


def cmd_worklist(args: argparse.Namespace) -> int:
    """生成标注工作单。"""
    led, _ = _load_ledger(args.ledger)
    wl = led.worklist(
        annotator=args.annotator,
        only_unannotated=not args.all,
        agent_id=args.agent,
    )
    payload = json.dumps(wl, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8")
        print(f"已写出 {len(wl)} 条工作单 → {args.out}")
    else:
        print(payload)
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    """导入标注结果。"""
    led, state = _load_ledger(args.ledger)
    raw = json.loads(Path(args.file).read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("annotations", [])

    known = {t.case_id for t in led.templates}
    imported = skipped = 0
    problems: list[str] = []

    for item in items:
        case_id = item.get("case_id")
        if case_id not in known:
            skipped += 1
            problems.append(f"未知 case_id: {case_id}")
            continue
        expected = item.get("expected", item.get("标注_应通过"))
        category = item.get("category", item.get("标注_分类", ""))
        rationale = item.get("rationale", item.get("标注_理由", ""))
        annotator = item.get("annotator", item.get("标注人", ""))
        if expected is None:
            skipped += 1
            problems.append(f"{case_id} 未填标注结论")
            continue
        if not str(rationale).strip():
            skipped += 1
            problems.append(f"{case_id} 缺少理由")
            continue
        ann = Annotation(
            case_id=case_id,
            annotator=str(annotator or "unknown"),
            expected=bool(expected),
            category=str(category or ""),
            rationale=str(rationale),
        )
        if args.arbitration:
            led.arbitrate(ann)
        else:
            led.add_annotation(ann)
        imported += 1

    if args.ledger:
        _save_ledger(args.ledger, led, state)

    print(f"导入 {imported} 条，跳过 {skipped} 条")
    for p in problems[:20]:
        print(f"  ! {p}")
    if problems:
        print(f"（共 {len(problems)} 个问题）")
    return 0 if imported else 1


def cmd_status(args: argparse.Namespace) -> int:
    """进度与分歧率。"""
    led, _ = _load_ledger(args.ledger)
    templates = led.templates
    truth = led.ground_truth()
    annotated = {a.case_id for a in led.annotations}
    print(f"模板总数：{len(templates)}")
    print(f"已标注样本：{len(annotated)}")
    print(f"已定论样本：{len(truth)}")
    print(f"覆盖率：{len(truth) / len(templates):.1%}" if templates else "覆盖率：0")
    print(f"分歧率：{led.disagreement_rate():.1%}")
    print(f"待仲裁：{len(led.unresolved_cases())}")
    per_agent: dict[str, int] = {}
    for t in templates:
        per_agent[t.agent_id] = per_agent.get(t.agent_id, 0) + 1
    done: dict[str, int] = {}
    for cid in annotated:
        for t in templates:
            if t.case_id == cid:
                done[t.agent_id] = done.get(t.agent_id, 0) + 1
    print("\n分 Agent 进度：")
    for agent in sorted(per_agent):
        print(f"  {agent}: {done.get(agent, 0)}/{per_agent[agent]}")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    """算一致率。"""
    led, _ = _load_ledger(args.ledger)
    result = evaluate_e1(led)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0 if result.passed else 1


# ----------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="E1 主金标集标注工作流"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("verify", help="校验场景集结构")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("worklist", help="生成标注工作单")
    p.add_argument("--annotator", required=True)
    p.add_argument("--agent", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--all", action="store_true",
                   help="包含已标注的样本")
    p.add_argument("--ledger", default=None)
    p.set_defaults(func=cmd_worklist)

    p = sub.add_parser("import", help="导入标注结果")
    p.add_argument("--file", required=True)
    p.add_argument("--ledger", required=True)
    p.add_argument("--arbitration", action="store_true",
                   help="按仲裁裁定导入")
    p.set_defaults(func=cmd_import)

    p = sub.add_parser("status", help="查看进度与分歧率")
    p.add_argument("--ledger", required=True)
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("score", help="计算门禁一致率")
    p.add_argument("--ledger", required=True)
    p.set_defaults(func=cmd_score)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
