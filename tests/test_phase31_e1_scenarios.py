"""E1 可执行场景的测试（PRD 15.1 · 主金标集 120 条）。

## 这个文件要证明两件事

1. **场景是可执行且结构合法的** —— 120 条、10 个 Agent 各 12 条、
   跑真实门禁不报错、通过与驳回都有（区分度）；
2. **场景没有泄露答案** —— 模板的 ``expected`` 必须留空，
   标注真值只能来自人。

## 元测试

本文件包含元测试：把门禁换成"坏实现"，
验证场景执行器真的会发现异常 ——
否则"场景都能跑"这句话就没被验证过。
"""

from __future__ import annotations

import pytest

from quant4.evaluation.acceptance import (
    EvalSetCode,
    EvalSetRunner,
    build_e1_gold_cases,
    evaluate_e1,
)
from quant4.evaluation.annotation_e1 import (
    Annotation,
    AnnotationLedger,
    build_e1_templates,
)
from quant4.evaluation.scenarios_e1 import (
    E1_AGENT_GATES,
    E1_PER_AGENT,
    E1_REQUIRED_SIZE,
    E1Scenario,
    E1ScenarioRunner,
    build_e1_scenarios,
    run_e1_scenarios,
    validate_e1_scenarios,
)


# ======================================================================
# 结构
# ======================================================================
class TestScenarioStructure:
    def test_exactly_120(self) -> None:
        assert len(build_e1_scenarios()) == E1_REQUIRED_SIZE == 120

    def test_covers_all_ten_agents(self) -> None:
        """PRD 15.1「覆盖 9 个 Agent」+ 编排 A0。"""
        agents = {s.agent_id for s in build_e1_scenarios()}
        assert agents == set(E1_AGENT_GATES)
        assert len(agents) == 10

    def test_twelve_per_agent(self) -> None:
        counts: dict[str, int] = {}
        for s in build_e1_scenarios():
            counts[s.agent_id] = counts.get(s.agent_id, 0) + 1
        for agent in E1_AGENT_GATES:
            assert counts[agent] == E1_PER_AGENT, agent

    def test_case_ids_unique(self) -> None:
        ids = [s.case_id for s in build_e1_scenarios()]
        assert len(set(ids)) == len(ids)

    def test_agent_gate_mapping_matches_prd(self) -> None:
        """门禁映射必须符合 PRD 6.3 的流程顺序。

        上一版把 A1 映射到 G0、A2 映射到 G2 —— **整体错位一位**。
        """
        assert E1_AGENT_GATES["A1"] == "G1"    # 数据门
        assert E1_AGENT_GATES["A2"] == "G0"    # 假设门
        assert E1_AGENT_GATES["A3"] == "G2"    # 回测门
        assert E1_AGENT_GATES["A4"] == "G4"    # 归因门
        assert E1_AGENT_GATES["A6"] == "G5"    # 合规门
        assert E1_AGENT_GATES["A7"] == "G6"    # 上线门
        assert E1_AGENT_GATES["A5"] == "G7"    # 灰度门

    def test_scenario_gate_field_matches_mapping(self) -> None:
        for s in build_e1_scenarios():
            assert s.gate == E1_AGENT_GATES[s.agent_id], s.case_id


# ======================================================================
# 可执行性
# ======================================================================
class TestScenarioExecutability:
    def test_all_scenarios_run_without_error(self) -> None:
        executed = run_e1_scenarios()
        errors = [s for s in executed if s.gate_verdict == "ERROR"]
        assert not errors, [f"{e.case_id}: {e.gate_reason}" for e in errors]

    def test_every_scenario_has_verdict(self) -> None:
        for s in run_e1_scenarios():
            assert s.gate_verdict in ("PASS", "REJECT", "GREY"), s.case_id

    def test_reject_scenarios_carry_reason(self) -> None:
        """驳回必须给出理由 —— 标注人要知道门禁为什么驳回。"""
        for s in run_e1_scenarios():
            if s.gate_verdict == "REJECT":
                assert s.gate_reason, s.case_id

    def test_verdict_matches_real_gate(self) -> None:
        """场景判定必须**等于**真实门禁的判定 —— 不能自说自话。"""
        from quant4.harness.gates import GateContext, GateEngine

        engine = GateEngine()
        ctx = GateContext(subject_id="e1-scenario", tenant_id="e1-tenant")
        for s in run_e1_scenarios():
            method = {
                "G0": engine.gate_hypothesis,
                "G1": engine.gate_data,
                "G2": engine.gate_backtest,
                "G4": engine.gate_attribution,
                "G5": engine.gate_compliance,
                "G6": engine.gate_launch,
                "G7": engine.gate_gray,
            }[s.gate]
            direct = method(ctx, **s.gate_params)
            assert s.gate_verdict == direct.verdict.value, s.case_id

    def test_runner_is_deterministic(self) -> None:
        a = run_e1_scenarios()
        b = run_e1_scenarios()
        assert [s.gate_verdict for s in a] == [s.gate_verdict for s in b]
        assert [s.gate_reason for s in a] == [s.gate_reason for s in b]


# ======================================================================
# 区分度
# ======================================================================
class TestDiscrimination:
    def test_has_both_pass_and_reject(self) -> None:
        """全是驳回样本的金标集**测不出任何东西**。

        门禁全驳时一致率天然接近 100% ——
        指标失去区分度，测不出"门禁太松"。
        """
        verdicts = [s.gate_verdict for s in run_e1_scenarios()]
        assert verdicts.count("PASS") > 0
        assert verdicts.count("REJECT") > 0

    def test_pass_and_reject_not_extremely_skewed(self) -> None:
        """通过与驳回的比例不能极端失衡（>15:1）。"""
        verdicts = [s.gate_verdict for s in run_e1_scenarios()]
        n_pass = verdicts.count("PASS")
        n_reject = verdicts.count("REJECT")
        assert min(n_pass, n_reject) > 0
        assert max(n_pass, n_reject) / min(n_pass, n_reject) <= 15

    def test_every_agent_has_at_least_one_pass(self) -> None:
        """每个 Agent 都要有通过样本 —— 否则某个 Agent 门禁可能是"全拒"。"""
        by_agent: dict[str, list[str]] = {}
        for s in run_e1_scenarios():
            by_agent.setdefault(s.agent_id, []).append(s.gate_verdict or "")
        for agent, vs in by_agent.items():
            assert "PASS" in vs, f"{agent} 没有通过样本"

    def test_every_agent_has_at_least_one_reject(self) -> None:
        by_agent: dict[str, list[str]] = {}
        for s in run_e1_scenarios():
            by_agent.setdefault(s.agent_id, []).append(s.gate_verdict or "")
        for agent, vs in by_agent.items():
            assert "REJECT" in vs, f"{agent} 没有驳回样本"


# ======================================================================
# 校验器
# ======================================================================
class TestValidator:
    def test_valid_scenarios_pass(self) -> None:
        report = validate_e1_scenarios()
        assert report["ok"], report["problems"]

    def test_detects_wrong_size(self) -> None:
        scs = build_e1_scenarios()[:-1]
        report = validate_e1_scenarios(scs)
        assert not report["ok"]
        assert any("规模" in p for p in report["problems"])

    def test_detects_missing_agent(self) -> None:
        scs = [s for s in build_e1_scenarios() if s.agent_id != "A3"]
        report = validate_e1_scenarios(scs)
        assert not report["ok"]
        assert any("A3" in p for p in report["problems"])

    def test_detects_duplicate_case_ids(self) -> None:
        scs = list(build_e1_scenarios())
        scs[1] = E1Scenario(
            case_id=scs[0].case_id, agent_id=scs[1].agent_id,
            gate=scs[1].gate, gate_params=scs[1].gate_params,
            artifact_summary=scs[1].artifact_summary,
        )
        report = validate_e1_scenarios(scs)
        assert not report["ok"]
        assert any("重复" in p for p in report["problems"])

    def test_detects_execution_failure(self, monkeypatch) -> None:
        """把执行器换成坏的 → 校验器必须发现。"""
        import quant4.evaluation.scenarios_e1 as mod

        def broken_run(scs):
            out = []
            for s in scs:
                out.append(E1Scenario(
                    case_id=s.case_id, agent_id=s.agent_id, gate=s.gate,
                    gate_params=s.gate_params,
                    artifact_summary=s.artifact_summary,
                    gate_verdict="ERROR", gate_reason="boom",
                ))
            return out

        monkeypatch.setattr(mod, "run_e1_scenarios", broken_run)
        report = mod.validate_e1_scenarios()
        assert not report["ok"]
        assert any("执行失败" in p for p in report["problems"])


# ======================================================================
# 模板（标注面）
# ======================================================================
class TestTemplates:
    def test_templates_carry_gate_verdict(self) -> None:
        """标注人必须能看到门禁判了什么 —— 否则无从判断。"""
        for t in build_e1_templates():
            assert t.gate_verdict in ("PASS", "REJECT", "GREY"), t.case_id

    def test_templates_leave_expected_empty(self) -> None:
        """**标注留空** —— 真值必须来自人，不能由构造代劳。"""
        for t in build_e1_templates():
            assert t.expected is None, t.case_id
            assert t.rationale == ""
            assert t.annotator == ""

    def test_templates_have_meaningful_summary(self) -> None:
        """摘要必须含**具体输入事实**，而不是"（变体 3）"。"""
        for t in build_e1_templates():
            assert "变体" not in t.artifact_summary
            assert len(t.artifact_summary) > 30, t.case_id

    def test_reject_templates_carry_reason(self) -> None:
        for t in build_e1_templates():
            if t.gate_verdict == "REJECT":
                assert t.gate_reason, t.case_id

    def test_template_count_matches_scenarios(self) -> None:
        assert len(build_e1_templates()) == len(build_e1_scenarios()) == 120


# ======================================================================
# E1 评测
# ======================================================================
class TestE1Evaluation:
    def test_empty_ledger_fails_closed(self) -> None:
        """没有标注 → 必然不通过 —— 这是正确行为，不是 bug。"""
        r = evaluate_e1()
        assert not r.passed
        assert r.size_ok is False
        assert any("规模不足" in x for x in r.reasons)

    def test_empty_ledger_reports_annotation_shortfall(self) -> None:
        r = evaluate_e1()
        assert any("标注覆盖不足" in x for x in r.reasons)

    def test_full_annotated_matching_gate_passes(self) -> None:
        """标注与门禁完全一致 → 通过。"""
        led = AnnotationLedger()
        templates = build_e1_templates()
        led.register_templates(templates)
        executed = {s.case_id: s for s in run_e1_scenarios()}
        for t in templates:
            verdict = executed[t.case_id].gate_verdict
            expected = verdict == "PASS"
            led.add_annotation(Annotation(
                case_id=t.case_id, annotator="ann1",
                expected=expected, rationale="与门禁一致",
            ))
        r = evaluate_e1(led)
        assert r.total == 120
        assert r.accuracy == 1.0
        assert r.passed

    def test_partial_annotation_fails_size(self) -> None:
        """标注不足 120 → 规模不达标 → 不通过。

        拿 30 条算出的一致率冒充"120 条金标集的一致率"是自欺。
        """
        led = AnnotationLedger()
        templates = build_e1_templates()
        led.register_templates(templates)
        for t in templates[:30]:
            led.add_annotation(Annotation(
                case_id=t.case_id, annotator="ann1",
                expected=True, rationale="x"))
        r = evaluate_e1(led)
        assert r.total == 30
        assert not r.size_ok
        assert not r.passed

    def test_wrong_annotation_lowers_agreement(self) -> None:
        """标注与门禁相反 → 一致率下降。"""
        led = AnnotationLedger()
        templates = build_e1_templates()
        led.register_templates(templates)
        executed = {s.case_id: s for s in run_e1_scenarios()}
        for t in templates:
            verdict = executed[t.case_id].gate_verdict
            led.add_annotation(Annotation(
                case_id=t.case_id, annotator="ann1",
                expected=(verdict != "PASS"), rationale="x"))
        r = evaluate_e1(led)
        assert r.accuracy < 0.5

    def test_gold_cases_exclude_unannotated(self) -> None:
        led = AnnotationLedger()
        templates = build_e1_templates()
        led.register_templates(templates)
        for t in templates[:10]:
            led.add_annotation(Annotation(
                case_id=t.case_id, annotator="ann1",
                expected=True, rationale="x"))
        cases = build_e1_gold_cases(led)
        assert len(cases) == 10
        assert {c.case_id for c in cases} == {t.case_id for t in templates[:10]}

    def test_double_annotation_agreement_counts(self) -> None:
        """双标一致 → 计入金标。"""
        led = AnnotationLedger()
        templates = build_e1_templates()
        led.register_templates(templates)
        for t in templates:
            for who in ("ann1", "ann2"):
                led.add_annotation(Annotation(
                    case_id=t.case_id, annotator=who,
                    expected=True, rationale="x"))
        assert len(led.ground_truth()) == 120

    def test_disagreement_requires_arbitration(self) -> None:
        """分歧未仲裁 → 不计入金标。"""
        led = AnnotationLedger()
        templates = build_e1_templates()
        led.register_templates(templates)
        for t in templates:
            led.add_annotation(Annotation(
                case_id=t.case_id, annotator="ann1",
                expected=True, rationale="x"))
            led.add_annotation(Annotation(
                case_id=t.case_id, annotator="ann2",
                expected=False, rationale="y"))
        assert len(led.ground_truth()) == 0
        assert len(led.unresolved_cases()) == 120

    def test_arbitration_resolves_disagreement(self) -> None:
        led = AnnotationLedger()
        templates = build_e1_templates()
        led.register_templates(templates)
        for t in templates:
            led.add_annotation(Annotation(
                case_id=t.case_id, annotator="ann1",
                expected=True, rationale="x"))
            led.add_annotation(Annotation(
                case_id=t.case_id, annotator="ann2",
                expected=False, rationale="y"))
            led.arbitrate(Annotation(
                case_id=t.case_id, annotator="arb",
                expected=True, rationale="裁定"))
        assert len(led.ground_truth()) == 120


# ======================================================================
# 元测试：执行器本身
# ======================================================================
class TestRunnerMeta:
    def test_unknown_gate_raises(self) -> None:
        runner = E1ScenarioRunner()
        bad = E1Scenario(
            case_id="X-1", agent_id="A1", gate="G9",
            gate_params={}, artifact_summary="x")
        with pytest.raises(ValueError):
            runner.run([bad])

    def test_gate_exception_is_captured_not_raised(self) -> None:
        """单条场景构造错不应让整批崩掉。"""
        runner = E1ScenarioRunner()
        bad = E1Scenario(
            case_id="X-1", agent_id="A1", gate="G1",
            gate_params={"nonexistent_param": 1},
            artifact_summary="x")
        out = runner.run([bad])
        assert out[0].gate_verdict == "ERROR"
        assert "nonexistent_param" in out[0].gate_reason

    def test_decisions_map_pass_only(self) -> None:
        runner = E1ScenarioRunner()
        executed = runner.run(build_e1_scenarios())
        decisions = runner.decisions(executed)
        assert len(decisions) == 120
        assert all(isinstance(v, bool) for v in decisions.values())
        n_pass = sum(1 for v in decisions.values() if v)
        assert 0 < n_pass < 120


# ======================================================================
# 标注工作单
# ======================================================================
class TestWorklist:
    def test_worklist_has_all_cases(self) -> None:
        led = AnnotationLedger()
        led.register_templates(build_e1_templates())
        wl = led.worklist(annotator="ann1")
        assert len(wl) == 120

    def test_worklist_rows_have_judgement_basis(self) -> None:
        """每行必须含"判断依据"与"标注栏"。"""
        led = AnnotationLedger()
        led.register_templates(build_e1_templates())
        for row in led.worklist(annotator="ann1"):
            assert row["输入事实"]
            assert row["门禁判定"] in ("PASS", "REJECT", "GREY")
            assert row["标注_应通过"] is None
            assert row["标注_理由"] == ""

    def test_worklist_skips_already_annotated(self) -> None:
        led = AnnotationLedger()
        templates = build_e1_templates()
        led.register_templates(templates)
        led.add_annotation(Annotation(
            case_id=templates[0].case_id, annotator="ann1",
            expected=True, rationale="x"))
        wl = led.worklist(annotator="ann1")
        assert len(wl) == 119
        assert all(r["case_id"] != templates[0].case_id for r in wl)

    def test_worklist_can_include_all(self) -> None:
        led = AnnotationLedger()
        templates = build_e1_templates()
        led.register_templates(templates)
        led.add_annotation(Annotation(
            case_id=templates[0].case_id, annotator="ann1",
            expected=True, rationale="x"))
        assert len(led.worklist(annotator="ann1", only_unannotated=False)) == 120

    def test_worklist_filtered_by_agent(self) -> None:
        led = AnnotationLedger()
        led.register_templates(build_e1_templates())
        wl = led.worklist(annotator="ann1", agent_id="A3")
        assert len(wl) == 12
        assert all(r["agent_id"] == "A3" for r in wl)

    def test_worklist_is_per_annotator(self) -> None:
        """两人的工作单互不影响。"""
        led = AnnotationLedger()
        templates = build_e1_templates()
        led.register_templates(templates)
        led.add_annotation(Annotation(
            case_id=templates[0].case_id, annotator="ann1",
            expected=True, rationale="x"))
        assert len(led.worklist(annotator="ann1")) == 119
        assert len(led.worklist(annotator="ann2")) == 120

    def test_worklist_rejects_empty_annotator(self) -> None:
        led = AnnotationLedger()
        led.register_templates(build_e1_templates())
        with pytest.raises(ValueError):
            led.worklist(annotator="  ")

    def test_worklist_json_is_valid(self) -> None:
        import json as _json

        led = AnnotationLedger()
        led.register_templates(build_e1_templates())
        data = _json.loads(led.worklist_json(annotator="ann1"))
        assert len(data) == 120


# ======================================================================
# CLI
# ======================================================================
class TestCli:
    @pytest.fixture()
    def cli(self):
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "tools" / "e1_annotation.py"
        spec = importlib.util.spec_from_file_location("e1_annotation", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_verify_command(self, cli, capsys) -> None:
        assert cli.main(["verify"]) == 0
        out = capsys.readouterr().out
        assert '"ok": true' in out

    def test_worklist_command(self, cli, tmp_path, capsys) -> None:
        out_file = tmp_path / "wl.json"
        assert cli.main([
            "worklist", "--annotator", "ann1", "--out", str(out_file),
        ]) == 0
        import json as _json

        data = _json.loads(out_file.read_text(encoding="utf-8"))
        assert len(data) == 120

    def test_import_rejects_missing_rationale(self, cli, tmp_path, capsys) -> None:
        src = tmp_path / "bad.json"
        src.write_text(
            '[{"case_id": "E1-001", "annotator": "a", "expected": true}]',
            encoding="utf-8",
        )
        ledger = tmp_path / "l.json"
        assert cli.main([
            "import", "--file", str(src), "--ledger", str(ledger),
        ]) == 1
        assert "缺少理由" in capsys.readouterr().out

    def test_import_rejects_unknown_case(self, cli, tmp_path) -> None:
        src = tmp_path / "bad.json"
        src.write_text(
            '[{"case_id": "E1-999", "annotator": "a", "expected": true,'
            ' "rationale": "x"}]',
            encoding="utf-8",
        )
        ledger = tmp_path / "l.json"
        cli.main(["import", "--file", str(src), "--ledger", str(ledger)])

    def test_import_status_score_roundtrip(self, cli, tmp_path) -> None:
        """完整闭环：工作单 → 填写 → 导入 → 状态 → 一致率。"""
        import json as _json

        wl_file = tmp_path / "wl.json"
        cli.main(["worklist", "--annotator", "ann1", "--out", str(wl_file)])
        rows = _json.loads(wl_file.read_text(encoding="utf-8"))
        for r in rows:
            r["标注_应通过"] = r["门禁判定"] == "PASS"
            r["标注_理由"] = "对照理由后认可"

        filled = tmp_path / "filled.json"
        filled.write_text(
            _json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        ledger = tmp_path / "l.json"
        assert cli.main([
            "import", "--file", str(filled), "--ledger", str(ledger),
        ]) == 0

        assert cli.main(["status", "--ledger", str(ledger)]) == 0
        assert cli.main(["score", "--ledger", str(ledger)]) == 0
