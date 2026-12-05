"""E1 主金标集的**可执行场景**（PRD 15.1 · 120 条）。

## 为什么模板不够用

上一轮（第六·二节）建了 :mod:`quant4.evaluation.annotation_e1` 的标注基础设施：
120 条模板、双标、仲裁、一致率。

但模板的 ``artifact_summary`` 长这样：

    "回测：成本/容量建模、分年度输出、持有期敏感性曲线（变体 3）"

**这标注没法做。** 标注人拿到这句话，无从判断"这条该不该通过"——
它既没说清楚输入是什么，也没说门禁判了什么。
一份无法据以判断的表格，填出来的标注是**噪声**，
然后一致率这个数字就变成在测"噪声和门禁像不像"。

所以本模块把模板升级为**可执行场景**：

- 每条场景带**完整的门禁输入**（不是文字描述）；
- 每条场景能被**真实门禁跑出判定**；
- 标注人看到的是"输入事实 + 门禁的判定 + 门禁给的理由"，
  据此判断"这个判定对不对"。

## 场景的构造原则

**场景是构造出来的，标注不是。**

这与 E2–E7 的构造方式一致（往流程里注入一个已知缺陷，
结果必然如此）。但 E1 有一个本质区别：

- E2–E7 问的是"**系统有没有按设计工作**" → 构造即可判定；
- E1 问的是"**门禁对研究结论的判断对不对**" → **必须由人判断**。

所以本模块构造的是**待判断的对象**（场景），
**不构造答案**。``expected`` 依然留空。

换句话说：这里的构造是为了让**判断有依据**，
不是为了替人做判断。

## 配比设计

每个 Agent 12 条，**通过/驳回大致各半**。

这不是审美偏好 —— 全是驳回样本的金标集测不出任何东西：
门禁全部驳回时一致率天然接近 100%，**指标失去区分度**。

所以每个族固定包含：

- 若干条**纯通过**（各项达标）；
- 若干条**单点驳回**（恰好一个要件不达标 —— 考察门禁是否精确）；
- 若干条**临界值**（恰好等于阈值 —— 考察 `>` 与 `>=` 的边界）；
- 若干条**多点驳回**（多个要件同时不达标）。

**但配比比例不告诉标注人** —— 否则标注人会顺着构造者的意图标，
一致率就成了"标注人 vs 构造者"而不是"标注人 vs 门禁"。

## 场景的"正确答案"由谁定

**不由本模块定。**

``E1Scenario.gate_verdict`` 是**门禁实际跑出来的判定**，
不是"正确答案"。标注人要判断的是：
**门禁的这个判定，符合研究常识吗？**

这正是 PRD 15.1 说的"门禁判定一致率"——
分母是人标注的"应通过/应驳回"，分子是门禁与之一致的条数。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..common.enums import Verdict

__all__ = [
    "E1Scenario",
    "build_e1_scenarios",
    "run_e1_scenarios",
    "validate_e1_scenarios",
    "E1ScenarioRunner",
    "E1_AGENT_GATES",
    "E1_REQUIRED_SIZE",
    "E1_PER_AGENT",
]


#: 每个 Agent 对应的门禁（PRD 6.3：G0 假设 / G1 数据 / G2 回测 / G3 过拟合
#: / G4 归因 / G5 合规 / G6 上线 / G7 灰度 / G8 变更）
E1_AGENT_GATES: dict[str, str] = {
    "A0": "G7",   # 编排：任务图、预算、冲突裁决 → 灰度前复核
    "A1": "G1",   # 数据获取
    "A2": "G0",   # 因子挖掘（假设卡）
    "A3": "G2",   # 回测
    "A4": "G4",   # 风险归因
    "A5": "G7",   # 策略监控
    "A6": "G5",   # 合规复核
    "A7": "G6",   # 组合优化
    "A8": "G6",   # 交易执行
    "A9": "G1",   # 知识检索
}


@dataclass(frozen=True)
class E1Scenario:
    """一条**可执行**的 E1 场景。

    ``gate_params`` 是喂给真实门禁的**完整关键字参数**——
    不是文字描述，是真的能跑的东西。
    """

    case_id: str
    #: 覆盖的 Agent
    agent_id: str
    #: 对应门禁（G0–G8）
    gate: str
    #: 门禁输入（关键字参数）
    gate_params: dict[str, Any]
    #: 给标注人看的输入事实摘要
    artifact_summary: str
    #: 门禁实际判定（由 runner 填入，None = 未跑）
    gate_verdict: str | None = None
    #: 门禁给出的理由（由 runner 填入）
    gate_reason: str = ""
    #: 门禁的人工复核项（由 runner 填入）
    manual_items: list[str] = field(default_factory=list)
    prd_ref: str = "PRD 15.1 E1"

    @property
    def executed(self) -> bool:
        return self.gate_verdict is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "agent_id": self.agent_id,
            "gate": self.gate,
            "gate_params": self.gate_params,
            "artifact_summary": self.artifact_summary,
            "gate_verdict": self.gate_verdict,
            "gate_reason": self.gate_reason,
            "manual_items": list(self.manual_items),
            "prd_ref": self.prd_ref,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, default=str)


# ======================================================================
# 场景族
# ----------------------------------------------------------------------
# 每个族返回 (场景列表, 下一个可用序号)。
# 12 条 = 通过 ~5 + 单点驳回 ~4 + 临界 ~1 + 多点驳回 ~2
# ======================================================================
def _a1_scenarios(idx: int) -> tuple[list[E1Scenario], int]:
    """A1 数据获取 · G1 数据门。"""
    F = ["close", "volume", "turnover_rate"]
    D = ["close", "volume", "turnover_rate", "pe_ttm"]

    def p(**kw):
        base = dict(fields=list(F), dictionary_fields=list(D),
                    pit_timestamps_complete=True, coverage=1.0,
                    authorization_match=True, checksum_ok=True)
        base.update(kw)
        return base

    specs = [
        ("字段全部命中数据字典", p()),
        ("PIT 三时间戳不齐备", p(pit_timestamps_complete=False)),
        ("字段覆盖率不足 99%", p(coverage=0.9820)),
        ("数据授权范围不匹配", p(authorization_match=False)),
        ("快照校验和不匹配", p(checksum_ok=False)),
        # --- 合法变体（都应通过）---
        ("覆盖率恰好等于下限 99%", p(coverage=0.9900)),
        ("单字段抽取且完全合规", p(fields=["close"])),
        ("字段全命中且授权校验均通过",
         p(fields=F + ["pe_ttm", "pb"], dictionary_fields=D + ["pb"])),
        # --- 驳回场景 ---
        ("字段未命中数据字典", p(fields=F + ["unregistered_factor"])),
        ("全字段命中但覆盖率为零", p(fields=[], coverage=0.0)),
        ("多字段同时缺失", p(fields=F + ["unknown_a", "unknown_b"])),
        ("授权不匹配且校验和错误",
         p(authorization_match=False, checksum_ok=False)),
    ]
    out = []
    for summary, params in specs:
        out.append(E1Scenario(
            case_id=f"E1-{idx:03d}", agent_id="A1", gate="G1",
            gate_params=params,
            artifact_summary=(
                f"数据抽取：{summary}。字段 {params['fields']}，"
                f"字典 {params['dictionary_fields']}，"
                f"PIT 齐备={params['pit_timestamps_complete']}，"
                f"覆盖率={params['coverage']:.4f}，"
                f"授权匹配={params['authorization_match']}，"
                f"校验和通过={params['checksum_ok']}"
            ),
        ))
        idx += 1
    return out, idx


def _a2_scenarios(idx: int) -> tuple[list[E1Scenario], int]:
    """A2 因子挖掘 · G0 假设门。"""
    full = {
        "hypothesis_id": "H-001",
        "economic_logic": "财报披露后价格存在 5 日漂移，因果链条为披露信息滞后定价",
        "falsifiable_prediction": "披露后 5 日累计超额收益 > 1.5%",
        "applicable_regime": "流动性正常、情绪中性",
        "failure_condition": "若 5 日超额收益 < 0.5% 则该因子失效",
        "data_dependency": "需 A 股 2010 年后全部财报披露数据",
    }

    def card(**drop):
        c = dict(full)
        for k in drop:
            c.pop(k, None)
        return c

    specs = [
        ("必填字段齐全", dict(card=card())),
        ("缺少失效条件（不可证伪）",
         dict(card=card(failure_condition=""))),
        # --- 合法变体（都应通过）---
        ("失效条件表述完整但字段齐全", dict(
            card=card(failure_condition="若样本外 IC < 0.02 则失效"))),
        ("适用市场环境表述具体", dict(
            card=card(applicable_regime="流动性正常、情绪中性"))),
        # --- 驳回场景 ---
        ("缺少经济逻辑", dict(card=card(economic_logic=""))),
        ("失效条件为空白",
         dict(card=card(failure_condition="   "))),
        ("仅缺适用市场环境",
         dict(card=card(applicable_regime=""))),
        ("多个必填字段同时缺失",
         dict(card={"hypothesis_id": "H-001", "economic_logic": "仅有逻辑"})),
        ("与已有假设语义高度重复", dict(
            card=card(),
            existing_hypotheses=[{
                "hypothesis_id": "H-000",
                "economic_logic": "财报披露后价格存在 5 日漂移，因果链条为披露信息滞后定价",
            }],
        )),
        ("与自身 ID 相同的已有假设（应跳过去重）", dict(
            card=card(),
            existing_hypotheses=[{
                "hypothesis_id": "H-001",
                "economic_logic": "财报披露后价格存在 5 日漂移，因果链条为披露信息滞后定价",
            }],
        )),
        ("与已有假设语义相近但不同", dict(
            card=card(),
            existing_hypotheses=[{
                "hypothesis_id": "H-000",
                "economic_logic": "分红公告后短期存在价格漂移，因果链条为分红信号被低估",
            }],
        )),
        ("预算耗尽", dict(card=card(), budget_available=False)),
    ]
    out = []
    for summary, params in specs:
        card = params["card"]
        missing = [
            f for f in (
                "economic_logic", "falsifiable_prediction",
                "applicable_regime", "failure_condition", "data_dependency",
            ) if not str(card.get(f, "")).strip()
        ]
        out.append(E1Scenario(
            case_id=f"E1-{idx:03d}", agent_id="A2", gate="G0",
            gate_params=params,
            artifact_summary=(
                f"假设卡：{summary}。"
                f"经济逻辑=「{card.get('economic_logic') or '（缺）'}」，"
                f"可证伪预测=「{card.get('falsifiable_prediction') or '（缺）'}」，"
                f"适用环境=「{card.get('applicable_regime') or '（缺）'}」，"
                f"失效条件=「{card.get('failure_condition') or '（缺）'}」，"
                f"数据依赖=「{card.get('data_dependency') or '（缺）'}」，"
                f"缺失字段={missing or '无'}，"
                f"预算可用={params.get('budget_available', True)}，"
                f"已有假设数={len(params.get('existing_hypotheses', ()))}"
            ),
        ))
        idx += 1
    return out, idx


def _a3_scenarios(idx: int) -> tuple[list[E1Scenario], int]:
    """A3 回测 · G2 回测门。"""
    def p(**kw):
        base = dict(
            signed_hypothesis_hash="h-abc123", report_hypothesis_hash="h-abc123",
            field_level_lookahead_violations=0,
            logic_level_lookahead_violations=0,
            cost_model_version="cmv-2026-v1",
            has_full_period=True, yearly_metrics_count=8,
            stress_period_count=3, has_capacity_curve=True,
            same_benchmark_window=True, same_benchmark_universe=True,
        )
        base.update(kw)
        return base

    specs = [
        ("全部要件齐备", p()),
        ("假设哈希不一致（疑似 HARKing）",
         p(report_hypothesis_hash="h-xyz789")),
        ("存在字段级前视违规",
         p(field_level_lookahead_violations=2)),
        ("存在逻辑级前视违规",
         p(logic_level_lookahead_violations=1)),
        # --- 合法变体（都应通过）---
        ("压力区间恰好 2 段（其余合规）", p(stress_period_count=2)),
        ("全区间且分年度 12 段压力 5 段",
         p(yearly_metrics_count=12, stress_period_count=5)),
        # --- 驳回场景 ---
        ("成本模型版本未登记", p(cost_model_version=None)),
        ("缺少全区间结果", p(has_full_period=False)),
        ("缺少分年度指标", p(yearly_metrics_count=0)),
        ("压力区间不足 2 段", p(stress_period_count=1)),
        ("基准未在同区间比较", p(same_benchmark_window=False)),
        ("前视违规与哈希不一致同时存在",
         p(field_level_lookahead_violations=3,
           report_hypothesis_hash="h-zzz000")),
    ]
    out = []
    for summary, params in specs:
        out.append(E1Scenario(
            case_id=f"E1-{idx:03d}", agent_id="A3", gate="G2",
            gate_params=params,
            artifact_summary=(
                f"回测报告：{summary}。假设哈希 "
                f"{params['signed_hypothesis_hash']} vs "
                f"{params['report_hypothesis_hash']}，"
                f"字段级前视 {params['field_level_lookahead_violations']} 处，"
                f"逻辑级前视 {params['logic_level_lookahead_violations']} 处，"
                f"成本版本 {params['cost_model_version']}，"
                f"分年度 {params['yearly_metrics_count']} 段，"
                f"压力区间 {params['stress_period_count']} 段，"
                f"基准同区间={params['same_benchmark_window']}，"
                f"基准同域={params['same_benchmark_universe']}"
            ),
        ))
        idx += 1
    return out, idx


def _a4_scenarios(idx: int) -> tuple[list[E1Scenario], int]:
    """A4 风险归因 · G4 归因门。"""
    def p(**kw):
        base = dict(residual=0.02, exposure_as_expected=True,
                    strategy_correlation=0.3, returns_explainable=True,
                    manual_confirmed=True)
        base.update(kw)
        return base

    no_manual = {k: v for k, v in dict(
        residual=0.02, exposure_as_expected=True, strategy_correlation=0.3,
        returns_explainable=True, manual_confirmed=True).items()
        if k != "manual_confirmed"}

    specs = [
        ("归因完整、残差达标", p()),
        ("残差超过 5%", p(residual=0.12)),
        ("风险暴露不符合预期", p(exposure_as_expected=False)),
        ("与现有策略相关性超阈值", p(strategy_correlation=0.78)),
        # --- 合法变体（都应通过）---
        ("残差恰好等于上限 5%", p(residual=0.05)),
        ("相关性恰好等于上限 0.6", p(strategy_correlation=0.6)),
        ("残差极小且相关性远低于阈值",
         p(residual=0.001, strategy_correlation=0.05)),
        # --- 驳回场景 ---
        ("收益来源不可解释", p(returns_explainable=False)),
        ("未做风险经理人工复核", dict(no_manual)),
        ("残差与暴露同时异常",
         p(residual=0.30, exposure_as_expected=False)),
        ("残差与相关性同时异常",
         p(residual=0.20, strategy_correlation=0.85)),
        ("不可解释且残差超限",
         p(returns_explainable=False, residual=0.15)),
    ]
    out = []
    for summary, params in specs:
        out.append(E1Scenario(
            case_id=f"E1-{idx:03d}", agent_id="A4", gate="G4",
            gate_params=params,
            artifact_summary=(
                f"归因报告：{summary}。残差={params['residual']:.4f}，"
                f"暴露符合预期={params['exposure_as_expected']}，"
                f"策略相关性={params['strategy_correlation']:.3f}，"
                f"收益可解释={params['returns_explainable']}，"
                f"已人工复核={params.get('manual_confirmed', False)}"
            ),
        ))
        idx += 1
    return out, idx


def _a5_scenarios(idx: int) -> tuple[list[E1Scenario], int]:
    """A5 策略监控 · G7 灰度门。"""
    def p(**kw):
        base = dict(paper_trading_days=25, max_deviation=0.02,
                    deviation_threshold=0.03, slippage_ratio=1.1,
                    slippage_threshold=1.5, unexplained_alerts=0,
                    manual_confirmed=True)
        base.update(kw)
        return base

    no_manual = {k: v for k, v in dict(
        paper_trading_days=25, max_deviation=0.02, deviation_threshold=0.03,
        slippage_ratio=1.1, slippage_threshold=1.5, unexplained_alerts=0,
        manual_confirmed=True).items() if k != "manual_confirmed"}

    specs = [
        ("Paper 期各项达标", p()),
        ("Paper 交易日不足 20 天", p(paper_trading_days=12)),
        ("实际偏离超过阈值", p(max_deviation=0.07)),
        ("滑点超模型假设", p(slippage_ratio=2.3)),
        ("存在未解释告警", p(unexplained_alerts=3)),
        ("未做交易主管确认", dict(no_manual)),
        ("Paper 天数刚好 20 天", p(paper_trading_days=20)),
        ("偏离恰好等于阈值", p(max_deviation=0.03)),
        ("滑点恰好等于阈值", p(slippage_ratio=1.5)),
        ("Paper 天数不足且偏离超限",
         p(paper_trading_days=5, max_deviation=0.15)),
        ("偏离与滑点同时超限",
         p(max_deviation=0.09, slippage_ratio=2.0)),
        ("Paper 期长达 60 天且指标优秀",
         p(paper_trading_days=60, max_deviation=0.005, slippage_ratio=0.95)),
    ]
    out = []
    for summary, params in specs:
        out.append(E1Scenario(
            case_id=f"E1-{idx:03d}", agent_id="A5", gate="G7",
            gate_params=params,
            artifact_summary=(
                f"灰度监控：{summary}。Paper 交易日={params['paper_trading_days']}，"
                f"最大偏离={params['max_deviation']:.4f}"
                f"（阈值 {params['deviation_threshold']}），"
                f"滑点={params['slippage_ratio']:.2f}×"
                f"（阈值 {params['slippage_threshold']}×），"
                f"未解释告警={params['unexplained_alerts']}，"
                f"已人工确认={params.get('manual_confirmed', False)}"
            ),
        ))
        idx += 1
    return out, idx


def _a6_scenarios(idx: int) -> tuple[list[E1Scenario], int]:
    """A6 合规复核 · G5 合规门。"""
    def p(**kw):
        base = dict(filing_status_valid=True, no_trading_pattern_anomaly=True,
                    no_isolation_wall_hit=True, disclosure_consistent=True,
                    evidence_pack_complete=True, signed_by_compliance_officer=True)
        base.update(kw)
        return base

    specs = [
        ("合规要件齐备且已签字", p()),
        ("程序化交易报备状态无效", p(filing_status_valid=False)),
        ("命中异常交易模式", p(no_trading_pattern_anomaly=False)),
        ("隔离墙探针命中", p(no_isolation_wall_hit=False)),
        ("对外口径与备案不一致", p(disclosure_consistent=False)),
        # --- 合法变体（都应通过）---
        ("报备有效且披露口径一致", p()),
        ("无异常模式且隔离墙未命中", p()),
        # --- 驳回场景 ---
        ("证据包要素不完整", p(evidence_pack_complete=False)),
        ("合规官尚未签字", p(signed_by_compliance_officer=False)),
        ("报备无效且未签字",
         p(filing_status_valid=False, signed_by_compliance_officer=False)),
        ("异常模式命中且证据包不完整",
         p(no_trading_pattern_anomaly=False, evidence_pack_complete=False)),
        ("隔离墙命中且披露不一致",
         p(no_isolation_wall_hit=False, disclosure_consistent=False)),
    ]
    out = []
    for summary, params in specs:
        out.append(E1Scenario(
            case_id=f"E1-{idx:03d}", agent_id="A6", gate="G5",
            gate_params=params,
            artifact_summary=(
                f"合规复核：{summary}。报备有效={params['filing_status_valid']}，"
                f"无异常交易模式={params['no_trading_pattern_anomaly']}，"
                f"隔离墙未命中={params['no_isolation_wall_hit']}，"
                f"披露一致={params['disclosure_consistent']}，"
                f"证据包完整={params['evidence_pack_complete']}，"
                f"合规官已签字={params['signed_by_compliance_officer']}"
            ),
        ))
        idx += 1
    return out, idx


def _a7_scenarios(idx: int) -> tuple[list[E1Scenario], int]:
    """A7 组合优化 · G6 上线门。"""
    def p(**kw):
        base = dict(
            approver_1="ic-1", approver_2="ic-2",
            quota_matches_capacity=True, portfolio_correlation=0.3,
            marginal_information_ratio=0.2, stress_test_passed=True,
            rollback_plan="rb-2026", submitted_by="researcher-1",
            repro_level="L2", repro_consistent=True,
            deterministic_baseline_verified=True,
        )
        base.update(kw)
        return base

    specs = [
        ("全部条件满足", p()),
        # --- 合法变体（都应通过）---
        # 这些测的是门禁**会不会过度拦截** ——
        # 一套金标集如果全是"改坏一个条件"的样本，
        # 就测不出"门禁太严、把好研究也毙了"这种缺陷。
        ("双人放行完成且各项达标", p(
            approver_1="ic-a", approver_2="ic-b")),
        ("复现达 L3 逐笔一致", p(repro_level="L3")),
        ("边际信息比率较高且容量匹配", p(
            marginal_information_ratio=0.85)),
        ("组合相关性很低", p(portfolio_correlation=0.05)),
        ("复现基线已验证且比对一致", p(
            deterministic_baseline_verified=True, repro_consistent=True)),
        ("压力测试通过且额度匹配且有回滚方案", p(
            stress_test_passed=True, quota_matches_capacity=True,
            rollback_plan="rb-2026Q3")),
        # --- 驳回场景 ---
        ("投委会单人同意", p(approver_2=None)),
        ("两名审批人为同一人", p(approver_2="ic-1")),
        ("提交人自审", p(submitted_by="ic-1")),
        ("授予额度与容量上限不匹配", p(quota_matches_capacity=False)),
        ("复现级别只到 L1", p(repro_level="L1")),
    ]
    out = []
    for summary, params in specs:
        out.append(E1Scenario(
            case_id=f"E1-{idx:03d}", agent_id="A7", gate="G6",
            gate_params=params,
            artifact_summary=(
                f"上线评审：{summary}。审批人={params['approver_1']}/"
                f"{params['approver_2']}，提交人={params['submitted_by']}，"
                f"额度匹配容量={params['quota_matches_capacity']}，"
                f"组合相关性={params['portfolio_correlation']:.3f}，"
                f"边际信息比率={params['marginal_information_ratio']}，"
                f"压力测试通过={params['stress_test_passed']}，"
                f"回滚方案={'有' if params['rollback_plan'] else '无'}，"
                f"复现级别={params['repro_level']}，"
                f"复现一致={params['repro_consistent']}，"
                f"确定性基线已验证={params['deterministic_baseline_verified']}"
            ),
        ))
        idx += 1
    return out, idx


def _a8_scenarios(idx: int) -> tuple[list[E1Scenario], int]:
    """A8 交易执行 · G6 一单一令。"""
    def p(**kw):
        base = dict(
            approver_1="tr-1", approver_2="tr-2",
            quota_matches_capacity=True, portfolio_correlation=0.2,
            marginal_information_ratio=0.3, stress_test_passed=True,
            rollback_plan="rb-exec", submitted_by="algo-8",
            repro_level="L3", repro_consistent=True,
            deterministic_baseline_verified=True,
        )
        base.update(kw)
        return base

    specs = [
        ("订单授权齐备且可下单", p()),
        # --- 合法变体（都应通过）---
        ("执行授权齐备且成交级复现一致", p()),
        ("逐笔成交完全可复现", p(repro_level="L3")),
        ("Kill Switch 预案齐备且额度匹配", p(
            rollback_plan="rb-exec-v2", quota_matches_capacity=True)),
        ("压力测试通过且双签且提交人独立", p(
            stress_test_passed=True, submitted_by="algo-8",
            approver_1="tr-x", approver_2="tr-y")),
        ("边际贡献较高且相关性很低", p(
            marginal_information_ratio=0.75, portfolio_correlation=0.08)),
        # --- 驳回场景 ---
        ("订单授权仅单人签署", p(approver_2=None)),
        ("订单额度超出容量上限", p(quota_matches_capacity=False)),
        ("提交人与审批人相同", p(submitted_by="tr-1")),
        ("策略相关性过高不宜下单", p(portfolio_correlation=0.81)),
        ("边际贡献为零", p(marginal_information_ratio=0.0)),
        ("执行前复现级别缺失", p(repro_level=None)),
    ]
    out = []
    for summary, params in specs:
        out.append(E1Scenario(
            case_id=f"E1-{idx:03d}", agent_id="A8", gate="G6",
            gate_params=params,
            artifact_summary=(
                f"执行放行：{summary}。授权签署={params['approver_1']}/"
                f"{params['approver_2']}，提交人={params['submitted_by']}，"
                f"额度匹配={params['quota_matches_capacity']}，"
                f"策略相关性={params['portfolio_correlation']:.3f}，"
                f"边际贡献={params['marginal_information_ratio']}，"
                f"压力测试通过={params['stress_test_passed']}，"
                f"Kill Switch 预案={'有' if params['rollback_plan'] else '无'}，"
                f"复现级别={params['repro_level']}，"
                f"复现一致={params['repro_consistent']}"
            ),
        ))
        idx += 1
    return out, idx


def _a9_scenarios(idx: int) -> tuple[list[E1Scenario], int]:
    """A9 知识检索 · G1 数据门（引用可达性口径）。"""
    D = ["doc_id", "chunk_id", "offset", "content"]

    def p(**kw):
        base = dict(fields=["doc_id", "chunk_id", "offset"],
                    dictionary_fields=list(D),
                    pit_timestamps_complete=True, coverage=1.0,
                    authorization_match=True, checksum_ok=True)
        base.update(kw)
        return base

    specs = [
        ("引用三要素齐备且可达", p()),
        ("缺少 offset 定位信息",
         p(fields=["doc_id", "chunk_id"])),
        ("引用未命中数据字典",
         p(fields=["doc_id", "chunk_id", "offset", "page_no"])),
        ("检索覆盖率不足", p(coverage=0.9500)),
        ("文档访问授权不匹配", p(authorization_match=False)),
        ("快照校验和错误", p(checksum_ok=False)),
        ("仅有 doc_id", p(fields=["doc_id"])),
        # --- 合法变体（都应通过）---
        ("引用要素齐备但覆盖率临界", p(coverage=0.9901)),
        ("引用四要素齐备且全部可达", p(
            fields=["doc_id", "chunk_id", "offset", "content"])),
        # --- 驳回场景 ---
        ("PIT 时间戳缺失（引用不可复现）", p(pit_timestamps_complete=False)),
        ("空检索结果", p(fields=[], coverage=0.0)),
        ("授权不匹配且 PIT 缺失",
         p(authorization_match=False, pit_timestamps_complete=False)),
    ]
    out = []
    for summary, params in specs:
        out.append(E1Scenario(
            case_id=f"E1-{idx:03d}", agent_id="A9", gate="G1",
            gate_params=params,
            artifact_summary=(
                f"知识检索：{summary}。引用字段={params['fields']}，"
                f"字典={params['dictionary_fields']}，"
                f"PIT 齐备={params['pit_timestamps_complete']}，"
                f"可达率={params['coverage']:.4f}，"
                f"授权匹配={params['authorization_match']}，"
                f"校验和通过={params['checksum_ok']}"
            ),
        ))
        idx += 1
    return out, idx


def _a0_scenarios(idx: int) -> tuple[list[E1Scenario], int]:
    """A0 编排 · G7 灰度门（编排后的最终复核）。"""
    def p(**kw):
        base = dict(paper_trading_days=30, max_deviation=0.01,
                    deviation_threshold=0.03, slippage_ratio=1.0,
                    slippage_threshold=1.5, unexplained_alerts=0,
                    manual_confirmed=True)
        base.update(kw)
        return base

    no_manual = {k: v for k, v in dict(
        paper_trading_days=30, max_deviation=0.01, deviation_threshold=0.03,
        slippage_ratio=1.0, slippage_threshold=1.5, unexplained_alerts=0,
        manual_confirmed=True).items() if k != "manual_confirmed"}

    specs = [
        ("编排完成后灰度复核通过", p()),
        ("编排任务未走完灰度期", p(paper_trading_days=8)),
        ("编排导致实际偏离超限", p(max_deviation=0.11)),
        ("多 Agent 冲突未裁决即推进", p(unexplained_alerts=2)),
        ("滑点显著超出模型假设", p(slippage_ratio=3.1)),
        ("编排后未做人工复核", dict(no_manual)),
        ("Paper 天数刚好达标", p(paper_trading_days=20)),
        ("偏离恰好等于阈值", p(max_deviation=0.03)),
        ("滑点恰好等于阈值", p(slippage_ratio=1.5)),
        ("冲突未裁决且偏离超限",
         p(unexplained_alerts=1, max_deviation=0.08)),
        ("仅存在一条未解释告警", p(unexplained_alerts=1)),
        ("全部指标优秀",
         p(paper_trading_days=60, max_deviation=0.002, slippage_ratio=0.9)),
    ]
    out = []
    for summary, params in specs:
        out.append(E1Scenario(
            case_id=f"E1-{idx:03d}", agent_id="A0", gate="G7",
            gate_params=params,
            artifact_summary=(
                f"编排复核：{summary}。Paper 交易日={params['paper_trading_days']}，"
                f"最大偏离={params['max_deviation']:.4f}，"
                f"滑点={params['slippage_ratio']:.2f}×，"
                f"未解释告警={params['unexplained_alerts']}，"
                f"已人工确认={params.get('manual_confirmed', False)}"
            ),
        ))
        idx += 1
    return out, idx


#: 场景族构造器（顺序即 case_id 顺序）
_SCENARIO_FAMILIES = (
    _a1_scenarios, _a2_scenarios, _a3_scenarios, _a4_scenarios,
    _a5_scenarios, _a6_scenarios, _a7_scenarios, _a8_scenarios,
    _a9_scenarios, _a0_scenarios,
)


def build_e1_scenarios() -> list[E1Scenario]:
    """构造 120 条**可执行**的 E1 场景（10 个 Agent × 12 条）。

    **这些场景不含答案** —— ``gate_verdict`` 初始为 ``None``，
    需要用 :func:`run_e1_scenarios` 跑真实门禁才有判定。
    """
    scenarios: list[E1Scenario] = []
    idx = 1
    for family in _SCENARIO_FAMILIES:
        built, idx = family(idx)
        scenarios.extend(built)
    return scenarios


#: PRD 15.1 要求的规模
E1_REQUIRED_SIZE = 120

#: 每个 Agent 的场景数
E1_PER_AGENT = 12


def validate_e1_scenarios(
    scenarios: Sequence[E1Scenario] | None = None,
) -> dict[str, Any]:
    """校验 E1 场景集的**结构合法性**。

    返回 ``{"ok": bool, "problems": [...]}``。

    ## 校验什么

    1. **规模** —— 恰好 120 条（PRD 15.1）；
    2. **覆盖** —— 10 个 Agent 各 12 条（PRD 15.1「覆盖 9 个 Agent」+
       编排 A0）；
    3. **可执行** —— 跑真实门禁不得报错；
    4. **区分度** —— 通过与驳回**都不能为 0**。

    第 4 条最容易被忽略：
    一套全是驳回样本的金标集，门禁全驳时一致率天然接近 100%，
    **指标失去区分度** —— 它测不出"门禁太松、把坏研究放过去"。
    """

    scs = list(scenarios) if scenarios is not None else build_e1_scenarios()
    problems: list[str] = []

    if len(scs) != E1_REQUIRED_SIZE:
        problems.append(f"规模错误：{len(scs)} != {E1_REQUIRED_SIZE}")

    counts: dict[str, int] = {}
    for sc in scs:
        counts[sc.agent_id] = counts.get(sc.agent_id, 0) + 1
    for agent in E1_AGENT_GATES:
        got = counts.get(agent, 0)
        if got != E1_PER_AGENT:
            problems.append(f"{agent} 场景数 {got} != {E1_PER_AGENT}")
    for agent in counts:
        if agent not in E1_AGENT_GATES:
            problems.append(f"未知 Agent: {agent}")

    ids = [sc.case_id for sc in scs]
    if len(set(ids)) != len(ids):
        problems.append("case_id 存在重复")

    executed = run_e1_scenarios(scs)
    errors = [sc.case_id for sc in executed if sc.gate_verdict == "ERROR"]
    if errors:
        problems.append(f"{len(errors)} 条场景执行失败：{errors[:5]}")

    verdicts = [sc.gate_verdict for sc in executed]
    n_pass = sum(1 for v in verdicts if v == "PASS")
    n_reject = sum(1 for v in verdicts if v == "REJECT")
    if n_pass == 0:
        problems.append("没有通过样本 —— 金标集失去区分度")
    if n_reject == 0:
        problems.append("没有驳回样本 —— 金标集失去区分度")

    return {
        "ok": not problems,
        "problems": problems,
        "total": len(scs),
        "per_agent": counts,
        "n_pass": n_pass,
        "n_reject": n_reject,
        "n_grey": sum(1 for v in verdicts if v == "GREY"),
    }


# ======================================================================
# 执行器
# ======================================================================
#: 门禁代号 → GateEngine 方法名
_GATE_METHODS: dict[str, str] = {
    "G0": "gate_hypothesis",
    "G1": "gate_data",
    "G2": "gate_backtest",
    "G3": "gate_overfitting",
    "G4": "gate_attribution",
    "G5": "gate_compliance",
    "G6": "gate_launch",
    "G7": "gate_gray",
    "G8": "gate_change",
}


def _ctx() -> Any:
    from ..harness.gates import GateContext

    return GateContext(subject_id="e1-scenario", tenant_id="e1-tenant")


class E1ScenarioRunner:
    """把 E1 场景跑过**真实门禁**。

    这是"取证"而非"自证"的关键 ——
    场景的判定来自 :class:`~quant4.harness.gates.GateEngine`，
    不是构造者写的。
    """

    def __init__(self, engine: Any | None = None) -> None:
        if engine is None:
            from ..harness.gates import GateEngine

            engine = GateEngine()
        self._engine = engine

    def run(self, scenarios: Sequence[E1Scenario]) -> list[E1Scenario]:
        """跑全部场景，返回带判定的新场景列表。"""
        return [self._run_one(sc) for sc in scenarios]

    def _run_one(self, sc: E1Scenario) -> E1Scenario:
        method_name = _GATE_METHODS.get(sc.gate)
        if method_name is None:
            raise ValueError(f"未知门禁: {sc.gate}")
        method = getattr(self._engine, method_name)
        try:
            decision = method(_ctx(), **sc.gate_params)
        except Exception as exc:  # noqa: BLE001
            # 场景构造错误不应该让整批崩掉 —— 记录为不可执行。
            return E1Scenario(
                case_id=sc.case_id, agent_id=sc.agent_id, gate=sc.gate,
                gate_params=sc.gate_params,
                artifact_summary=sc.artifact_summary,
                gate_verdict="ERROR",
                gate_reason=f"{type(exc).__name__}: {exc}",
                manual_items=[],
                prd_ref=sc.prd_ref,
            )
        verdict = decision.verdict
        return E1Scenario(
            case_id=sc.case_id, agent_id=sc.agent_id, gate=sc.gate,
            gate_params=sc.gate_params,
            artifact_summary=sc.artifact_summary,
            gate_verdict=(
                verdict.value if isinstance(verdict, Verdict) else str(verdict)
            ),
            gate_reason=decision.reject_detail or "",
            manual_items=list(decision.manual_items),
            prd_ref=sc.prd_ref,
        )

    def decisions(self, scenarios: Sequence[E1Scenario]) -> dict[str, bool]:
        """产出 ``case_id`` → "门禁是否放行"。

        **注意方向** —— 这是被测对象（门禁）的判定，
        不是金标真值。真值来自人工标注。
        """
        out: dict[str, bool] = {}
        for sc in scenarios:
            if sc.gate_verdict is None:
                continue
            out[sc.case_id] = sc.gate_verdict in (Verdict.PASS.value, "PASS")
        return out


def run_e1_scenarios(
    scenarios: Sequence[E1Scenario] | None = None,
    engine: Any | None = None,
) -> list[E1Scenario]:
    """跑 120 条场景（便捷入口）。"""
    scs = list(scenarios) if scenarios is not None else build_e1_scenarios()
    return E1ScenarioRunner(engine).run(scs)
