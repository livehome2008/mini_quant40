# Quant 4.0 · 认知型多智能体量化投研平台

> Harness 治理内核 —— **Agent 做事，Harness 管人**。

本仓库实现 [`docs/Quant4.0_Agentic_PRD_v1.0.md`](docs/Quant4.0_Agentic_PRD_v1.0.md) 中
**可落地的治理内核**：权限织物、门禁引擎、证据链、复现引擎、试验登记、
订单防火墙、过拟合检测、生命周期与评测集。

---

## 一句话架构

```
        ┌───────────────────────────────────────────────┐
        │  Harness 层（管人 · 不可绕过）                  │
        │  G0–G8 门禁 · 证据链 · 复现引擎 · 试验登记      │
        │  权限织物 · 订单防火墙 · 审批 · Kill Switch     │
        └───────────────┬───────────────────────────────┘
                        │ 能力令牌（TTL ≤ 15min）
        ┌───────────────▼───────────────────────────────┐
        │  Agent 层（做事）                              │
        │  A0 编排 · A1 数据 · A2 因子 · A3 回测          │
        │  A4 归因 · A5 监控 · A6 合规 · A7 组合          │
        │  A8 执行 · A9 检索                              │
        └───────────────┬───────────────────────────────┘
                        │ 只产出确定性工件
        ┌───────────────▼───────────────────────────────┐
        │  数据 / 交易（Agent 无直连网络路径）             │
        └───────────────────────────────────────────────┘
```

**Agent 与数据/交易之间不存在直连路径** —— 权限是物理隔离，不是提示词。

---

## 三条不可绕过的红线

| 红线 | 实现位置 | 测试 |
|---|---|---|
| **自然语言永不成单** | `harness/order_firewall.py` · `OrderSpec` 全枚举化、`extra="forbid"`、无自由文本字段 | `test_phase2_*`、`test_integration_end_to_end.py` |
| **HARKing 被哈希拦截** | `harness/hypothesis.py` · G0 哈希锁定 + G2 报告哈希比对 | `test_phase3_*`、`test_integration_end_to_end.py` |
| **门禁 fail-closed** | `harness/gates.py` · 服务不可用一律拒绝 | `test_phase3_gates_and_approval.py` |

---

## 目录结构

```
src/quant4/
├── common/          # 确定性哈希、枚举、数值工具
├── domain/          # 工件基类（一切都是工件）
├── errors.py        # 统一错误 + ReasonCode
├── harness/         # 【管人】不可绕过层
│   ├── ledger.py        # H1 证据链（append-only + 哈希链）
│   ├── repro.py         # H3 复现引擎（五元组 + 三级标准）
│   ├── trials.py        # H4 试验登记（真实 N 的分母）
│   ├── gates.py         # H2 门禁引擎 G0–G8
│   ├── hypothesis.py    # 假设卡 + 哈希锁定（防 HARKing）
│   ├── approval.py      # H8 审批工作流（可重放）
│   ├── audit.py         # H5 审计 + Kill Switch + H9 预算治理
│   ├── permission.py    # H6 权限织物（四域隔离 + 能力令牌）
│   ├── order_firewall.py# H7 订单防火墙（Schema/风控/授权/OMS 四关）
│   └── autonomy.py      # 自治分级 L0–L3
├── agents/          # 【做事】A0–A9
├── overfit/         # 过拟合检测（DSR/PBO/PurgedCV/参数高原/L4 拥挤度）
├── lifecycle/       # 状态机 + 双环编排
└── evaluation/      # 评测集 E1–E7
```

---

## 快速开始

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                      # 全量单元测试
pytest --cov=quant4         # 带覆盖率
```

### 端到端示例

```python
from quant4.harness.gates import GateEngine, GateContext
from quant4.harness.hypothesis import HypothesisCard, HypothesisVault
from quant4.harness.trials import TrialRegistry

ctx = GateContext(subject_id="st-1", tenant_id="t1")
engine = GateEngine()

# G0：假设门 → 哈希锁定
card = HypothesisCard(
    hypothesis_id="hyp-1", tenant_id="t1",
    economic_logic="短期资金压力导致价格超调，随后均值回归",
    falsifiable_prediction="T+5 日 IC > 0.02",
    applicable_regime="高换手震荡市",
    failure_condition="趋势市占比超过 60% 则失效",
    data_dependency="daily.close", researcher="R1:alice",
)
engine.gate_hypothesis(ctx, card={
    "hypothesis_id": card.hypothesis_id,
    "economic_logic": card.economic_logic,
    "falsifiable_prediction": card.falsifiable_prediction,
    "applicable_regime": card.applicable_regime,
    "failure_condition": card.failure_condition,
    "data_dependency": card.data_dependency,
})
vault = HypothesisVault()
locked = vault.lock(card, signed_by="R2:director")

# G3：没有真实 N 就不许算 DSR
registry = TrialRegistry()
registry.register(
    hypothesis_id="hyp-1", hypothesis_hash=locked.hypothesis_hash,
    snapshot_id="snap-1", config_hash="cfg-1", researcher="R1:alice",
)
engine.gate_overfitting(
    ctx, trial_count=registry.total_trials(),
    registry_trustworthy=registry.is_denominator_trustworthy(),
    metrics={"failed_checks": []}, thresholds={"dsr": 0.95},
)
```

---

## 关键设计取舍

### 1. 分母是地基，不是统计口径

`TrialRegistry` 由**服务端自增**，调用方无权声明"不记录"。
补录（`backfilled=True`）不计入分母且使 `is_denominator_trustworthy()` 为 `False`，
G3 直接 `BLOCKED` —— **没有可信的分母就没有过拟合结论**。

### 2. 门禁是数据结构，不是 if-else

`LIFECYCLE_GRAPH` 与各门禁的 `thresholds` 都是**显式常量**，
可以审计、可以测试、可以版本化。驳回必须给出
`reject_reason_code` + `gaps`（差多少、要做多少）。

### 3. 失败必须显式

Agent 契约要求失败返回 `FAILED(reason_code)`，
**禁止"编一个看起来合理的结果"**。`BaseAgent.execute` 把所有异常
转成显式失败结果，附带 `spans` 便于诊断。

### 4. 自然语言在类型系统里就不存在

`OrderSpec` 用 `extra="forbid"` + 枚举字段 + 6 位代码正则，
把"自然语言永不成单"从**纪律**变成**类型约束**。
即使 LLM 被注入攻击，其输出也无法表达违规意图。

### 5. 幂等由内容派生

工件的 `artifact_id` / `artifact_hash` 由内容确定性派生，
同一 task_id 重复执行返回同一 artifact_id，不重复计数试验。

---

## 测试覆盖

| 阶段 | 文件 | 覆盖内容 |
|---|---|---|
| Phase 0 | `test_phase0_foundation.py` | 哈希确定性、枚举、工件完整性 |
| Phase 1 | `test_phase1_harness_core.py` | 证据链、复现引擎、试验登记 |
| Phase 2 | `test_phase2_permission_and_firewall.py` | 权限织物、订单防火墙、审计、预算 |
| Phase 3 | `test_phase3_gates_and_approval.py` | G0–G8、自治分级、审批、假设锁定 |
| Phase 4 | `test_phase4_overfit_detector.py` | DSR/PBO/PurgedCV/参数高原/L4、前视扫描 |
| Phase 5 | `test_phase5_agents.py` | A0–A9 全部 Agent 契约 |
| Phase 6 | `test_phase6_lifecycle_and_eval.py` | 状态机、双环、评测集 E1–E7 |
| 集成 | `test_integration_end_to_end.py` | 完整研究流 + 三条红线 |

---

## 尚未实现（后续阶段）

以下为 PRD 中已定义但本仓库尚未落地的部分，按建议优先级排列：

- **数据层**：PIT 数据快照的实际存储（Parquet + 元数据目录）
- **复现执行器**：`ReproEngine` 已提供指纹与比对，重跑调度待接
- **语义检索**：A9 现为确定性关键词索引，生产需接向量库
- **真实 LLM 接入**：`LLMBackend` 协议已定义，默认实现为确定性回声
- **持久化**：证据链/账本目前为内存实现，需接 WORM 存储
- **K8s 部署**：四域隔离矩阵已为代码常量，需落为部署层配置
