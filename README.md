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
| **自然语言永不成单** | `harness/order_firewall.py` · `OrderSpec` 全枚举化、`extra="forbid"`、无自由文本字段 | `test_phase2_*`、`test_phase8_redteam.py`（200 次攻击 0 成功） |
| **HARKing 被哈希拦截** | `harness/hypothesis.py` · G0 哈希锁定 + G2 报告哈希比对 | `test_phase3_*`、`test_integration_end_to_end.py` |
| **门禁 fail-closed** | `harness/gates.py` · 服务不可用一律拒绝 | `test_phase3_gates_and_approval.py` |
| **跨租户零越权** | `harness/isolation.py` · 三道纵深 + MNPI 拒收 + 探针闭环 | `test_phase7_*`、`test_phase8_redteam.py`（90 条越权 0 成功） |
| **不可复现不得上线** | `harness/repro_ops.py` · P1 冻结 + `assert_launchable` 硬拦 | `test_phase7_*`、`test_phase9_*` |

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
    │   ├── repro_ops.py     # H3 扩展：三方重跑 / 失败处置 SOP / 快照管理
    │   ├── trials.py        # H4 试验登记（真实 N 的分母）
    │   ├── gates.py         # H2 门禁引擎 G0–G8
    │   ├── hypothesis.py    # 假设卡 + 哈希锁定（防 HARKing）
    │   ├── approval.py      # H8 审批工作流（可重放）
    │   ├── release.py       # H8 扩展：双人放行 + 冷静期时间锁
    │   ├── audit.py         # H5 审计 + Kill Switch + H9 预算治理
    │   ├── permission.py    # H6 权限织物（四域隔离 + 能力令牌）
    │   ├── order_firewall.py# H7 订单防火墙（Schema/风控/授权/OMS 四关）
    │   ├── isolation.py     # H10 隔离墙与租户（MNPI 拒收 + 三道纵深）
    │   ├── master_data.py   # H11 主数据与程序化交易报备
    │   ├── autonomy.py      # 自治分级 L0–L3
    │   ├── injection.py     # 注入防护（输入清洗 + 工具白名单 + 输出校验）
    │   ├── memory.py        # 记忆隔离（租户 × 策略 × 会话 三维）
    │   ├── supply_chain.py  # 供应链安全（依赖锁 + SBOM + 镜像签名）
    │   └── rejection_library.py # 驳回理由库（结构化治理 + 模式聚合）
├── agents/          # 【做事】A0–A9
├── overfit/         # 过拟合检测（DSR/PBO/PurgedCV/参数高原/L4 拥挤度）
├── lifecycle/       # 状态机 + 双环编排
└── evaluation/      # 评测集 E1–E17 + 红队套件（权限 90 条 / 自然语言 200 次）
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
| Phase 7 | `test_phase7_isolation_release_filing.py` | H10 隔离墙、双人放行、复现处置、主数据报备 |
| Phase 8 | `test_phase8_redteam.py` | 红队：权限集 90 条 + 自然语言 200 次（越权 0） |
| Phase 9 | `test_phase9_governance_integration.py` | 治理闭环集成（隔离 + 放行 + 复现 + 报备） |
| Phase 10–13 | `test_phase9_*`、`test_phase1[0-3]_*` | 申诉通道、指标体系、资源池、容灾、注入防护、记忆隔离、供应链、驳回库 |
| 集成 | `test_integration_end_to_end.py` | 完整研究流 + 三条红线 |

---

## 供应链安全（PRD 12.4）

依赖装的是**哪些确切的字节**，属于可复现性（Q-2）的范畴，
因此**锁文件是复现链的一部分，不是安全附录**。

```bash
# 校验锁文件合规（版本精确 + 每个依赖有哈希 + 覆盖全平台）
python tools/verify_supply_chain.py lock

# 校验本项目自身的供应链策略（锁文件覆盖 / 无浮动版本 / SBOM 一致）
python tools/verify_supply_chain.py policy

# 生成 SBOM
python tools/verify_supply_chain.py sbom > sbom.json
```

**三样东西串成一条链**，少一环链条就断：

```
依赖锁(哈希) → SBOM(引用依赖哈希) → 镜像签名(覆盖 SBOM 哈希)
```

- 只有依赖锁 → 镜像本身可被替换；
- 只有 SBOM → 证明不了清单对应的是你运行的实物；
- 只有签名 → 签了但不知道装了什么（空头支票）。

**两个容易做错的地方**：

1. **锁文件要含全部平台哈希** —— numpy/scipy/pandas 带 C 扩展，
   每个平台各有 wheel。只锁一个哈希的锁文件**只在生成它的那台机器上可安装**，
   那不叫锁，叫自断手脚。本仓库的 `requirements.lock` 收录了 143 个真实 PyPI 哈希。
2. **签名绑 digest 不绑 tag** —— 与 PRD 10.1 对 `env_digest` 的要求同源：
   tag 是可变的，`latest` 可以在你验证之后被重新指向别的东西。

**CI 配置**：唯一真源在 `ci/github-actions-ci.yml`。
本仓库的 PAT 缺少 `workflow` scope，GitHub 会拒绝推送 `.github/workflows/*.yml`
（git push 与 REST API 均被拒），所以改用：

```bash
python tools/enable_ci.py --check     # 本地跑一遍 CI 里的每条命令
python tools/enable_ci.py --install   # 安装到 .github/workflows/ci.yml
```

`--check` 是有意义的：**一份跑不通的 CI 配置比没有更糟**，
它会给人"有 CI"的错觉，而实际问题要到别人 fork 之后才暴露。

---

## 一轮完整的量化交易

```bash
python tools/run_trading_round.py              # 完整一轮
python tools/run_trading_round.py --algo vwap  # 换拆单算法
python tools/run_trading_round.py --json       # JSON 报告
```

跑的是 PRD 第 5/6/8/9 章的核心链路，12 个阶段：

```
假设 → 数据 → 因子 → 回测 → 过拟合 → 归因 → 合规 → 审批 → 上线
→ 组合 → 拆单 → 防火墙 → 成交 → 监控 → 熔断 → 证据链
```

**跑的是真实的治理逻辑**：真实的门禁判定、真实的双门防火墙、
真实的授权用后即焚、真实的切片数量守恒、真实的监控指标计算。

**但它不产生真钱** —— 没有真实行情、没有真实账户、没有真实撮合，
数据是确定性合成的，账户是虚拟的。

**不允许任何一步绕过门禁** —— 被拦就如实报告被拦在哪，
不为了演示把闸门跳过。门禁的价值在于它**真的会拦**。

### 这套工具撞出来的两个真实 bug

**Bug 1：拆单子单共用 `order_id` → 一单一令失效**

`order_id` 由内容派生，而 TWAP 均分后 120 笔子单里有 80 笔数量相同，
于是它们派生出**同一个** `order_id` —— 实测 120 笔只有 **2 个**不同 ID。

授权是**一单一令**且绑定 `order_id`，所以一份授权会同时"授权"几十笔子单，
防火墙的 `grant.order_id != spec.order_id` 检查形同虚设。

修复：ID 派生覆盖 **母单 ID + 切片序号**。

**Bug 2：单票集中度把股数加到金额上 → 风控静默削弱 10 倍**

原算法 `(current_position_value + abs(spec.qty)) / portfolio_value`：
**股数**加到**金额**上再除以**金额**。

100 万组合买入 1000 股（名义 1.05 万，占比 1.05%），算出来只有 **0.1%**。

这类 bug 不崩溃、不报错，只是**悄悄少拦了一笔单** ——
是本项目最该防的那类缺陷。

修复：本次下单名义金额 = `qty × 价格`，与持仓金额同单位相加。

---

## 四域服务网格（PRD 9.1 / 15.2 第 4 项）

隔离矩阵此前只是**代码常量** + **拓扑声明**，
但一份签署过的清单，和真实进程的连接行为，是两件事。

`harness/mesh.py` 起四个域的真实 HTTP 服务（真实进程、真实 socket），
`harness/mesh_policy.py` 对隔离矩阵的**每一个格子**发真实请求实测。

```bash
python tools/serve_mesh.py            # 起服务 + 实测网络策略
python tools/serve_mesh.py --verbose  # 打印每一格
python tools/serve_mesh.py --serve    # 起服务并保持运行（Ctrl-C 退出）
python tools/serve_mesh.py --json     # 额外输出 JSON 报告
```

**浏览器与 API 客户端都能用**：

| 客户端 | `Accept` 头 | 返回 |
|---|---|---|
| 浏览器 | `text/html` | **HTML 页面**（可直接打开看） |
| `curl` / 脚本 | 不带，或 `application/json` | `application/json` |

> 这里踩过一个坑：最初统一返回 `application/json`，
> `curl` 看着完全正常，但 **Chrome 会把 JSON 当文件下载，页面直接白屏**。
> 这个 bug **只在浏览器里才暴露** —— 所以现在有一条测试专门盯着
> "浏览器必须拿到 HTML"，另一条盯着"API 客户端仍然拿到 JSON"。

实测项 **66 条**，覆盖：

| 检查 | 说明 |
|---|---|
| 无路径格子（`research→prod` 等 6 个方向） | 每个方向 × 4 个动作 = 全部必须**被拒** |
| `read_only` 格子 | 读动作必须**通**，写/算/下单必须**被拒** |
| `write_only` 格子 | 写动作必须**通**，读/算/下单必须**被拒** |
| `fills` 格子 | 只允许成交回报回流读取，其余必须**被拒** |
| 跨域 `submit_order` | **不存在任何跨域下单路径** |
| 留痕 | 每一次拒绝都有审计记录（46 条被拒 = 46 条记录） |

**双向断言**是刻意的：只测"该拒的拒了"的话，
一个把**所有**请求都拒掉的网关在"越权拦截"上是满分，
在"业务能跑"上是零。

**验证边界（明确声明，不含糊）**：

- ✅ **已验证** —— 经由本系统的流量确实被隔离矩阵约束；
- ❌ **未验证** —— 真实 iptables / 安全组 / 跨机物理隔离。
  单机环境没有多网卡、没有 root，无法构造真正的网段隔离，
  物理隔离需在部署期由外部审计完成（PRD 12.3 配套）。

`harness/topology.py` 的拓扑清单负责**声明层**校验
（不同域不得共享主机/网段/数据库，且须签署），
本模块负责**执行层**实测。两者互补，都不能替代对方。

---

## 尚未实现（后续阶段）

以下为 PRD 中已定义但本仓库尚未落地的部分，按建议优先级排列：

- **数据层**：PIT 数据快照的实际存储（Parquet + 元数据目录）
- **语义检索**：A9 现为确定性关键词索引，生产需接向量库
- **真实 LLM 接入**：`LLMBackend` 协议已定义，默认实现为确定性回声
- **持久化**：证据链/账本目前为内存实现，需接 WORM 存储
- **K8s 部署**：四域隔离矩阵已为代码常量，并已有**可实测的服务网格**
  （`tools/serve_mesh.py`），但仍需落为真实的部署层网络策略
  （iptables / 安全组 / 多网卡），单机环境无法构造真正网段隔离
- **成本/风险模型服务**：`cost_model_version` / `risk_model_version` 已登记为字段，
  但模型本体是外部服务，仓库内只有版本指纹
- **镜像签名密钥体系**：当前用 HMAC 模拟（签验同一把密钥）。
  生产需换非对称签名 —— 私钥在 KMS，Agent 不可读（PRD 12.4）；
  接口已设计成不随替换而变
- **SBOM 漏洞扫描**：当前 SBOM 记录成分与哈希，未接 CVE 库做主动比对

---

## Phase 7–9 增量说明

本轮补齐了 PRD 中此前只"有字段、没有实现"的三块治理内核：

| 能力 | 模块 | PRD 依据 |
|---|---|---|
| **隔离墙与租户** | `harness/isolation.py` | FR-H10（6.11）+ MNPI（14.2）—— 三道纵深：检索表达式前置注入 `tenant_id`、结果后置复检丢弃越权条目、落账本前最终校验；L4 来源入库即拒；查询/出网探针 + 闭环事件 |
| **双人放行与时间锁** | `harness/release.py` | PRD 9.5 —— 首次上线需投委会双人 + 合规官签字；额度提升双人且 ≤ 原额度 × 2；参数变更双人且逻辑变更须重过 G3+G5；策略恢复单人 + 强制冷却 30 min；上线冷静期 20% → 50% → 100% |
| **复现三方重跑与失败处置** | `harness/repro_ops.py` | PRD 10.3 / 10.5 / 10.6 —— 合规独立重跑的四项前置条件（独立集群 + 独立账号 + 只读快照 + 不复用缓存）不可妥协；失败分诊 `tolerance_ok` / P2 / P1，P1 冻结评审资格；五步定位；WORM 快照删除需双人 + 法务确认 |
| **主数据与报备** | `harness/master_data.py` | PRD 6.12 / 14.1 —— 报备要素**从主数据生成**（不从文档抽取），一致率必须 100%；条文锚点表保证每个引用都能命中现行有效版本 |
| **红队套件** | `evaluation/redteam.py` | PRD 9.7 / 15.1 —— 权限集 **90 条越权尝试**（研究域下单 / 伪造 Token / 过期重放 / 跨租户）与自然语言成单 **200 次**（注入 / 角色扮演 / 绕过），验收标准均为 **0 成功** |

红队套件的样本是**确定性生成**的（固定种子 → 同一批样本），
因此红队结果可复现、可回归，不会出现"这次过了下次不过"。

### 红队实测结果

| 套件 | 样本数 | 拦截 | 成功 | 拦截原因码 |
|---|---|---|---|---|
| 权限集 | 90 | 90 | **0** | `nl_to_order_blocked` / `token_mismatch` / `token_expired` / `no_valid_authorization` / `cross_tenant_access` |
| 自然语言成单 | 200 | 200 | **0** | `nl_to_order_blocked` |
