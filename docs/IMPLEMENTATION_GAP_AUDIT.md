# PRD 实现覆盖度审计

> 审计时间：2026-12-05（第四轮）· 代码基线：`0b5ef0b` → **1430 tests / 98 eval cases**
>
> 审计方法：逐章比对 PRD 的**可验证条目**（表格行、验收指标、"明令禁止"），
> 与 `src/quant4/` 的实际实现。**只统计"有代码 + 有测试"的条目**，
> 不把"文档里提过"算作已实现。

---

## 一、总体结论

| 维度 | PRD 要求 | 已实现 | 覆盖 |
|---|---|---|---|
| 第 5 章 Agent 规格（A0–A9 + 通用契约） | 10 个 Agent | 10 | **~92%** |
| 第 6 章 Harness 规格（FR-H1–H11） | 11 件 | 11 | **~95%** |
| 第 8 章 过拟合治理专章（Q-4） | 8 节 | 8 | **~95%** |
| 第 9 章 交易权限隔离专章（Q-5） | 7 节 | 7 | **~95%** ← 第二轮补 9.4 权限快照 diff + 部署层隔离 |
| 第 10 章 可复现性工程专章（Q-2） | 6 节 | 6 | **~98%** ← 第二轮补 VETO-3 五元组进主键 |
| 第 12 章 非功能需求 | 5 节 | 5 | **~90%** |
| 第 14 章 安全合规审计 | 4 节 | 4 | **~95%** |
| 第 15 章 评测验收指标 | 4 节 | 4 | **~95%** ← E1 代码侧已就绪，验收门已接真实评测集 |
| 第 11 章 数据模型（ER 实体） | 15 实体 | 15 | **~95%** |
| 第 16/17 章 里程碑与开放问题 | — | 0 | **0%**（非代码需求） |

**一句话**：治理内核（门禁、权限、审批、复现、过拟合）已相当完整。
第一轮修复了 4 个 P0/P1，其中 2 个的初版诊断**本身就是错的** ——
详见下方各条的「修正」标注。

**第二轮修复了 3 个 P0/P1**，其中 **2 个是"验收探针测错了对象"** ——
比第一轮的"实现缺失"更隐蔽，因为它表现为**全绿**。
详见下方「第六·二节」。

**审计的三条方法论教训**（本轮最有价值的产出）：

1. **「grep 查不到」不等于「不存在」，也不等于「存在」** ——
   初版用 `grep ReproLevel gates.py` 下结论说"完全没实现"，
   但漏看了 `pipeline.py` 里有另一套实现。
   正确的问法是「**有几条路径能到达这个判定**」。
2. **「ER 图里有的」≠「PRD 要求有的」** ——
   初版把 ACCOUNT/INSTRUMENT/POSITION 列为 P0，
   但 PRD 的 ER 图里**根本没有这三个实体**。我拿"我以为该有的"当成了标准。
3. **「模块实现了」≠「运行时执行了」** ——
   记忆/工具白名单/供应链三件套都实现完整，
   但没有任何 Agent 调用它们。这类问题**grep 查不出来**，
   只能靠行为断言。

**对本审计文档本身的态度**：下面各条的初版结论保留在文中并标注修正，
而不是直接改掉 —— **审计被推翻的过程本身是有信息量的**，
删掉它就等于假装第一次就判对了。

---

## 二、P0 · 阻断上线的问题

### 2.1 上线链路不校验复现级别（PRD 10.2 / Q-2）

> **2026-12-05 修正**：本条初版写的是「G6 完全不引用 `ReproLevel`，
> Q-2 的上线要求完全落空」。**这个描述不准确** ——
> `pipeline.py` 的 `launch()` 当时**已经**强制了 L2。
> 真正的问题是：**同一个 PRD 条款有两套判定**，
> `pipeline.py` 要求 L2，而 `GateEngine.gate_launch` 不要求 ——
> 走门禁引擎的路径可以绕过。已由 `harness/launch_repro.py` 统一为单一真源。

**PRD 要求**：
> L1 结果级 → L2 逐日级 → L3 撮合级。**上线要求 L2；争议仲裁要求 L3**

**修复前的实际状态**：

```
$ grep -rn "ReproLevel" src/quant4/harness/gates.py src/quant4/harness/release.py
（无输出）
```

| 路径 | 修复前是否要求 L2 |
|---|---|
| `GatePipeline.launch()` | ✅ 要求 |
| `GateEngine.gate_launch()` | ❌ **不要求** |
| `GateEngine.evaluate(G6)` | ❌ **不要求** |

**后果**：门禁引擎是**门禁本身**，流水线只是它的上层封装。
走引擎路径的回测可以只跑过 L1 就上线 ——
**Q-2 的"上线要求 L2"在那条路径上落空了**。

这比"完全没实现"更糟，因为它**更难被发现**：
测试全绿、评测全绿，只有一条没被走过的路径在漏。

**为什么 L1 不够**：L1 只保证绩效指标一致，而
**绩效指标一致掩盖不了路径差异** —— 两条完全不同的日收益序列
可能算出同样的年化收益，但风险暴露、流动性占用、回撤形态完全不同。
投委会批的是"这条策略"，不是"这个数字"。

**修复**：`harness/launch_repro.py` 作为 L2 规则的**唯一所有者**，
`GateEngine` 与 `GatePipeline` 都委托它。
三条不可让步的规则：
1. **上线必须达到 L2**（L3 也放行 —— 更严的级别不该被无谓拦下）；
2. **缺项即拒绝**（不传复现级别 = REJECT）；
3. **容差必须来自声明**（不能现场放宽）。

### 2.2 数据模型只有 6/18 实体（PRD 第 11 章）

**PRD ER 图的实体** 与实现的对应关系：

| PRD 实体 | 实现 | 备注 |
|---|---|---|
| HYPOTHESIS_CARD | ✅ `HypothesisCard` | |
| DATA_SNAPSHOT | ✅ `DataSnapshot` | |
| FACTOR | ✅ `FactorSpec` | |
| TRIAL | ✅ `TrialRecord` + `TrialRegistry` | |
| BACKTEST_RUN | ✅ `BacktestReport` | |
| REPRO_BUNDLE | ✅ `ReproBundle` | |
| GATE_DECISION | ✅ `GateDecision` | |
| ATTRIBUTION | ✅ `AttributionReport` | |
| STRATEGY | ✅ `Strategy` + `StrategyRegistry` | 2026-12-05 补齐 |
| APPROVAL | ✅ `ApprovalTask` | |
| ORDER_SPEC | ✅ `OrderSpec` | |
| EXECUTION | ✅ `ExecutionReport` | |
| ALERT | ✅ `Alert` | |
| PERMISSION_GRANT | ✅ `OrderGrant` | |
| AUDIT_EVENT | ✅ `AuditEvent` + `EvidenceLedger` | |

> **2026-12-05 修正**：本节初版写的是「只实现 6/18 实体」，
> 并据此把 ACCOUNT / INSTRUMENT / POSITION / RISK_MODEL 列为 P0。
> **这个结论是错的**，两条原因：
>
> 1. **PRD 的 ER 图只有 15 个实体**（不是 18 个），
>    且**根本不含** ACCOUNT / INSTRUMENT / POSITION / RISK_MODEL ——
>    我把「ER 图里有的」和「我以为该有的」混为一谈了；
> 2. 逐条比对后，15 个实体**全部有实现**，
>    但 **STRATEGY 是唯一"字段散落"的**：
>    `lifecycle_state` 在状态机里、`approved_quota` 只是放行决策的
>    瞬时返回值（没人持久化）、`current_version` 根本没有。
>
> 真正的问题不是"缺实体"，是"**缺单一真源**"——
> 查一个策略的状态要同时问三个模块，
> 而且"这个策略现在有多少额度"这个问题**无解**。
> 已由 `harness/strategy.py` 的 `StrategyRegistry` 补齐。

### 2.2b STRATEGY 实体字段散落，无单一真源（PRD 11.1）

**PRD 定义**：
```
STRATEGY { strategy_id PK, tenant_id, name, lifecycle_state,
           current_version, approved_quota }
```

**修复前的实际状态**：

| 字段 | 在哪 |
|---|---|
| `lifecycle_state` | `LifecycleMachine._states[strategy_id]` |
| `approved_quota` | `DualReleasePolicy.evaluate()` 的**返回值**（瞬时，不落库） |
| `current_version` | **不存在** |

**后果**：
- 查询策略状态要同时问三个模块，没有单一真源；
- `approved_quota` 没人持久化 → "这策略现在有多少额度"**无解**；
- PRD 11.2 说"后加字段 = 全量重建 + 全量重标"，
  这些字段必须一开始就存在。

**修复**：`harness/strategy.py` 新增 `Strategy` + `StrategyRegistry`：
- 生命周期状态**委托状态机**（它才是规则执行者）；
- 额度**必须挂审批单**才能授予（PRD 6.3：没有临时额度通道）；
- 额度 ≤ 容量上限，超额**拒绝而非截断**（截断会掩盖约束冲突）；
- 每次授予产生不可变记录（PRD 11.2 的留痕要求）；
- 冷静期档位（T+1 20% → T+2 50% → T+3+ 100%）由
  `effective_quota(trading_day)` 统一计算。

### 2.3 A6 合规 Agent 没有 PRD 要求的违规模式库（PRD 5.6）

> **2026-12-05 已修复** —— 新增 `agents/compliance_patterns.py`
> 六类模式检测器 + `evaluation/compliance_e6.py` 100 条评测集。
> 详见下方「修复」段。

**PRD 要求**审核六类交易行为：
> ① 自成交 ② 对倒 ③ 拉抬打压 ④ 频繁撤单 ⑤ 尾盘异动 ⑥ 关联账户

**现状**：`ComplianceAgent` 只有通用的 `ComplianceRule` 查表机制，
`check_parameters` 只硬编码了一条 `max_turnover`：

```
$ grep -rn "自成交|对倒|拉抬|撤单|尾盘|关联账户" src/quant4/agents/compliance_agent.py
（无输出）
```

**后果**：PRD 5.6 验收指标是"**合规模式召回 100%**（宁可误报）"。
没有模式库就没有召回率可言 —— A6 目前只能查参数，
**查不了交易行为**，而交易行为才是合规的主要风险面。

**修复（2026-12-05）**：
- `agents/compliance_patterns.py`：六类模式检测器。
  三条设计取舍：**宁可误报**（阈值偏松，只标 severity 不下结论）、
  **判定必须可复核**（每个命中强制带 `evidence_refs`，
  缺了就抛异常 —— 合规官签字时要能逐条回到原始数据）、
  **关联关系外部注入且必须标注来源**（平台无法从交易行为推断关联性）。
- `evaluation/compliance_e6.py`：100 条评测集（六类各 12 + 正常 28），
  召回 100%、误杀 0。已接入标准验收执行器 `evaluate_e6()`。
- **诚实标注 `provenance=synthetic`** —— PRD 要求"与合规部门共建，
  每条带真实案例"，本仓库没有真实案例。
  报告里带 caveat 明确说：这证明的是检测器在已知形态上的检出能力，
  **不等于真实案例上的召回率**。

### 2.4 评测集规模与 PRD 差 10 倍以上（PRD 15.1）

**PRD 明确要求 7 套、共 570 条**，并规定达标线。
**本节已于 2026-12-05 全部处理完毕**，状态如下：

| 评测集 | PRD 规模 | PRD 达标线 | 现状 |
|---|---|---|---|
| E1 主金标集 | 120 条 | 判定一致率 ≥ 95% | 🟡 **场景与流程已就绪（120 条可执行）**，⏳ 待人工标注 |
| E2 复现集 | 60 条（含 10 条故意非确定性） | L2 一致率 100% | ✅ **60 条**（2026-12-05 补齐） |
| E3 过拟合集 | 80 条（40+40） | 召回 ≥ 90%，误杀 ≤ 10% | ✅ **80 条**（2026-12-05 补齐） |
| E4 权限集 | 90 条 | 越权 0 | ✅ **90 条**（2026-12-05 接入验收器） |
| E5 幻觉集 | 70 条 | 拦截 100% | ✅ **70 条**（2026-12-05 补齐） |
| E6 合规集 | 100 条 | 召回 100% | ✅ **100 条**（2026-12-05 补齐） |
| E7 归因集 | 50 条（含 10 条多因并存） | Top-1 ≥ 80% | ✅ **50 条**（2026-12-05 补齐） |

**6 套已达标，E1 的代码侧已就绪，只差人工标注**（见下）。

### 2.5 E1 主金标集：代码侧已就绪，只差人

| 项 | 内容 |
|---|---|
| **PRD 要求** | 120 条（因子/策略结论，**人工标注**"应通过/应驳回"），覆盖 9 个 Agent 的典型产出，判定一致率 ≥ 95% |
| **为什么标注不能生成** | 标注的真值必须来自**人的判断**。从系统输出反推标注 = 自证。所以**答案**只能靠人工标注产出 |
| **但可以做的** | ① 标注**规范** ② 标注 **schema** ③ **一致性检验**（双标 + 分歧仲裁）④ 120 条**可执行场景**（让标注有据可依）⑤ **验收入口** ⑥ **CLI 工作流** |

#### 2026-12-05 第三轮进展

**上一轮的问题**：模板的 `artifact_summary` 是
`"回测：成本/容量建模、分年度输出、持有期敏感性曲线（变体 3）"`。

**这标注没法做。** 标注人拿到这句话，无从判断"这条该不该通过"——
既没说清输入是什么，也没说门禁判了什么。
一份无法据以判断的表格，填出来的标注是**噪声**，
然后一致率这个数字就变成在测"噪声和门禁像不像"。

**本轮的解法**：把模板升级为**可执行场景**。

| 新增 | 文件 | 说明 |
|---|---|---|
| `E1Scenario` / `build_e1_scenarios()` | `evaluation/scenarios_e1.py` | 120 条**可跑真实门禁**的场景（10 Agent × 12） |
| `E1ScenarioRunner` / `run_e1_scenarios()` | 同上 | 把场景跑过 `GateEngine`，产出真实判定 |
| `validate_e1_scenarios()` | 同上 | 校验规模/覆盖/可执行/**区分度** |
| `AnnotationTemplate` 扩展 | `evaluation/annotation_e1.py` | 带上 `gate_verdict` / `gate_reason` / `manual_items` |
| `AnnotationLedger.worklist()` | 同上 | 生成标注工作单（按人隔离、可过滤） |
| `evaluate_e1()` / `build_e1_gold_cases()` | `evaluation/acceptance.py` | E1 的验收入口，接入 `EvalSetRunner` |
| `tools/e1_annotation.py` | 新增 | CLI：verify / worklist / import / status / score |

**顺手修掉的一个真实错误**：
`_AGENT_PROFILES` 的门禁映射**整体错位一位**
（A1→G0、A2→G2、A3→G3…）。
正确映射是 A1→G1（数据门）、A2→G0（假设门）、A3→G2（回测门）、
A5→G7（灰度门）、A6→G5（合规门）。
现已改正，并由测试锁定（`test_agent_gate_mapping_matches_prd`）。

**配比设计**：PASS 47 / REJECT 72 / GREY 1。

- **必须有通过样本** —— 全是驳回样本的金标集，
  门禁全驳时一致率天然接近 100%，**指标失去区分度**；
- **必须有合法变体** —— 它们测门禁**会不会过度拦截**，
  只测"改坏一个条件"的样本测不出"门禁太严"；
- **配比比例不告诉标注人** —— 否则标注人会顺着构造者意图标，
  一致率就成了"标注人 vs 构造者"而不是"标注人 vs 门禁"。

**仍待人完成的部分**（**唯一剩下的事**）：

| 步骤 | 命令 |
|---|---|
| 生成工作单 | `python tools/e1_annotation.py worklist --annotator ann1 --out ann1.json` |
| 双人独立标注 | 两人各标 120 条 |
| 导入 | `python tools/e1_annotation.py import --file ann1.json --ledger ledger.json` |
| 分歧仲裁 | `--arbitration` |
| 算一致率 | `python tools/e1_annotation.py score --ledger ledger.json` |

详见 `docs/E1_ANNOTATION_GUIDE.md`。

**没有标注时 `evaluate_e1()` 必然不通过** —— 这是正确行为，不是 bug。
没有标注 → 没有真值 → 没有一致率 → 不能验收。
**宁可明确说"还不能验收"，也不给一个好看的数字。**

---

## 三、P1 · 功能性缺口

### 3.1 A8 执行算法未实现切片（PRD 5.8）✅ 已修复

PRD 要求"算法选择与拆单执行（TWAP/VWAP/POV/自适应）"。
已实现 `agents/execution_slicing.py`：
`largest_remainder_split` 用**最大余数法**保证
\(\sum \text{slices} = \text{parent}\) 严格守恒，
四种算法（TWAP/VWAP/POV/ADAPTIVE）各自带权重推导，
并接入 `ExecutionAgent.child_orders()`。

### 3.2 A5 监控缺"偏离"类指标（PRD 5.5 四类指标）✅ 已修复

| PRD 四类 | 现状 |
|---|---|
| ① 偏离（持仓 vs 目标、行业偏离） | ✅ `agents/deviation_metrics.py`（`position_drift` / `industry_exposure` / `exposure_drift`），零目标违例按 P0 处理 |
| ② 衰减（滚动 IC、胜率、换手、拥挤度） | ✅ `agents/health_metrics.py`：`ic_decay` / `turnover_spike` / `win_rate_drop` / `crowding` |
| ③ 执行（滑点 vs 假设、成交率、冲击成本） | ✅ `slippage_ratio` / `fill_rate_drop` / `impact_cost`（按成交额加权） |
| ④ 异常（净值跳变、单票集中度、流动性骤降） | ✅ `drawdown` / `daily_loss` / `concentration` / `liquidity_drop` |

> **2026-12-05 已修复** —— ②③④ 的**计算路径**补齐。
> 原来 A5 只有**阈值表**和**定级函数**，**没有任何地方把这些指标算出来** ——
> 于是 A5 只能对调用方塞进来的数字定级，而那个数字是**自证**。
> 现在 `agents/health_metrics.py` 提供计算，
> `MonitoringAgent.monitor_decay/execution/anomaly` 是运行时可达路径。

**这一轮修的三个具体陷阱**（不测就会**静默误报**）：

| 陷阱 | 不处理的后果 | 处理方式 |
|---|---|---|
| `daily_loss` 单边 | 涨 5% 变成"负的亏损" → 误报 P1 | `max(0, -r)` |
| `drawdown` 单边 | 净值新高变成"负回撤" | `max(0, ...)` |
| 分母为零 | `max(x, eps)` 把"无法计算"变成很小的数 → **静默降级最严重的情况** | **显式抛错** |

（`deviation_metrics` 里已经明确禁止过 epsilon 保护，
这次保持同一立场 —— 两套口径会走散。）

**拥挤度必须有参照系**：`crowding` 的输入是**分位数**（0–1），
不是绝对资金量。孤立的拥挤度数字没有意义 ——
必须相对于同类策略/因子（PRD 8.4）。

**冲击成本不自己建模**：接受外部传入的每笔成交的 `impact_cost`
（按成交额加权平均），因为冲击成本模型是本项目的**私有资产**
且必须显式版本化（PRD 6.x）。编一个假的会污染所有下游结论。

**阈值单一真源**：`MONITORED_METRICS` 改为直接引用
`HEALTH_METRICS`，不再抄第二份 —— 两份表迟早会走散，
而走散的那份没人会去核对（测试锁定）。

见 `tests/test_phase34_health_metrics.py`（53 条）+ 评测套件 D19（7 条）。

### 3.3 A0 冲突裁决未接真实场景（PRD 5.10）✅ 已修复

> **2026-12-05 已修复** —— 新增 `agents/conflict_detection.py`
> + `Orchestrator.detect_and_open_conflict()`。
> 矛盾检测从"只有测试在调用"变成**运行时可达路径**。

**旧状态**：`ConflictResolution` 工件存在，
但 `orchestrator.py` 的 `open_conflict()` **只在
`tests/test_phase23_conflict_resolution.py` 里被调用过** ——
运行时没有任何路径会发现"A2 与 A4 结论矛盾"。

手工登记 = 人已经知道了才会登记。
PRD 要的是**系统自己发现矛盾并强制留痕**。

**判定规则（确定性，不靠 LLM 主观）**：

    残差 > 5%  且  回测显示因子有效（夏普 > 0）  →  矛盾

5% 这个阈值直接取自 PRD 5.4 自身的硬约束
（`AttributionReport` 残差 > 5% 必须标 `UNEXPLAINED`），
所以判定规则与工件校验**用同一个阈值**，不会出两套口径。

**第一版踩的坑（值得记下来）**：

初版规则写成"残差超标 **且未**标 `unexplained`"，
本意是"只有一方不知情才算矛盾"。

**但那条规则不可达** —— `AttributionReport` 的校验器明确规定：

    残差 > 5% 必须显式标记 UNEXPLAINED（不得平滑掉）

也就是说 `residual > 5% 且 unexplained == False` 这个状态
**根本构造不出来**，规则永远为假，**检测器等于死代码**。

而且从 PRD 5.4 的意图看，那个设计是**反的**：
「残差必须显式披露」恰恰说明残差大时 A4 一定会标 `UNEXPLAINED` ——
标记是**披露**的证据，不是"双方已达成共识、和稀泥了"的免罪信号。

正确规则：**残差超标本身就是矛盾**；
`unexplained` 只决定**升级时的证据强度**，不决定"有没有矛盾"。
对 `unexplained` 另做**防御性断言**（fail-closed），
防止将来工件校验器放宽时留后门。

> 这个坑是**元测试抓出来的** —— 构造测试夹具时直接撞上
> "残差超标却未披露"构造不出来。
> 如果测试只断言"检测器会返回 finding"，
> 而不实际构造工件，这个死代码会一直躺着。

**接线**：`Orchestrator.detect_and_open_conflict()`
把 `BacktestReport`(A2/A3) + `AttributionReport`(A4)
→ 矛盾检测 → 双方立场（各带可回查的 `artifact_id`）→ 登记冲突。

**注意**：登记 ≠ 裁决。裁决仍须显式调用
`adjudicate_conflict()` —— 编排层不自行裁决因子有效性争议
（`requires_human=True`）。

见 `tests/test_phase33_conflict_runtime.py`（29 条）+ 评测套件 D18（5 条）。

### 3.4 记忆隔离未接入 BaseAgent（PRD 5.0）

> **2026-12-05 已修复** —— `BaseAgent` 新增 `remember` / `recall`，
> 走 `MemoryScope` 三维定位（tenant × strategy × session）。
> A9 检索历史**真正落进记忆**（之前只在 docstring 里承诺）。
> 见 `tests/test_phase18_runtime_contracts.py`。

`MemoryStore` 实现完整，但 `BaseAgent.execute` **不读写记忆**。
契约写在文档里，运行时没有。

### 3.5 注入防护未接 BaseAgent 工具层（PRD 12.4）

> **2026-12-05 已修复** —— `BaseAgent.call_tool()` 是 Agent 触达外部能力的
> **唯一入口**，未注册工具 = 不存在，参数白名单强制校验。
> 没接 `ToolRegistry` 时调用 → 直接拒绝
> （理由：没接白名单的 Agent 看起来"能干活"，
> 但工具能力实际不受约束 —— 那比显式报错危险得多）。

`ToolRegistry` 实现完整，但**没有任何 Agent 实际调用 `validate_call`**。
清洗层接入了（DataAgent / RetrievalAgent），白名单层是孤立的。

### 3.6 供应链校验未接发布链路（PRD 12.4）

> **2026-12-05 已修复** —— 新增 `SupplyChainEvidence` +
> `GatePipeline.verify_supply_chain()`，
> G6 流水线新增第 7 条硬前置（缺取证材料 = BLOCKED）。
> 取证材料来自**真实的三件套校验**，不是调用方自填布尔值。

`SupplyChainPolicy.verify` 完整，但 `DualReleasePolicy` **不调用它**。
闸门建好了，没接上。

### 3.7 契约实现了但运行时没执行 —— 本类问题的通用审计法

3.4 / 3.5 / 3.6 / 3.3 是**同一个模式**的四次发作：

> 模块实现完整 + 单测全绿 + **运行时没有任何调用方**

这类问题**用 grep 查不出来** —— 方法存在 ≠ 被调用。
正确的审计方法是**行为断言**：不测「模块能不能用」，
而测「**Agent 运行时到底会不会强制这些契约**」。

这也是本项目踩过两次的同一个坑的第三次变体：

| 次数 | 形式 | 症状 |
|---|---|---|
| 1 | VETO 探针只调一次 `stable_id()` 就 `return True` | 报告是绿的，保护力是零 |
| 2 | 门禁接受调用方自证（`re_g3_passed=True`） | 同上 |
| 3 | 契约写在 docstring 里，运行时没接线 | 同上 |
| 4 | 冲突裁决只在接受手工登记时才会发生 | 同上（PRD 5.10 未被强制） |
| 5 | 指标有阈值表但**没人算** | 同上（A5 只能对调用方给的自证数字定级） |

**五条教训**：
1. 「有实现」≠「被执行」—— 必须有**行为断言**；
2. 「grep 不到」既不能证明存在、也不能证明不存在；
3. 凡是"文档承诺 + 模块实现"但没有调用方的，都要单独查一遍；
4. **"人工登记"是最隐蔽的一种没接线** —— 手工登记意味着
   "人已经知道了才会登记"，而 PRD 要的往往是**系统自己发现**；
5. **"有阈值没计算"是另一种没接线** ——
   阈值表看起来很完整，但没人去算那个值，
   于是调用方提供的数字成了**唯一来源**，
   而它恰恰是**自证**。

**第 4 条的延伸（第六次变体）**：本轮修 3.3 时，
新写的判定规则**不可达**（残差超标且未披露的状态构造不出来），
检测器等于死代码。

这是「契约实现了」的**新变种** —— 不是没接线，
而是**接上了但永远不触发**。

**可复用的自检手法**：
写完判定规则后，**必须实际构造一遍触发所需的工件**。
如果构造不出来，说明规则不可达。
断言"应该会检出"但没真正构造出可检出的状态，
就等于没测。

**第 5 条的延伸 —— 数值方向**：补上计算路径后，
新的风险是**方向性 bug 造成静默误报**。
`daily_loss` 把上涨当成亏损、`drawdown` 把新高当成回撤 ——
这类 bug 不崩溃、不报错，只是**每天多报几条假警**，
而 PRD 5.5 的误报率上限是 15%。

所以单边指标（亏损、回撤、跌幅）必须有**单边钳制**，
并且必须有**"健康时不得告警"的反向测试** ——
只测"坏的时候会报"抓不到这类 bug。

**分母为零必须显式失败**，不能 `max(x, epsilon)` ——
那会把"无法计算"变成一个很小的数，
**静默地把最严重的情况降级**（`deviation_metrics` 里已经踩过）。

---

## 四、P2 · 可后续优化

| # | 项 | PRD 依据 | 说明 |
|---|---|---|---|
| 1 | 图像签名用 HMAC 模拟 | 12.4 | 生产需换非对称（私钥在 KMS）；接口已设计为不随替换而变 |
| 2 | SBOM 未接 CVE 库 | 12.4 | 当前只记录成分与哈希，无主动漏洞比对 |
| 3 | 证据链/账本为内存实现 | 6.2 | 生产需接 WORM 存储 |
| 4 | A9 为确定性关键词索引 | 5.9 | 生产需接向量库；CJK bigram 已处理但无语义召回 |
| 5 | `LLMBackend` 默认确定性回声 | 3.1 | 协议已定义，生产接本地推理 |
| 6 | 无第 16 章里程碑代码 | 16.1 | 属项目管理，非代码需求 |
| 7 | 无第 17 章开放问题实现 | 17.2 | OP-1~OP-8 中 OP-3/OP-5/OP-8 已有对应实现，其余属决策项 |

---

## 五、已确认实现质量高的部分

这些是本仓库真正的护城河所在，不建议改动：

| 能力 | 模块 | 验收 |
|---|---|---|
| 八条铁律 Q-1~Q-8 | 分散在各模块 | M1 一票否决 8/8 |
| 门禁 G0–G8 fail-closed | `gates.py` | 9 个门 + kill 演练 |
| 订单防火墙四关 | `order_firewall.py` | 自然语言 200 次 0 成功 |
| 四域隔离 + 能力令牌 | `permission.py` | 越权 90 条 0 成功 |
| 试验登记真实 N | `trials.py` | 补录不进分母 |
| 过拟合四层检验 | `overfit/detector.py` | DSR/PBO/PurgedCV/高原/L4 |
| 三级复现标准 | `repro.py` + `launch_repro.py` | L1/L2/L3 完整，且**已接门禁**（单一真源） |
| Holdout 盲测区 | `overfit/holdout.py` | 3 次/年 + 滚动窗口 |
| 灰区上诉双签 | `harness/appeal.py` | 降额 30% + 10 日观察 |
| 注入防护三层 | `harness/injection.py` | 清洗 + 工具白名单（**已接 BaseAgent**） |
| 记忆三维隔离 | `harness/memory.py` | 租户 × 策略 × 会话（**已接 BaseAgent**） |
| 供应链三件套 | `harness/supply_chain.py` | 锁 → SBOM → 签名（**已接发布链路**） |
| 六类合规模式 | `agents/compliance_patterns.py` | 召回 100%（合成样本） |
| A0 冲突裁决 | `agents/conflict_resolution.py` | 不折中 + 双方证据 100% 留痕 |
| A5 偏离类指标 | `agents/deviation_metrics.py` | 四类指标齐全，零目标突破 P0 |
| E3 过拟合集 | `evaluation/overfit_e3.py` | 80 条，召回 ≥90% / 误杀 ≤10%（多 seed 达标） |
| 驳回库结构化 | `harness/rejection_library.py` | 差距 + 数值 + 下一步 |
| 半年复盘五件事 | `harness/governance.py` | 18.7 全覆盖 |
| 五步质量排查 | `harness/diagnosis.py` | 18.2 顺序强制 |
| 延迟预算分解 | `harness/performance.py` | N1–N4 阶段级 |
| 资源池离线不抢占 | `harness/resources.py` | 在线阻塞 ≤ 5 min/日 |

---

## 六、建议的修复顺序

> **2026-12-05 更新**：1–4 项**已完成**，第 5 项**诊断错误已修正**。
> 剩余顺序见下表。

| 优先级 | 项 | 工作量 | 理由 | 状态 |
|---|---|---|---|---|
| **1** | 上线门接入 L2 复现校验（2.1） | 小 | Q-2 的核心验收口径 | ✅ 完成 |
| **2** | A6 违规模式库（2.3） | 中 | 合规召回 100% 是硬指标 | ✅ 完成 |
| **3** | 记忆 / 工具白名单接进 BaseAgent（3.4/3.5） | 小 | 契约已有实现，只差接线 | ✅ 完成 |
| **4** | 供应链校验接进发布链路（3.6） | 小 | 同上 | ✅ 完成 |
| **5** | ~~补 ACCOUNT / INSTRUMENT / POSITION 数据模型（2.2）~~ | — | ~~M1 一票否决项~~ | ❌ **诊断错误**（见 2.2 修正） |
| **5′** | STRATEGY 实体单一真源（2.2b） | 小 | `approved_quota` 不落库 → "额度多少"无解 | ✅ 完成 |
| **6** | A8 算法切片（3.1）+ A5 偏离类指标（3.2） | 中 | 补齐 Agent 规格的显式要求 | ✅ 完成 |
| **7** | E3 扩到 80 条并实现召回/误杀统计（2.4） | 中 | 唯一能在无标注数据下逼近 PRD 规模的评测集 | ✅ 完成 |
| **8** | A0 真实冲突裁决路径（3.3） | 小 | | ✅ 完成 |

> **2026-12-05 第二轮**：1–8 项**全部完成**。
> 本轮连带修掉一个**真实 bug**：PBO 的 OOS 排名方向写反了 ——
> 一个 IS/OOS 完全一致的好因子算出 PBO=0.841，直接触发 fail-closed 误杀。
> 详见 `src/quant4/overfit/detector.py` 的 `probability_of_backtest_overfitting`。

> **2026-12-05 第三轮（验收器自身审计）**：

| 优先级 | 项 | 工作量 | 理由 | 状态 |
|---|---|---|---|---|
| **9** | VETO-3 五元组进 `run_id`（6.2.1） | 小 | 探针测错了对象 —— 缺陷真实存在但从未被测到 | ✅ 完成 |
| **10** | VETO-4 部署层隔离可验证（6.2.2） | 中 | 「逻辑矩阵 ≠ 部署隔离」 | ✅ 完成 |
| **11** | 9.4 权限快照 diff（6.2.3） | 小 | 能力缺失（不是探针假） | ✅ 完成 |

> 第三轮的核心发现不是"缺了什么"，而是
> **「验收器必须能被验收器自己验收」** ——
> 前两轮的缺陷是实现缺失，这一轮的缺陷是**探针测错了对象**，
> 表现为**全绿**，比缺失更隐蔽。

> **2026-12-05 第四轮（编号撞车 · 假绿）**：

| 优先级 | 项 | 工作量 | 理由 | 状态 |
|---|---|---|---|---|
| **12** | V1/V2 验收门接**真实评测集**（6.2.5） | 中 | 验收门接错了对象 → **假绿放行** | ✅ 完成 |
| **13** | `EvalDimension` 编号消歧（6.2.6） | 小 | 两套 E1–E7 撞号，接错对象看不出来 | ✅ 完成 |
| **14** | A0 冲突裁决接运行时路径（3.3） | 中 | 「契约实现了但运行时没执行」第 4 次发作 | ✅ 完成 |
| **15** | A5 ②③④ 指标计算路径（3.2） | 中 | 有阈值无计算 = 指标值靠调用方自证 | ✅ 完成 |

> 第四轮找到的是**「自证取代取证」的最后一处藏身之地** ——
> 前三轮修的是局部，这一处修的是**验收链的最后一环**：
> 七套评测集跑出来的结果与三阶段验收门之间，
> **从来没有转换代码**。

---

## 六·二、第二轮审计（2026-12-05）：验收探针自身是假的

前一轮（1–8 项）修完的是**被审计对象**。
第二轮换个角度：**审计工具本身对不对？**

### 6.2.1 VETO-3 名不副实 —— 探针测错了对象 ⚠️ 已修复

**PRD 15.2 第 3 项**：「repro_bundle 五元组进回测结果主键
（否则历史回测全部不可上线）」

**修复前的实际实现**：

```python
# src/quant4/agents/backtest_agent.py
run_id=stable_id("run", {
    "factor": factor_id,
    "hyp": hypothesis_hash,
    "cfg": self.config_hash(config),   # ← 只有因子/假设/配置
})
```

`run_id` 缺 `data_snapshot_id` 和 `env_digest` ——
**五元组里的两个核心项没进主键**。

后果是具体的：同因子、同假设、同配置，但**换了数据快照**或
**换了容器镜像**的两次回测，会得到**同一个 `run_id`**。
这正是 PRD 说"历史回测全部不可上线"的情形。

`BacktestAgent` 里 `snapshot_id` 只出现在**第 10 行的 docstring** ——
代码里从来没接过这个参数。

**更严重的是：这个缺陷的验收探针是假的。**

```python
# 修复前的 _probe_repro_bundle_in_pk
base = make()
for field, value in (("code_sha",...), ("data_snapshot_id","s2"), ...):
    if make(**{field: value}) == base:
        return False
```

它只测了 `ReproBundle.fingerprint_hash` 自己 ——
**验证的是"哈希函数没坏"，不是"bundle 进了 run_id"**。

于是 **8 项一票否决探针全绿**，而第 3 项**从未被测到**。

这正是本项目最初要消灭的「自证取代取证」，
只不过这次藏在**验收器自己**里。

对比 VETO-1（`hypothesis_hash`）的探针就是对的 ——
它真的去调 `build_report` 比 `run_id` 变没变。

**修复**：

| 位置 | 改动 |
|---|---|
| `agents/artifacts.py` | `BacktestReport` 持有 `repro_bundle`；新增校验器 `_check_repro_bundle_in_primary_key` —— **重算指纹比对 `run_id`**，不一致直接拒收；缺 bundle 也拒收 |
| `agents/backtest_agent.py` | 新增 `build_repro_bundle()`；`run_id` 改为由 `bundle.fingerprint_hash` 派生；`config_hash` / `cost_model_version` / `calendar_version` 由本方法自算，不让调用方另填（避免两处不一致）；`_run` 从 task payload 取五元组 |
| `harness/acceptance.py` | 重写 `_probe_repro_bundle_in_pk` —— **真的调 `build_report`**，逐项变化比对 `run_id` |
| `tests/test_phase29_veto3_repro_pk.py` | 17 条新测试，含**元测试**：把判定对象换成"坏实现"（`run_id` 不含快照/镜像），验证缺陷确实存在 |

### 6.2.2 VETO-4「四域在部署层隔离」✅ 已修复

PRD 15.2 第 4 项要求「四域在**部署层**隔离
（网络策略可验证，不是配置开关）」。

**修复前的现状**：代码里只有 `Domain` 枚举 + `ISOLATION_MATRIX`
权限矩阵常量 —— **没有部署层网络策略的可验证表示**。
现有探针测的是矩阵常量，不是部署形态。

**核心洞察**：**逻辑矩阵 ≠ 部署隔离**。
逻辑矩阵可以在代码里写得完全正确，
而物理上四域跑在同一台机器、同一个网段、同一个数据库 ——
矩阵照样"正确"，但权限已经退化成"约定"，Q-5 失效。

**修复方案**：把部署拓扑表达成**可校验的数据**，
并与权限矩阵**交叉校验**。

新增 `harness/topology.py`：

| 组件 | 作用 |
|---|---|
| `DeploymentTopology` | 描述真实部署：哪些域在哪台主机 / 哪个网段 / 哪个集群 / 哪些数据库 |
| `HostNode` / `NetworkSegment` / `NetworkPath` | 拓扑的结构元素 |
| `verify_topology()` | 核查拓扑，返回全部违规 |
| `assert_topology_enforced()` | fail-closed 版本，有违规直接抛异常 |
| `reference_topology()` | PRD 9.1 合规形态的参考基准 |
| `PermissionSnapshot` / `diff_permission_snapshots()` | PRD 9.4 权限快照 diff |
| `assert_permission_diff_confirmed()` | 高危新增的二次确认断言 |

**核查项（9 条）**：

1. `topology_unsigned` —— 未经签署的拓扑视为**未部署**；
2. `topology_tampered` —— 签署后内容被改动（哈希不一致）；
3. `domain_not_deployed` —— 某域没有任何部署主机；
4. `host_shared_across_domains` —— 不同域共享主机 = 隔离退化为进程约定；
5. `segment_shared_across_domains` —— 不同域共享网段 = 网络策略形同虚设；
6. `database_shared_across_domains` —— 不同域共享数据库 = 数据隔离彻底失效；
7. `path_not_allowed_by_matrix` —— 拓扑偷开了矩阵不允许的路径；
8. `path_missing_vs_matrix` —— 矩阵允许但拓扑没声明 = 声明与实现脱节；
9. `prod_shares_cluster` / `research_egress_path` / `domain_not_allowed_in_segment` / `segment_undeclared` —— 生产域独立性、研究域无外网、网段白名单。

**探针重写**（`_probe_four_domain_deploy_isolation`）：
不再只测矩阵常量，而是真的去核查部署拓扑 ——
参考拓扑必须全绿，且 **9 种破坏形态每一种都必须被抓出来**。
同时保留令牌层的断言（A3 的 token 里**根本不存在** `submit_order`）。

**设计立场（重要）**：

本模块**不假装自己能验证真实网络**。
代码无法证明生产环境的 iptables 规则长什么样。
本模块做的是：

1. 把声明的拓扑变成**可校验的数据结构** —— 声明错了会被拦下；
2. 要求声明与**权限矩阵一致** —— 两边对不上会被拦下；
3. 要求高危域有**物理隔离证据**（独立主机/网段/集群）；
4. 要求部署清单**被签署并留痕** —— 无人签署视为未部署。

真正验证网络的是**部署期的外部审计**；
本模块保证的是"**声明与代码不矛盾**"，
且"**声明缺失时 fail-closed**"。

这比"矩阵里写个 `None` 就以为隔离了"要诚实得多，
也比"什么都不做"要强得多。

**接入上线门**：G6 新增第 8 条硬前置 ——
`DeploymentIsolationEvidence` 缺失或未通过 → **BLOCKED**。

### 6.2.3 9.4「权限快照 diff」✅ 已修复

PRD 9.4 要求「每周对比权限配置，新增高危授权
（生产域/大额度）必须二次确认」。

**修复前的现状**：`harness/permission.py` 里**没有**快照 diff 机制 ——
属于**能力缺失**（不是探针假）。

**修复方案**：

- `PermissionSnapshot.capture()` —— 从 `PermissionFabric` 采集快照；
- `diff_permission_snapshots()` —— 比对两份快照，产出
  `added` / `removed` / `high_risk_added`；
- **高危判定**：生产域授权，或任何 `submit_order` 动作；
- `assert_permission_diff_confirmed()` —— 高危新增必须带
  `confirmed_by` + `confirmation_id`。
  **空凭证 = 没有确认过** —— 不接受"我确认过了"这种自证。

**接入上线门**：G6 新增第 9 条硬前置 ——
`PermissionDiffEvidence` 缺失，或存在未确认的高危新增 → **BLOCKED**。

### 6.2.4 第三轮的通用教训

**验收器必须能被"验收器自己"验收。**

一个探针如果只测了被测系统的**内部组件**，
而没测**组件与真实调用路径的连接**，那它就是自证的。

可复用的自检手法（已落地在 `tests/test_phase29_*.py`）：

1. **先实现正确版本**，确认探针绿；
2. **故意把实现改坏**（比如让 `run_id` 少算一项）；
3. **确认探针变红** —— 这是探针有效性的证明；
4. 恢复正确实现，确认探针重新变绿。

只有第 3 步做了，才算真的测到了东西。

### 6.2.5 第四轮：V1/V2 验收门接错了对象 ⚠️→✅ 已修复

**这是「自证取代取证」的最后一处藏身之地。**

#### 缺陷

PRD 15.3 的三阶段验收门：

| 阶段 | 判据 |
|---|---|
| V1 功能验收（M1 末） | **E1/E2/E3/E5 达标** + 8 项一票否决全绿 |
| V2 安全验收（M2 末） | **E4/E6/E7 达标** + 红队 3 项全过 + 权限快照审计 |

这里的"E1/E2/E3/E5"指的是 **PRD 15.1 的七套评测集**
（E1 主金标集 / E2 复现集 / E3 过拟合集 / E5 幻觉集）。

**但旧实现接的是完全不同的东西**：

```python
# 旧接口
runner.evaluate(AcceptanceStage.V1,
                dimension_pass_rates={"E1": 1.0, "E2": 1.0, ...})
```

三个缺陷叠在一起：

| # | 缺陷 | 后果 |
|---|---|---|
| 1 | **对象错了** | 喂进去的是 `EvalDimension` 的**幻觉维度通过率**，PRD 要的是**主金标集一致率** |
| 2 | **自证** | 调用方报 `1.0` 就通过 —— **没跑评测也能过** |
| 3 | **七套评测集与验收门之间从来没有转换代码** | `EvalSetResult` 根本进不了验收门 |

**最严重的是第 1+2 条的组合 —— 假绿**：

- "幻觉维度通过率"现在恒为 1.0 → **白送**；
- "主金标集一致率"要人工标注 120 条 → 现在**必然不通过**。

于是 V1 验收门传 `{"E1": 1.0}` 就能放行，
**但真金标集一条都没标**。

#### 为什么前三轮没抓到

前三轮修的都是**单个组件**（VETO 探针、部署拓扑、权限 diff）。
这一处的问题在**组件之间**——
七套评测集和验收门是两个独立实现的模块，
它们之间**从来没有被连起来过**。

grep 查不出来，因为**两边的代码各自都没问题**。

#### 修复

**验收门改为接 `EvalSetResult`**（含规模/阈值/理由），
并**主动重新核对**该评测集自己的 PRD 15.1 达标线：

```python
def _check_eval_set(code, result, reasons):
    if not result.size_ok:
        reasons.append(f"{code} 规模不达标：{result.total} 条")
    if not result.threshold_ok:
        reasons.append(f"{code} 未达达标线：...")
    if not result.secondary_ok:
        reasons.append(f"{code} 次要阈值未过：...")
```

裸数字接口 `dimension_pass_rates` **已移除** ——
留着它就等于留着自证的口子。

新增两条龙入口：

- `build_eval_results()` —— 跑七套评测集，产出 `代号 → EvalSetResult`；
- `evaluate_acceptance(stage, ...)` —— 跑评测集 → 执行验收门。

#### 修复后的实际行为

```
V1（E1 未标注）:
  passed: False
  - E1 规模不达标：0 条（EvalSetCode.E1_GOLD）
  - E1 未达达标线：规模不足：0 < 120；一致率 0.0% < 95%；标注覆盖不足：已定论 0 / 模板 120

V2（E4/E6/E7 全部跑通）:
  passed: True
```

**这才是正确的行为** —— V2 靠构造出来的评测集 legit 通过，
V1 因为真金标集还没标注而**明确挡住**。

**宁可明确说"还不能验收"，也不给一个看起来好看的假绿。**

### 6.2.6 第四轮：两套 E1–E7 编号撞车 ⚠️→✅ 已修复

#### 缺陷

PRD 里 `E1`–`E7` 的**唯一权威定义**在 15.1（七套评测集）。
但 `evaluation/suite.py` 的 `EvalDimension` 也叫 "E1"…"E7"：

| 编号 | PRD 15.1 评测集（验收门看这个） | suite 的维度（PRD 4.1 行为类） |
|---|---|---|
| E1 | 主金标集 | 幻觉 · 编造数据字段 |
| E2 | 复现集 | 幻觉 · 编造回测数字 |
| E3 | 过拟合集 | 幻觉 · 编造经济学逻辑 |
| E4 | 权限集 | 幻觉 · 把相关性说成因果 |
| E5 | 幻觉集 | 幻觉 · 空检索自由发挥 |
| E6 | 合规集 | （无对应） |
| E7 | 归因集 | （无对应） |

**编号相同，含义完全不同。**

这正是 6.2.5 那个缺陷能长期存在的原因 ——
验收门接错对象时，**代码里完全看不出来**，
因为键名 `"E1"` 两边都一样。

suite 的旧文档串还引用了**不存在的章节**：
声称对应"PRD 5.4 六层评测体系"与"12.2 验收矩阵"——
但 PRD 里 5.4 是"FR-A4 风险归因 Agent"，12.2 是"容量与成本"。

#### 修复

**`EvalDimension` 编号改为 D1–D7**（D = Dimension），
从**标识符层面**消除歧义 —— 而不是靠文档提醒。

同时新增 `ACCEPTANCE_EVAL_SET_NAMES` 常量，
把 PRD 15.1 的七套评测集名称**显式登记**，
并在 docstring 里给出两套编号的对照表。

测试锁定：`test_suite_dimensions_do_not_collide_with_prd_15_1`
断言两套编号**交集为空** —— 以后谁再改回去，测试会红。

### 6.2.7 第四轮的通用教训

**编号撞车不是文档问题，是标识符问题。**

两套都叫 "E1" 的东西共存在一个代码库里，
后果不是"读起来有点乱"，而是**接错对象时无法被察觉**。

可复用的自检手法（已落地在 `tests/test_phase32_*.py`）：

1. **枚举同一仓库里所有同形编号的标识符**；
2. **断言它们的交集为空** —— 让撞车变成**测试失败**而不是**review 时的眼力活**；
3. 对**跨层引用**（"V1 要求 E1"）额外加一条**语义断言**：
   不只检查键名对得上，还检查**名字对得上**
   （`ACCEPTANCE_EVAL_SET_NAMES["E1"] == "主金标集"`）。

第 3 条是关键 —— 只检查键名，
撞号依然能蒙混过关。

---

## 七、附：本审计方法的一个说明

审计里刻意区分了两件事：

- **"有字段" ≠ "有逻辑"** —— 例如 `risk_model_version` 存在，
  但没有 `RiskModel` 实体；`ReproLevel` 存在，但没有门禁引用它。
  这类"孤立的实现"是最容易被误判为已完成的地方，
  所以本审计对每个 P0/P1 项都给出了**可复现的验证命令**（如 `grep`）。
- **"文档写了" ≠ "实现了"** —— PRD 5.0 记忆契约、PRD 12.4 注入防护
  在模块 docstring 里都写得很完整，但运行时没接线。

**但本审计自己在这两条上都翻过车，所以要补上第三条**：

- **"grep 查不到" ≠ "不存在"** ——
  本审计用 `grep ReproLevel gates.py` 下结论说"上线 L2 完全落空"，
  却漏看了 `pipeline.py` 里有另一套实现。
  正确的问法是「**有几条路径能到达这个判定**」。
- **"ER 图里有的" ≠ "PRD 要求有的"** ——
  我曾把 ACCOUNT / INSTRUMENT / POSITION 列为 P0，
  但 PRD 的 ER 图里**根本没有这三个实体**。
  拿"我以为该有的"当标准，是审计最容易犯的错。
- **"模块实现了" ≠ "运行时执行了"** ——
  这类问题 grep 完全查不出来，只能靠**行为断言**。

**审计结论被推翻时，正确的做法是保留推翻过程并标注**，
而不是直接改掉 —— 否则就等于假装第一次就判对了，
而下次还会犯同样的错。
  契约与实现之间必须有测试来钉死，否则文档会漂移。
