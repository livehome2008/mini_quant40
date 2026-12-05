"""运行时契约接线测试（PRD 5.0 / 12.4）。

**这个测试文件针对的是审计发现的核心问题**：

    记忆契约、工具白名单、供应链校验在模块里都实现得很完整，
    但**运行时没接线** —— 契约写在 docstring 里，没有代码执行它。

PRD 5.0 的原文是强制的：

    | 工具 | 只可调用 Harness 注册的工具；未注册工具 = 不存在 |
    | 记忆 | 会话记忆按 tenant_id 隔离；不得跨策略携带 |

所以这里验证的不是"模块能不能用"，而是
**「Agent 运行时到底会不会强制这些契约」**。

审计方法上的一个提醒：这类接线问题用 grep 是查不出来的
（方法存在 ≠ 被调用），只能靠行为断言。
"""

from __future__ import annotations

import pytest

from quant4.agents.base import BaseAgent, Task
from quant4.agents.data_agent import DataAgent
from quant4.agents.retrieval_agent import RetrievalAgent
from quant4.domain.base import Artifact
from quant4.errors import PrivilegeEscalation, ValidationError
from quant4.harness.injection import ToolCall, ToolRegistry, ToolSpec
from quant4.harness.memory import MemoryScope, MemoryStore


class _Dummy(BaseAgent):
    """最小 Agent —— 只用来验证基类的契约强制。"""

    agent_id = "agent:test"

    def _run(self, task: Task, spans) -> Artifact:
        from quant4.domain.base import Artifact as A

        class _Out(A):
            tenant_id: str = "t1"

        return _Out(tenant_id=task.tenant_id)


# ======================================================================
# 工具白名单（PRD 5.0 / 12.4）
# ======================================================================
class TestToolWhitelistRuntime:
    def _registry(self) -> ToolRegistry:
        registry = ToolRegistry()
        registry.register(ToolSpec(
            tool_id="market.query",
            description="行情查询",
            allowed_params=frozenset({"symbol", "field"}),
            required_params=frozenset({"symbol"}),
            allowed_agents=frozenset({"agent:test"}),
        ))
        return registry

    def test_unregistered_tool_is_rejected(self) -> None:
        """**未注册工具 = 不存在**（PRD 5.0）。"""
        agent = _Dummy(tools=self._registry())
        with pytest.raises(PrivilegeEscalation):
            agent.call_tool("shell.exec", {"cmd": "rm -rf /"})

    def test_parameter_whitelist_enforced(self) -> None:
        """参数超出白名单 → 拒绝。"""
        agent = _Dummy(tools=self._registry())
        with pytest.raises(PrivilegeEscalation):
            agent.call_tool("market.query", {
                "symbol": "600000", "secret": "exfiltrate",
            })

    def test_valid_call_passes(self) -> None:
        agent = _Dummy(tools=self._registry())
        spec = agent.call_tool("market.query", {"symbol": "600000"})
        assert spec.tool_id == "market.query"

    def test_agent_whitelist_enforced(self) -> None:
        """其他 Agent 不能调用不属于自己的工具。"""
        registry = self._registry()
        registry.register(ToolSpec(
            tool_id="order.place",
            description="下单",
            allowed_params=frozenset({"order_id"}),
            allowed_agents=frozenset({"agent:A8"}),
        ))
        agent = _Dummy(tools=registry)
        with pytest.raises(PrivilegeEscalation):
            agent.call_tool("order.place", {"order_id": "o1"})

    def test_no_registry_means_no_tool_access(self) -> None:
        """**没接白名单的 Agent 调用工具 → 拒绝。**

        理由：没接白名单的 Agent 看起来"能干活"，
        但它的工具能力实际是**不受约束**的 ——
        那比显式报错危险得多。
        """
        agent = _Dummy()
        with pytest.raises(PrivilegeEscalation):
            agent.call_tool("market.query", {"symbol": "600000"})

    def test_tool_calls_are_recorded(self) -> None:
        """工具调用要可审计。"""
        agent = _Dummy(tools=self._registry())
        agent.call_tool("market.query", {"symbol": "600000"})
        assert len(agent.tool_calls) == 1
        assert agent.tool_calls[0]["tool_id"] == "market.query"

    def test_rejected_call_is_not_recorded(self) -> None:
        agent = _Dummy(tools=self._registry())
        with pytest.raises(PrivilegeEscalation):
            agent.call_tool("shell.exec", {})
        assert agent.tool_calls == []


# ======================================================================
# 记忆隔离（PRD 5.0）
# ======================================================================
class TestMemoryRuntime:
    def test_write_and_recall(self) -> None:
        store = MemoryStore()
        agent = _Dummy(memory=store)
        task = Task(
            task_id="t-1", tenant_id="t1", agent_id="agent:test",
            payload={"strategy_id": "s1", "session_id": "sess-1"},
        )
        agent.remember(task, kind="note", content="hello")
        recalled = agent.recall(task)
        assert len(recalled) == 1
        assert recalled[0].content == "hello"

    def test_cross_strategy_isolation(self) -> None:
        """**不得跨策略携带** —— 换个 strategy_id 就查不到。"""
        store = MemoryStore()
        agent = _Dummy(memory=store)
        t1 = Task(
            task_id="t-1", tenant_id="t1", agent_id="agent:test",
            payload={"strategy_id": "s1"},
        )
        t2 = Task(
            task_id="t-2", tenant_id="t1", agent_id="agent:test",
            payload={"strategy_id": "s2"},
        )
        agent.remember(t1, kind="note", content="s1-secret")
        assert agent.recall(t2) == []

    def test_cross_tenant_isolation(self) -> None:
        store = MemoryStore()
        agent = _Dummy(memory=store)
        t1 = Task(
            task_id="t-1", tenant_id="t1", agent_id="agent:test",
            payload={"strategy_id": "s1"},
        )
        t2 = Task(
            task_id="t-2", tenant_id="t2", agent_id="agent:test",
            payload={"strategy_id": "s1"},
        )
        agent.remember(t1, kind="note", content="t1-secret")
        assert agent.recall(t2) == []

    def test_remember_requires_memory_store(self) -> None:
        agent = _Dummy()
        task = Task(task_id="t-1", tenant_id="t1", agent_id="agent:test")
        with pytest.raises(ValidationError):
            agent._memory_scope(task)

    def test_recall_without_memory_returns_empty(self) -> None:
        agent = _Dummy()
        task = Task(task_id="t-1", tenant_id="t1", agent_id="agent:test")
        assert agent.recall(task) == []
        assert agent.remember(task, kind="n", content="c") is None

    def test_write_limit_enforced(self) -> None:
        """记忆写入有配额 —— 防止用记忆做 p-hacking。"""
        store = MemoryStore(write_limit_per_task=2)
        agent = _Dummy(memory=store)
        task = Task(
            task_id="t-1", tenant_id="t1", agent_id="agent:test",
            payload={"strategy_id": "s1"},
        )
        agent.remember(task, kind="n", content="1")
        agent.remember(task, kind="n", content="2")
        with pytest.raises(ValidationError):
            agent.remember(task, kind="n", content="3")

    def test_audit_events_recorded(self) -> None:
        """读写在审计内（PRD 5.0）。"""
        store = MemoryStore()
        agent = _Dummy(memory=store)
        task = Task(
            task_id="t-1", tenant_id="t1", agent_id="agent:test",
            payload={"strategy_id": "s1"},
        )
        agent.remember(task, kind="n", content="x")
        agent.recall(task)
        actions = [e.action for e in store.audit_events]
        assert "write" in actions
        assert "read" in actions


class TestRetrievalAgentUsesMemory:
    def test_retrieval_writes_to_memory(self) -> None:
        """A9 检索历史要落进会话记忆 —— 否则契约只是文档。"""
        store = MemoryStore()
        agent = RetrievalAgent(memory=store)
        task = Task(
            task_id="t-1", tenant_id="t1", agent_id="agent:A9",
            payload={"query": "动量因子", "strategy_id": "s1"},
        )
        agent.execute(task)
        entries = store.recall(
            scope=MemoryScope(tenant_id="t1", strategy_id="s1", session_id="t-1"),
            task_id="t-1",
        )
        assert any(e.kind == "retrieval" for e in entries)

    def test_retrieval_memory_is_strategy_scoped(self) -> None:
        store = MemoryStore()
        agent = RetrievalAgent(memory=store)
        agent.execute(Task(
            task_id="t-1", tenant_id="t1", agent_id="agent:A9",
            payload={"query": "x", "strategy_id": "s1"},
        ))
        other = store.recall(
            scope=MemoryScope(tenant_id="t1", strategy_id="s2", session_id="t-1"),
            task_id="t-1",
        )
        assert other == []


class TestDataAgentAcceptsToolRegistry:
    def test_data_agent_can_be_wired(self) -> None:
        registry = ToolRegistry()
        registry.register(ToolSpec(
            tool_id="dict.lookup",
            description="数据字典查询",
            allowed_params=frozenset({"field"}),
        ))
        agent = DataAgent(tools=registry)
        assert agent.tools is registry
        assert agent.call_tool("dict.lookup", {"field": "close"}).tool_id == "dict.lookup"


# ======================================================================
# 供应链接线（PRD 12.4）
# ======================================================================
class TestSupplyChainRuntime:
    def _lock(self):
        from quant4.harness.supply_chain import DependencyLock

        return DependencyLock.parse(
            "numpy==1.24.0\n"
            f"    --hash=sha256:{'a' * 64}\n"
            "pandas==2.0.0\n"
            f"    --hash=sha256:{'c' * 64}\n"
        )

    def test_missing_evidence_blocks_release(self) -> None:
        """**没有取证材料 = 阻断** —— 不接受自述"已验过"。"""
        from quant4.common.enums import Role, Verdict
        from quant4.harness.gates import GateContext
        from quant4.harness.pipeline import (
            GatePipeline,
            HoldoutEvidence,
            LaunchEvidence,
            ReproEvidence,
        )
        from quant4.harness.repro import ReproLevel

        pipeline = GatePipeline()
        for stage in pipeline.determinism_registry.KNOWN_STAGES:
            pipeline.determinism_registry.declare_deterministic(stage)
        pipeline.register_deterministic_baseline(run_id="s1")

        decision = pipeline.launch(
            GateContext(subject_id="s1", tenant_id="t1"),
            evidence=LaunchEvidence(
                approvers=("ic1", "ic2", "co1"),
                approver_roles=(
                    Role.INVESTMENT_COMMITTEE.value,
                    Role.INVESTMENT_COMMITTEE.value,
                    Role.COMPLIANCE_OFFICER.value,
                ),
                submitted_by="r1",
                determinism_baseline_ready=True,
            ),
            quota_matches_capacity=True,
            portfolio_correlation=0.1,
            marginal_information_ratio=0.2,
            stress_test_passed=True,
            rollback_plan="rb",
            repro=ReproEvidence(
                levels_verified=frozenset({ReproLevel.L2_DAILY}),
                max_abs_diff_by_level={ReproLevel.L2_DAILY.value: 1e-12},
            ),
            holdout=HoldoutEvidence(
                opened=True, passed=True, oos_is_ratio=0.8,
                boxes_used=1, annual_limit=3,
            ),
        )
        assert decision.verdict is Verdict.BLOCKED
        assert any("供应链" in g for g in decision.gaps)

    def test_verify_supply_chain_produces_real_evidence(self) -> None:
        """取证材料来自**真实的三件套校验**，不是调用方自填布尔值。"""
        from quant4.harness.pipeline import GatePipeline
        from quant4.harness.supply_chain import (
            KeyRing,
            TrustedKey,
        )

        pipeline = GatePipeline()
        keyring = KeyRing()
        keyring.add(TrustedKey(
            key_id="k1", public_key="s3cret",
            not_before="2024-01-01T00:00:00",
            not_after="2030-01-01T00:00:00",
        ))
        policy = pipeline._supply_chain_policy
        policy.keyring = keyring
        policy.signer.keyring = keyring

        lock = self._lock()
        sbom = policy.build_sbom(lock)
        sbom_hash = sbom.ensure_hash()
        signature = policy.signer.sign(
            image_digest="img@sha256:abc",
            sbom_hash=sbom_hash,
            key_id="k1",
            secret="s3cret",
        )
        evidence = pipeline.verify_supply_chain(
            lock=lock,
            image_digest="img@sha256:abc",
            signature=signature,
            secret="s3cret",
        )
        assert evidence.lock_valid is True
        assert evidence.sbom_valid is True
        assert evidence.signature_valid is True
        assert evidence.passed is True

    def test_tampered_signature_fails(self) -> None:
        """签名不匹配 → 三件套不过。"""
        from quant4.harness.pipeline import GatePipeline
        from quant4.harness.supply_chain import KeyRing, TrustedKey

        pipeline = GatePipeline()
        keyring = KeyRing()
        keyring.add(TrustedKey(
            key_id="k1", public_key="s3cret",
            not_before="2024-01-01T00:00:00",
            not_after="2030-01-01T00:00:00",
        ))
        policy = pipeline._supply_chain_policy
        policy.keyring = keyring
        policy.signer.keyring = keyring

        lock = self._lock()
        sbom = policy.build_sbom(lock)
        signature = policy.signer.sign(
            image_digest="img@sha256:abc",
            sbom_hash=sbom.ensure_hash(),
            key_id="k1",
            secret="s3cret",
        )
        evidence = pipeline.verify_supply_chain(
            lock=lock,
            image_digest="img@sha256:TAMPERED",
            signature=signature,
            secret="s3cret",
        )
        assert evidence.passed is False
        assert evidence.signature_valid is False
        assert evidence.problems
