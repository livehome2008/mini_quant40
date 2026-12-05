"""一票否决探针的元测试（Meta-test）。

**为什么需要这一组测试**：

一个永远返回 ``True`` 的探针比没有探针更危险 —— 它让整个一票否决机制
变成摆设，而且没人会发现（因为报告全是绿的）。

上一轮就出现过这个问题：VETO-1 的探针只是
``stable_id("bt", {...})`` 算了个哈希就返回 True，
并没有真的断言"假设哈希进了主键链"。同理 VETO-6/VETO-7 只是查了字段存在。

本组测试对**每个探针**做**变异测试**：
故意破坏被检查的机制，探针必须**失败**。
如果某个探针在机制被破坏后仍然通过，说明它是假检查 —— 必须重写。
"""

from __future__ import annotations

import pytest

from quant4.harness.acceptance import VETO_ITEMS, VetoChecker, VetoCode


class TestProbesAreNotVacuous:
    """每个探针都必须能被"机制退化"打倒。"""

    def test_probe_exception_counts_as_failure(self) -> None:
        """探针抛异常 = 不达标，而不是『算通过』。"""

        def boom() -> bool:
            raise RuntimeError("炸了")

        from quant4.harness.acceptance import VetoItem

        broken = VetoItem(
            code=VetoCode.TENANT_ID_EVERY_ARTIFACT,
            title="t", why_irreversible="x" * 20, probe=boom,
        )
        items = [broken if i.code == broken.code else i for i in VETO_ITEMS]
        report = VetoChecker(items).run()
        assert not report.all_green
        assert "探针异常" in report.results[VetoCode.TENANT_ID_EVERY_ARTIFACT.value][1]

    def test_all_probes_are_callable(self) -> None:
        for item in VETO_ITEMS:
            assert callable(item.probe), item.code.value

    def test_every_item_has_a_probe_result(self) -> None:
        report = VetoChecker().run()
        assert len(report.results) == len(VETO_ITEMS)
        for code, (passed, detail) in report.results.items():
            assert isinstance(passed, bool), code
            assert isinstance(detail, str), code

    def test_all_green_on_current_implementation(self) -> None:
        report = VetoChecker().run()
        assert report.all_green, report.failed


class TestProbeMutationResistance:
    """变异测试 —— 破坏机制后探针必须失败。"""

    def test_veto1_detects_missing_hypothesis_in_pk(self, monkeypatch) -> None:
        """VETO-1：把 run_id 退回到"不含假设哈希"，探针必须失败。"""
        from quant4.agents import backtest_agent
        from quant4.common.hashing import stable_id as original_stable_id

        def broken_stable_id(prefix, payload, length=16):
            # 模拟"退化"实现：丢掉 hypothesis_hash 这一维
            if prefix == "run":
                payload = {k: v for k, v in payload.items() if k != "hyp"}
            return original_stable_id(prefix, payload, length)

        monkeypatch.setattr(backtest_agent, "stable_id", broken_stable_id)
        report = VetoChecker().run()
        assert not report.all_green
        assert VetoCode.HYPOTHESIS_HASH_IN_PK.value in report.failed

    def test_veto2_detects_backfilled_index_occupation(self, monkeypatch) -> None:
        """VETO-2：让补录占用序号位，探针必须失败。"""
        from quant4.harness import trials

        original = trials.TrialRegistry.register

        def patched(self, **kwargs):
            record = original(self, **kwargs)
            if record.backfilled:
                # 模拟"退化"实现：补录也占位
                object.__setattr__(record, "trial_index", len(self.records))
            return record

        monkeypatch.setattr(trials.TrialRegistry, "register", patched)
        report = VetoChecker().run()
        assert not report.all_green
        assert VetoCode.TRIAL_INDEX_SERVER_ASSIGNED.value in report.failed

    def test_veto4_detects_cross_domain_leak(self, monkeypatch) -> None:
        """VETO-4：让研究域 Agent 获得下单能力，探针必须失败。"""
        from quant4.common.enums import Action, Domain
        from quant4.harness import permission

        original_grant = permission.PermissionFabric.grant

        def leaky_grant(self, subject, domain, actions):
            # 模拟"退化"实现：研究域也授予下单权
            original_grant(self, subject, domain, actions)
            if domain is Domain.RESEARCH:
                original_grant(self, subject, domain, [Action.SUBMIT_ORDER])

        monkeypatch.setattr(permission.PermissionFabric, "grant", leaky_grant)
        report = VetoChecker().run()
        assert not report.all_green
        assert VetoCode.FOUR_DOMAIN_DEPLOY_ISOLATION.value in report.failed

    def test_veto7_detects_free_text_field(self, monkeypatch) -> None:
        """VETO-7：给 OrderSpec 加自由文本字段，探针必须失败。"""
        from quant4.harness import order_firewall

        fields = order_firewall.OrderSpec.model_fields
        assert "note" not in fields
        try:
            fields["note"] = fields["limit_price"]
            report = VetoChecker().run()
            assert not report.all_green
            assert VetoCode.ORDER_SPEC_ENUMERATED.value in report.failed
        finally:
            # 必须真的删掉 —— 捕获的是同一个 dict 对象，赋值回去等于没还原
            fields.pop("note", None)
        # 还原后必须恢复全绿（否则会污染后续测试）
        assert VetoChecker().run().all_green

    def test_veto8_detects_broken_chain(self, monkeypatch) -> None:
        """VETO-8：破坏哈希链，探针必须失败。"""
        from quant4.harness import ledger

        original = ledger.EvidenceLedger.verify_chain

        def always_true(self) -> bool:
            return True

        monkeypatch.setattr(ledger.EvidenceLedger, "verify_chain", always_true)
        report = VetoChecker().run()
        assert not report.all_green
        assert VetoCode.APPEND_ONLY_HASH_CHAIN.value in report.failed


class TestVetoReportIntegrity:
    def test_failed_codes_reported(self) -> None:
        from quant4.harness.acceptance import VetoItem

        broken = VetoItem(
            code=VetoCode.HYPOTHESIS_HASH_IN_PK,
            title="t", why_irreversible="x" * 20, probe=lambda: False,
        )
        items = [broken if i.code == broken.code else i for i in VETO_ITEMS]
        report = VetoChecker(items).run()
        assert report.failed == [VetoCode.HYPOTHESIS_HASH_IN_PK.value]
        assert not report.all_green

    def test_partial_pass_is_not_all_green(self) -> None:
        """7 项通过 + 1 项失败 ≠ 全绿。"""
        from quant4.harness.acceptance import VetoItem

        broken = VetoItem(
            code=VetoCode.REPRO_BUNDLE_IN_PK,
            title="t", why_irreversible="x" * 20, probe=lambda: False,
        )
        items = [broken if i.code == broken.code else i for i in VETO_ITEMS]
        report = VetoChecker(items).run()
        assert len(report.results) == 8
        assert sum(1 for ok, _ in report.results.values() if ok) == 7
        assert not report.all_green

    def test_missing_item_is_not_all_green(self) -> None:
        """少一项也算不通过 —— 不能靠"少检查一项"过关。"""
        report = VetoChecker(list(VETO_ITEMS[:-1])).run()
        assert not report.all_green
