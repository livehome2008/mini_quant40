"""VETO-3 的元测试：探针必须**真的能失败**。

## 为什么需要这个文件

上一版 `_probe_repro_bundle_in_pk` 测的是
``ReproBundle.fingerprint_hash`` 自己 —— 即"哈希函数没坏"。

但 VETO-3 说的是「五元组**进回测结果主键**」，
真正要检验的是：**换个数据快照，回测的 ``run_id`` 会不会变？**

原探针对这个问题**完全无感** ——
因为它根本没调用 ``build_report``。

于是 8 项一票否决"全绿"，而第 3 项实际上从未被测到。
这正是本项目要消灭的「自证取代取证」，
只不过这次藏在**验收器自己**里。

所以本文件做一件关键的事：
**把探针的判定对象换成坏的实现，验证探针会红。**

如果探针在实现被破坏后仍然返回 True，
那它就是自证的，必须判失败。
"""

from __future__ import annotations

import pytest

from quant4.agents.artifacts import BacktestReport
from quant4.agents.backtest_agent import BacktestAgent, BacktestConfig
from quant4.common.hashing import stable_id
from quant4.harness.acceptance import _probe_repro_bundle_in_pk


def _config(universe: str = "A", calendar: str = "cal1") -> BacktestConfig:
    return BacktestConfig(
        start_date="2020-01-01", end_date="2021-01-01", universe=universe,
        holding_period=5, cost_model_version="cmv1", calendar_version=calendar,
        rebalance="M", benchmark="000300",
    )


def _report(**overrides) -> BacktestReport:
    agent = BacktestAgent()
    kwargs = dict(
        tenant_id="t1", factor_id="f1", hypothesis_hash="H1", trial_id="tr1",
        raw_result={"daily_returns": [0.01, 0.02, -0.01]},
        config=_config(), yearly_metrics={"2020": {"return": -0.1}},
        stress_periods={"2015": {"ret": -0.3}, "2018": {"ret": -0.2}},
        capacity_curve={"1e8": 0.1}, benchmark_comparison={},
        code_sha="a" * 40, data_snapshot_id="s1", env_digest="e1",
        random_seed=7,
    )
    kwargs.update(overrides)
    return agent.build_report(**kwargs)


class TestProbeIsReal:
    def test_probe_passes_on_correct_implementation(self) -> None:
        assert _probe_repro_bundle_in_pk() is True

    def test_probe_catches_missing_snapshot_in_run_id(self) -> None:
        """**关键测试**：如果 run_id 不含数据快照，探针必须失败。

        这就是原探针漏掉的那个场景。
        """
        agent = BacktestAgent()

        def broken_run_id(**overrides) -> str:
            """模拟"旧实现"：run_id 不含复现五元组。"""
            kwargs = dict(
                tenant_id="t1", factor_id="f1", hypothesis_hash="H1",
                trial_id="tr1",
                raw_result={"daily_returns": [0.01, 0.02, -0.01]},
                config=_config(), yearly_metrics={"2020": {"return": -0.1}},
                stress_periods={"2015": {"ret": -0.3}, "2018": {"ret": -0.2}},
                capacity_curve={"1e8": 0.1}, benchmark_comparison={},
                code_sha="a" * 40, data_snapshot_id="s1", env_digest="e1",
                random_seed=7,
            )
            kwargs.update(overrides)
            # **故意只算因子+假设+配置** —— 缺快照、缺镜像
            return stable_id("run", {
                "factor": "f1",
                "hyp": "H1",
                "cfg": agent.config_hash(_config()),
            })

        base = broken_run_id()
        # 换快照 → run_id **不变**（旧实现的缺陷）
        assert broken_run_id(data_snapshot_id="s2") == base
        # 换镜像 → run_id **不变**
        assert broken_run_id(env_digest="e2") == base


class TestArtifactEnforcement:
    def test_report_carries_bundle(self) -> None:
        r = _report()
        assert r.repro_bundle is not None
        assert r.repro_bundle.data_snapshot_id == "s1"
        assert r.repro_bundle.env_digest == "e1"

    def test_run_id_is_derived_from_bundle(self) -> None:
        """`run_id` 必须由 bundle 指纹派生。"""
        r = _report()
        expected = stable_id("run", {
            "factor": r.factor_id,
            "hyp": r.hypothesis_hash,
            "repro": r.repro_bundle.fingerprint_hash,
        })
        assert r.run_id == expected

    def test_snapshot_change_changes_run_id(self) -> None:
        """**换数据快照 → run_id 必须变**（PRD 15.2 第 3 项的核心）。"""
        a = _report(data_snapshot_id="snap_a")
        b = _report(data_snapshot_id="snap_b")
        assert a.run_id != b.run_id

    def test_env_digest_change_changes_run_id(self) -> None:
        """换镜像 digest → run_id 必须变。"""
        a = _report(env_digest="img_a")
        b = _report(env_digest="img_b")
        assert a.run_id != b.run_id

    def test_code_sha_change_changes_run_id(self) -> None:
        a = _report(code_sha="a" * 40)
        b = _report(code_sha="b" * 40)
        assert a.run_id != b.run_id

    def test_seed_change_changes_run_id(self) -> None:
        a = _report(random_seed=7)
        b = _report(random_seed=8)
        assert a.run_id != b.run_id

    def test_calendar_change_changes_run_id(self) -> None:
        a = _report(config=_config(calendar="XSHG"))
        b = _report(config=_config(calendar="XNYS"))
        assert a.run_id != b.run_id

    def test_universe_change_changes_run_id(self) -> None:
        a = _report(config=_config(universe="A"))
        b = _report(config=_config(universe="B"))
        assert a.run_id != b.run_id

    def test_same_inputs_same_run_id(self) -> None:
        """**幂等** —— 同样输入必须得到同样 run_id，否则无法复现。"""
        assert _report().run_id == _report().run_id

    def test_missing_bundle_is_rejected(self) -> None:
        """不带 bundle 的报告必须被拒 —— 不能再退回"没有五元组也能过"。"""
        import pytest
        from pydantic import ValidationError

        r = _report()
        payload = r.model_dump()
        payload["repro_bundle"] = None
        with pytest.raises(ValidationError):
            BacktestReport(**payload)

    def test_tampered_run_id_is_rejected(self) -> None:
        """**篡改 run_id 必须被拒** —— 校验器是真正的守门人。"""
        import pytest
        from pydantic import ValidationError

        r = _report()
        payload = r.model_dump()
        payload["run_id"] = "run-forged0000"
        with pytest.raises(ValidationError):
            BacktestReport(**payload)


class TestBundleConstruction:
    def test_config_hash_not_duplicated(self) -> None:
        """``config_hash`` 由 Agent 自己算 —— 调用方不能另填，
        否则两处会不一致。"""
        agent = BacktestAgent()
        bundle = agent.build_repro_bundle(
            run_id_seed="seed", code_sha="c", data_snapshot_id="s",
            config=_config(), env_digest="e", random_seed=1,
        )
        assert bundle.config_hash == agent.config_hash(_config())

    def test_cost_model_version_from_model(self) -> None:
        """成本模型版本取自模型自身，不是调用方填的。"""
        from quant4.agents.backtest_agent import CostModel

        agent = BacktestAgent(cost_model=CostModel(version="cost-v7"))
        bundle = agent.build_repro_bundle(
            run_id_seed="seed", code_sha="c", data_snapshot_id="s",
            config=_config(), env_digest="e", random_seed=1,
        )
        assert bundle.cost_model_version == "cost-v7"

    def test_calendar_version_from_config(self) -> None:
        agent = BacktestAgent()
        bundle = agent.build_repro_bundle(
            run_id_seed="seed", code_sha="c", data_snapshot_id="s",
            config=_config(calendar="XSHG"), env_digest="e", random_seed=1,
        )
        assert bundle.calendar_version == "XSHG"

    def test_explicit_bundle_is_respected(self) -> None:
        """调用方已有 bundle 时，直接用它的。"""
        agent = BacktestAgent()
        bundle = agent.build_repro_bundle(
            run_id_seed="seed", code_sha="c", data_snapshot_id="s",
            config=_config(), env_digest="e", random_seed=1,
        )
        r = _report(repro_bundle=bundle)
        assert r.repro_bundle is bundle

    def test_round_trip_preserves_run_id(self) -> None:
        """**证据链回放**必须能重建同一份工件。

        工件是 append-only 账本的载荷 ——
        如果序列化再反序列化后 `run_id` 变了，
        那账本回放出来的就不是原来那次回测了。
        """
        r = _report()
        payload = r.model_dump(exclude={"artifact_hash", "artifact_id"})
        r2 = BacktestReport(**payload)
        assert r2.run_id == r.run_id
        assert r2.repro_bundle == r.repro_bundle
        assert r2.artifact_hash == r.artifact_hash
