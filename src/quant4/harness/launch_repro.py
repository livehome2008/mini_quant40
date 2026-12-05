"""上线复现级别闸门（PRD 10.2 / 10.4 · Q-2 复现即身份）。

PRD 10.2 的验收口径是一句很容易被忽略的话：

    | **L1 结果级** | 绩效指标差异 < 1e-6（相对） | 日常抽检 |
    | **L2 逐日级** | 每日收益序列逐点差异 < 1e-8 | **上线评审要求** |
    | **L3 撮合级** | 每笔成交完全一致 | 争议仲裁 / 合规举证 |

**"上线评审要求 L2" 这五个字是整个复现工程的目的。**

复现的三级标准本身实现得再漂亮，如果上线门不查它，
就变成了"我们有一套很好的复现工具，但上线时不看"。
那复现就退化成**事后举证工具**（出事时能查）而不是**事前准入工具**
（上线前能拦）—— 而 PRD 10 开篇写得很清楚：

    > "回测可复现"听起来是个技术问题，实际上是**举证问题**：
    > 当策略亏钱、投委会问"当初为什么批的"，你必须能拿出
    > "当时那份数据、那段代码、那套参数"。

举证只需要"能重跑"，准入需要"必须达到某个级别"。**后者才是硬约束。**

所以本模块把这条规则做成**可执行的判定**，而不是文档里的一句话。

## 三条不可让步的规则

1. **上线必须达到 L2** —— L1 不够。L1 只保证绩效指标一致，
   而绩效指标一致**掩盖不了路径差异**：两条完全不同的日收益序列
   可能算出同样的年化收益，但风险暴露、流动性占用、回撤形态完全不同。
   投委会批的是"这条策略"，不是"这个数字"。

2. **非确定性策略必须有已验证的确定性基线**（PRD 10.4）——
   声明了 ``nondeterministic=true`` 却拿不出确定性基线，
   等于说"我知道自己不确定，但我没搞清楚不确定在哪"。
   这时候必须拦下来，而不是给个宽容差放行。

3. **容差必须来自声明，不是来自现场** —— 宽容差只能在
   ``ReproBundle.nondeterminism_reasons`` 里显式声明，
   门禁不接受调用方临场传入一个"这次差得少一点"的容差。

## 为什么用"级别"而不是"布尔值"

如果门禁只问 ``reproducible: bool``，那么调用方会自然地填 ``True``，
因为那是最容易通过的值。

用 ``ReproLevel`` 枚举则不同：**必须指明达到哪一级**，
而 ``L2_DAILY`` 是唯一能放行的值。这个"必须具体回答"的要求
本身就是一种防滥用 —— 跟 PRD 6.3 "G6 没有临时额度通道"是同一个思路。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from ..common.enums import RejectReason
from ..errors import ReasonCode
from .determinism import BaselineGate, DeterminismRegistry
from .repro import ReproBundle, ReproComparison, ReproEngine, ReproLevel

__all__ = [
    "LaunchReproCheck",
    "LaunchReproPolicy",
    "LAUNCH_REQUIRED_REPRO_LEVEL",
]


#: 上线要求的最低复现级别（PRD 10.2：上线评审要求 L2）
LAUNCH_REQUIRED_REPRO_LEVEL = ReproLevel.L2_DAILY

#: 级别排序 —— 用于判断"是否达到要求"
_LEVEL_ORDER: dict[ReproLevel, int] = {
    ReproLevel.L1_RESULT: 1,
    ReproLevel.L2_DAILY: 2,
    ReproLevel.L3_MATCH: 3,
}


def _highest_level(levels: "frozenset[ReproLevel] | set[ReproLevel]") -> ReproLevel:
    """取已验证级别中最高的一级。

    空集返回 L1（最低级）—— 意味着"什么都没验过"。
    """
    if not levels:
        return ReproLevel.L1_RESULT
    return max(levels, key=lambda lvl: _LEVEL_ORDER.get(lvl, 0))


@dataclass
class LaunchReproCheck:
    """一次上线复现校验的结果。

    **四个检查项各自独立判定**，任意一项不通过即整体不通过
    （fail-closed，PRD 6.3）。
    """

    passed: bool
    #: 实际达到的复现级别
    achieved_level: str = ""
    #: 要求的最低级别
    required_level: str = LAUNCH_REQUIRED_REPRO_LEVEL.value
    #: 各项检查明细
    checks: dict[str, bool] = field(default_factory=dict)
    #: 阻断原因（面向人）
    gaps: list[str] = field(default_factory=list)
    #: 原因码
    reason_code: str | None = None
    #: 原始比对结果
    comparison: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "achieved_level": self.achieved_level,
            "required_level": self.required_level,
            "checks": dict(self.checks),
            "gaps": list(self.gaps),
            "reason_code": self.reason_code,
            "comparison": dict(self.comparison),
        }


class LaunchReproPolicy:
    """上线复现级别闸门（PRD 10.2 / 10.4）。

    把三件事收在一处判定：

    1. **复现级别达标** —— 至少 L2；
    2. **比对结果一致** —— 在该级别的容差内；
    3. **确定性基线** —— 声明了非确定性的，必须有已验证的基线。
    """

    def __init__(
        self,
        *,
        repro_engine: ReproEngine | None = None,
        determinism_registry: DeterminismRegistry | None = None,
        required_level: ReproLevel = LAUNCH_REQUIRED_REPRO_LEVEL,
    ) -> None:
        self._engine = repro_engine or ReproEngine()
        self._registry = determinism_registry or DeterminismRegistry()
        self._baseline_gate = BaselineGate(self._registry)
        self._required_level = required_level

    # ------------------------------------------------------------------
    @property
    def required_level(self) -> ReproLevel:
        return self._required_level

    # ------------------------------------------------------------------
    def check(
        self,
        *,
        run_id: str,
        comparison: ReproComparison,
        bundle: ReproBundle | None = None,
        stages: Sequence[str] | None = None,
    ) -> LaunchReproCheck:
        """校验是否可以进入上线评审。

        :param comparison: 已完成的复现比对结果
        :param bundle: 该次运行的复现 bundle（用于校验容差来源）
        :param stages: 需要校验确定性声明的环节（默认取登记的全集）
        """
        gaps: list[str] = []
        checks: dict[str, bool] = {}

        # --- 1. 复现级别达标 ---
        achieved = comparison.level
        reached = _LEVEL_ORDER.get(achieved, 0) >= _LEVEL_ORDER[self._required_level]
        checks["repro_level_sufficient"] = reached
        if not reached:
            gaps.append(
                f"复现级别 {achieved.value} 未达上线要求 "
                f"{self._required_level.value}"
                "（PRD 10.2：上线评审要求逐日级一致）"
            )

        # --- 2. 比对结果一致 ---
        consistent = comparison.consistent and comparison.within_tolerance
        checks["comparison_consistent"] = consistent
        if not consistent:
            gaps.append(
                f"复现比对不一致（最大差异 {comparison.max_abs_diff:.3e}，"
                f"超差项 {comparison.mismatched_items[:5]}）"
            )

        # --- 3. 容差来源必须是声明，不是现场 ---
        #    这是本模块最容易被绕过的一环：
        #    如果容差可以由调用方临时传入，就能"这次差 1e-4，宽一点放行"。
        tolerance_declared = True
        if bundle is not None and comparison.level == ReproLevel.L2_DAILY:
            if bundle.nondeterministic:
                # 声明了非确定性 → 容差必须来自声明的容差区间，
                # 而不是引擎的默认 1e-8
                tolerance_declared = bool(bundle.nondeterminism_reasons)
                if not tolerance_declared:
                    gaps.append(
                        "声明 nondeterministic=true 但未给出非确定性来源，"
                        "无法确定容差区间（PRD 10.4）"
                    )
        checks["tolerance_source_declared"] = tolerance_declared

        # --- 4. 确定性基线（PRD 10.4）---
        baseline_ok, baseline_reasons = self._baseline_gate.check(
            run_id=run_id, stages=stages
        )
        checks["deterministic_baseline"] = baseline_ok
        gaps.extend(baseline_reasons)

        passed = all(checks.values())
        return LaunchReproCheck(
            passed=passed,
            achieved_level=achieved.value,
            required_level=self._required_level.value,
            checks=checks,
            gaps=gaps,
            reason_code=(
                None if passed else ReasonCode.NOT_REPRODUCIBLE.value
            ),
            comparison=comparison.to_dict(),
        )

    # ------------------------------------------------------------------
    def check_evidence(
        self,
        *,
        run_id: str,
        levels_verified: "frozenset[ReproLevel] | set[ReproLevel]",
        max_abs_diff_by_level: dict[str, float] | None = None,
        nondeterministic: bool = False,
        nondeterminism_reasons: Sequence[str] = (),
        stages: Sequence[str] | None = None,
    ) -> LaunchReproCheck:
        """基于**取证材料**的校验（供流水线使用）。

        与 :meth:`check` 的区别：这里不接收一次具体的比对结果，
        而是接收"哪些级别已验证 + 各级别最大差异"这类取证材料 ——
        门禁自己去判断够不够，而不是接受调用方的结论。

        **这正是"取证取代自证"**（本项目已踩过一次坑：
        报告是绿的，保护力是零）。
        """
        levels = frozenset(levels_verified)
        diffs = dict(max_abs_diff_by_level or {})
        gaps: list[str] = []
        checks: dict[str, bool] = {}

        # --- 1. 复现级别达标 ---
        achieved = _highest_level(levels)
        reached = _LEVEL_ORDER.get(achieved, 0) >= _LEVEL_ORDER[self._required_level]
        checks["repro_level_sufficient"] = reached
        if not reached:
            gaps.append(
                f"缺少 {self._required_level.value} 逐日级复现结论"
                f"（已验证级别: {sorted(l.value for l in levels)}）"
            )

        # --- 2. 该级别的差异在容差内 ---
        tolerance = self._engine.DEFAULT_TOLERANCES[self._required_level]
        max_diff = diffs.get(self._required_level.value, 0.0)
        within = max_diff <= tolerance
        checks["comparison_consistent"] = within
        if not within:
            gaps.append(
                f"{self._required_level.value} 逐日级差异 {max_diff:.3e} "
                f"超过容差 {tolerance:.0e}"
            )

        # --- 3. 容差来源必须是声明 ---
        tolerance_declared = True
        if nondeterministic:
            tolerance_declared = bool(nondeterminism_reasons)
            if not tolerance_declared:
                gaps.append(
                    "声明 nondeterministic=true 但未给出非确定性来源，"
                    "无法确定容差区间（PRD 10.4）"
                )
        checks["tolerance_source_declared"] = tolerance_declared

        # --- 4. 确定性基线（PRD 10.4）---
        baseline_ok, baseline_reasons = self._baseline_gate.check(
            run_id=run_id, stages=stages
        )
        checks["deterministic_baseline"] = baseline_ok
        gaps.extend(baseline_reasons)

        passed = all(checks.values())
        return LaunchReproCheck(
            passed=passed,
            achieved_level=achieved.value,
            required_level=self._required_level.value,
            checks=checks,
            gaps=gaps,
            reason_code=(
                None if passed else ReasonCode.NOT_REPRODUCIBLE.value
            ),
            comparison={
                "levels_verified": sorted(l.value for l in levels),
                "max_abs_diff_by_level": diffs,
                "nondeterministic": nondeterministic,
            },
        )

    # ------------------------------------------------------------------
    def check_from_series(
        self,
        *,
        run_id: str,
        original_daily: Sequence[float],
        replica_daily: Sequence[float],
        bundle: ReproBundle | None = None,
        stages: Sequence[str] | None = None,
    ) -> LaunchReproCheck:
        """便捷入口 —— 直接用两条逐日收益序列做 L2 比对。

        这才是**上线评审的真实用法**：拿到原回测与独立重跑的
        逐日收益序列，判断是否一致。
        """
        comparison = self._engine.compare_daily_series(
            original_daily,
            replica_daily,
            nondeterministic=bool(bundle and bundle.nondeterministic),
        )
        return self.check(
            run_id=run_id,
            comparison=comparison,
            bundle=bundle,
            stages=stages,
        )

    # ------------------------------------------------------------------
    def assert_launchable(self, check: LaunchReproCheck) -> None:
        """不可复现 → 不得上线（PRD 10.5 / Q-2）。"""
        if not check.passed:
            raise AssertionError(
                "上线复现校验未通过：" + "；".join(check.gaps)
            )
