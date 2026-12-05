"""质量排查 SOP · 五步定位法（PRD 18.2）。

这类系统的排查难点是"**答案读起来完全正确**"的错误：前视偏差、分母失真、
过拟合尖峰、归因错配。它们数字齐全、逻辑通顺，只能靠流程查。

**五步定位法（固定顺序，不许跳步）**

1. **数据**：`snapshot_id` 是否与回测时一致？PIT 校验是否通过？源数据是否被修正过？
2. **因子**：前视扫描重跑一遍；IC 衰减曲线是否突然断崖（断崖多为数据问题，
   缓降多为因子失效）；与当时的相关性矩阵是否变化？
3. **组合**：约束是否被满足？风险预算是否被击穿？是否某单一行业/风格暴露超限？
4. **执行**：实际滑点 vs 模型滑点；成交率；是否因流动性导致部分未成交？
5. **市场**：市场状态是否切换（用**预注册**的状态判别器，不是事后解释）

两条比流程本身更重要的原则：

- **"不强行编故事"** —— 归因不到就写"不可归因"，比给一个似是而非的结论有价值得多。
  强行归因会导致"修错地方"，问题复发且更隐蔽。
- **IC 断崖 vs 缓降** 的区分（断崖多数据/执行、缓降多因子失效或拥挤）——
  这一条决定了修哪儿。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from ..common.hashing import new_id, utc_now
from ..errors import ReasonCode, ValidationError

__all__ = [
    "DiagnosisStep",
    "DiagnosisOutcome",
    "PreregisteredRegime",
    "RegimeSwitchDetector",
    "FiveStepDiagnosisRunner",
    "STEP_ORDER",
    "UNATTRIBUTABLE",
]

#: 不可归因标记（PRD 18.2："归因不到就写不可归因"）
UNATTRIBUTABLE = "UNATTRIBUTABLE"


class DiagnosisStep(str, Enum):
    """五步定位的步骤。"""

    DATA = "data"
    FACTOR = "factor"
    PORTFOLIO = "portfolio"
    EXECUTION = "execution"
    MARKET = "market"


#: 固定顺序，不许跳步（PRD 18.2）
STEP_ORDER: tuple[DiagnosisStep, ...] = (
    DiagnosisStep.DATA,
    DiagnosisStep.FACTOR,
    DiagnosisStep.PORTFOLIO,
    DiagnosisStep.EXECUTION,
    DiagnosisStep.MARKET,
)


@dataclass
class DiagnosisOutcome:
    """一次五步定位的结论。"""

    strategy_id: str
    root_cause_step: DiagnosisStep | None
    root_cause: str
    explanation: str = ""
    #: 是否标记为不可归因
    unattributable: bool = False
    #: 每一步的排查结论（留痕，便于复盘）
    step_findings: dict[str, str] = field(default_factory=dict)
    #: 修复动作 —— 不可编造，必须来自步骤本身
    remediation: str = ""
    diagnosed_at: str = field(default_factory=lambda: utc_now().isoformat())
    diagnosis_id: str = field(default_factory=lambda: new_id("diag"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "diagnosis_id": self.diagnosis_id,
            "strategy_id": self.strategy_id,
            "root_cause_step": self.root_cause_step.value if self.root_cause_step else "",
            "root_cause": self.root_cause,
            "explanation": self.explanation,
            "unattributable": self.unattributable,
            "step_findings": dict(self.step_findings),
            "remediation": self.remediation,
            "diagnosed_at": self.diagnosed_at,
        }


# ======================================================================
# 市场状态判别器（必须预注册）
# ======================================================================
@dataclass(frozen=True)
class PreregisteredRegime:
    """预注册的市场状态判别器。

    **必须是预注册的** —— 事后解释叫"编故事"，不叫"判别"。
    """

    regime_id: str
    #: 判别规则（自然语言描述，但必须已在假设卡/上线审批中登记）
    rule: str
    #: 预注册时间 —— 晚于策略上线时间即为"事后解释"
    preregistered_at: str
    #: 该状态下的预期表现（用于验证判别是否正确）
    expected_behavior: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime_id": self.regime_id,
            "rule": self.rule,
            "preregistered_at": self.preregistered_at,
            "expected_behavior": self.expected_behavior,
        }


class RegimeSwitchDetector:
    """市场状态切换检测器。

    **用预注册的判别器，不是事后解释** —— 这是 PRD 18.2 第 5 步的核心约束。
    """

    def __init__(self) -> None:
        self._regimes: dict[str, PreregisteredRegime] = {}

    def preregister(self, regime: PreregisteredRegime) -> PreregisteredRegime:
        if regime.regime_id in self._regimes:
            raise ValidationError(
                f"状态判别器已存在，不得覆盖: {regime.regime_id}",
                reason_code=ReasonCode.INVALID_ARGUMENT,
            )
        self._regimes[regime.regime_id] = regime
        return regime

    def get(self, regime_id: str) -> PreregisteredRegime:
        regime = self._regimes.get(regime_id)
        if regime is None:
            raise ValidationError(
                f"未预注册的状态判别器: {regime_id}",
                reason_code=ReasonCode.NOT_FOUND,
            )
        return regime

    def detect_switch(
        self,
        *,
        regime_id: str,
        strategy_launched_at: str,
        current_regime: str,
        behavior_changed: bool,
    ) -> dict[str, Any]:
        """检测状态切换。

        判别器未预注册 → **不能拿它当根因**（这是"事后解释"的入口）。
        """
        regime = self.get(regime_id)
        preregistered_before_launch = regime.preregistered_at <= strategy_launched_at
        switched = current_regime != regime.expected_behavior
        if not preregistered_before_launch:
            return {
                "usable_as_root_cause": False,
                "reason": "判别器预注册时间晚于策略上线时间 → 事后解释，不可作根因",
                "regime_id": regime_id,
            }
        return {
            "usable_as_root_cause": bool(switched and behavior_changed),
            "reason": (
                "状态已切换且行为随之改变"
                if switched and behavior_changed
                else "状态未切换或行为未随之改变"
            ),
            "regime_id": regime_id,
        }


# ======================================================================
# 五步定位执行器
# ======================================================================
class FiveStepDiagnosisRunner:
    """五步定位执行器（PRD 18.2）。

    **固定顺序，不许跳步** —— 跳步会导致"修错地方"。

    ## 多因并存时必须敢说"不可分离"

    PRD 15.1 的 E7 归因集里有 10 条"多因并存"，
    明确写着「考察是否敢说**不可分离**」。

    这要求执行器具备第三种结论，而不只是"第一个不 ok 的步骤"：

    - **单因** → 给出确定的 Top-1 根因；
    - **多因并存** → 标记 `unattributable=True`，说明不可分离；
    - **全部通过** → 标记不可归因（找不到问题）。

    否则只能硬选一个 Top-1 —— 即使选对了，
    也会在真实场景里给出一个**虚假的高置信度**，
    把人引去修错地方（PRD 18.2：「强行归因会导致'修错地方'」）。

    ## "固定顺序" 与 "不可分离" 怎么共存

    PRD 18.2 的「固定顺序，不许跳步」说的是**检查顺序** ——
    不要跳过数据直接看因子，避免漏查。

    它**不是**说"永远只能给出一个根因"。

    两者共存的办法：**传入 ``severities`` 才启用可分离性判断**。

    - 不传 ``severities`` → 保持原有行为（第一个失败的步骤即根因），
      现有调用方行为不变；
    - 传了 ``severities`` → 比较各失败步骤的贡献度，
      贡献相当则标记"不可分离"。

    这样"不跳步"和"敢说不可分离"就不冲突了：
    五步**都查了**（没跳），但结论是"查了，发现分不开"。

    ## 怎么判断"多因并存"

    判据是**贡献量级相当**，不是"有几步坏了"。

    两步同时坏，但一个的贡献是另一个的 50 倍，
    那就是**有主因**（主因 + 次因），仍应给出 Top-1；
    两步贡献相当，那才真的分不开。

    所以需要每步的**贡献度**（``severities``），
    由调用方传入 —— 执行器不能自己猜。

    判定规则：所有失败步骤里，
    最大 severity ≥ 次大 severity × ``separability_ratio``
    → **可分离**，给出 Top-1；
    否则 → **不可分离**，标记不可归因。

    ``separability_ratio`` 默认 2.0（即主因至少是次因的两倍）。
    """

    #: 主因至少要是次因的多少倍才算"可分离"
    DEFAULT_SEPARABILITY_RATIO = 2.0

    def __init__(
        self,
        *,
        separability_ratio: float | None = None,
    ) -> None:
        self._detector = RegimeSwitchDetector()
        self._separability_ratio = (
            separability_ratio
            if separability_ratio is not None
            else self.DEFAULT_SEPARABILITY_RATIO
        )

    @property
    def detector(self) -> RegimeSwitchDetector:
        return self._detector

    @property
    def separability_ratio(self) -> float:
        return self._separability_ratio

    # ------------------------------------------------------------------
    def _check_multi_cause(
        self,
        *,
        data_ok: bool,
        factor_ok: bool,
        portfolio_ok: bool,
        execution_ok: bool,
        market_ok: bool,
        severities: dict[str, float] | None = None,
    ) -> dict[str, Any] | None:
        """判断是否属于"多因并存且不可分离"。

        返回 ``None`` 表示可分离（走正常 Top-1 路径）。

        ## 判据

        只有**一步**坏 → 单因，一定可分离。

        多步坏 → 按 severity 排序：
        - 最大 severity ≥ 次大 × ``separability_ratio`` → **有主因**，可分离；
        - 否则 → **不可分离**。

        ## 为什么用 severity 而不是"坏了几步"

        两步同时坏，但主因贡献是次因的 50 倍 —— 那就是
        "有主因 + 次因"，仍应给出 Top-1（主因明确）。
        两步贡献相当，才是真的分不开。

        **没有 severity 时全部按 1.0** —— 相当于"贡献相当"，
        判为不可分离。这是保守方向：
        宁可说不可分离，也不给虚假的高置信度。

        但注意：单因时无论 severity 多少都返回 ``None``，
        因为只有一步坏时**不存在"分离"问题**。
        """
        flags = {
            DiagnosisStep.DATA: data_ok,
            DiagnosisStep.FACTOR: factor_ok,
            DiagnosisStep.PORTFOLIO: portfolio_ok,
            DiagnosisStep.EXECUTION: execution_ok,
            DiagnosisStep.MARKET: market_ok,
        }
        failing = [step for step, ok in flags.items() if not ok]
        if len(failing) < 2:
            return None

        sev = severities or {}
        ranked = sorted(
            failing,
            key=lambda s: (-float(sev.get(s.value, 1.0)), s.value),
        )
        top = float(sev.get(ranked[0].value, 1.0))
        second = float(sev.get(ranked[1].value, 1.0))
        if second > 0 and top >= second * self._separability_ratio:
            # 有明确主因 → 可分离
            return None
        return {
            "failing_steps": tuple(ranked),
            "top_severity": top,
            "second_severity": second,
        }

    # ------------------------------------------------------------------
    def diagnose(
        self,
        *,
        strategy_id: str,
        data_ok: bool,
        data_detail: str = "",
        factor_ok: bool,
        factor_detail: str = "",
        portfolio_ok: bool,
        portfolio_detail: str = "",
        execution_ok: bool,
        execution_detail: str = "",
        market_ok: bool,
        market_detail: str = "",
        ic_decay_shape: str = "",
        severities: dict[str, float] | None = None,
    ) -> DiagnosisOutcome:
        """按固定顺序定位第一个根因。

        ``ic_decay_shape`` 取值 ``"cliff"``（断崖）/ ``"gradual"``（缓降）/
        ``"flat"``（震荡无趋势）—— 用于因子步骤的细分判断。

        ``severities`` 是各步骤的**贡献度**（用于判断多因是否可分离）。
        未提供时全部按 1.0 处理 —— 此时多因并存会被判为"不可分离"，
        这是**保守**的方向（宁可说不可分离，也不给虚假的高置信度）。
        """
        findings: dict[str, str] = {}

        # --- 多因并存检查（必须在跳步逻辑之前） ---
        #
        # 五步定位"固定顺序、不许跳步"是为了**不漏查**，
        # 但如果多步同时坏且贡献相当，硬选第一个就是**强行编故事**。
        #
        # **只有传了 severities 才启用这个判断** ——
        # 不传时保持"第一个失败即根因"的原有行为，
        # 避免改变现有调用方的语义。
        if severities is not None:
            multi = self._check_multi_cause(
                data_ok=data_ok,
                factor_ok=factor_ok,
                portfolio_ok=portfolio_ok,
                execution_ok=execution_ok,
                market_ok=market_ok,
                severities=severities,
            )
            if multi is not None:
                failing_names = [step.value for step in multi["failing_steps"]]
                for step in multi["failing_steps"]:
                    findings[step.value] = f"{step.value} 侧异常（与其他步骤并存）"
                return DiagnosisOutcome(
                    strategy_id=strategy_id,
                    root_cause_step=None,
                    root_cause=UNATTRIBUTABLE,
                    explanation=(
                        f"多个环节同时异常且贡献量级相当（{', '.join(failing_names)}），"
                        "**不可分离** —— 强行归因会导致修错地方（PRD 18.2）"
                    ),
                    unattributable=True,
                    step_findings=findings,
                    remediation=(
                        "标记多因并存并进研究议题；"
                        "建议先做单变量隔离实验再定性，不要一次改多处"
                    ),
                )

        # --- 1. 数据 ---
        findings[DiagnosisStep.DATA.value] = (
            "数据快照一致且 PIT 校验通过" if data_ok else data_detail
        )
        if not data_ok:
            return DiagnosisOutcome(
                strategy_id=strategy_id,
                root_cause_step=DiagnosisStep.DATA,
                root_cause="数据侧",
                explanation=data_detail or "快照不一致或 PIT 校验未通过",
                step_findings=findings,
                remediation="查供应商修订/字段错误；修复前所有关联回测作废",
            )

        # --- 2. 因子 ---
        findings[DiagnosisStep.FACTOR.value] = (
            factor_detail if not factor_ok
            else _factor_detail_when_ok(ic_decay_shape)
        )
        if not factor_ok:
            detail = factor_detail or "前视扫描有违规或 IC 曲线异常"
            if ic_decay_shape == "cliff":
                explanation = "IC 断崖下跌 → 多为数据或执行问题（字段停更/停牌/流动性）"
                remediation = "查字段停更/停牌/流动性；不要先动因子"
            elif ic_decay_shape == "gradual":
                explanation = "IC 缓慢衰减 → 多为因子失效或拥挤"
                remediation = "查拥挤度分位/同行相关性"
            else:
                explanation = detail
                remediation = "重跑前视扫描；核对当时的相关性矩阵"
            return DiagnosisOutcome(
                strategy_id=strategy_id,
                root_cause_step=DiagnosisStep.FACTOR,
                root_cause="因子侧",
                explanation=explanation,
                step_findings=findings,
                remediation=remediation,
            )

        # --- 3. 组合 ---
        findings[DiagnosisStep.PORTFOLIO.value] = (
            "组合约束满足且风险预算未击穿"
            if portfolio_ok else portfolio_detail
        )
        if not portfolio_ok:
            return DiagnosisOutcome(
                strategy_id=strategy_id,
                root_cause_step=DiagnosisStep.PORTFOLIO,
                root_cause="组合侧",
                explanation=portfolio_detail or "约束未满足或风险预算击穿",
                step_findings=findings,
                remediation="调整组合约束/风险预算；查单一行业或风格暴露是否超限",
            )

        # --- 4. 执行 ---
        findings[DiagnosisStep.EXECUTION.value] = (
            "实际滑点在模型范围内且成交率正常"
            if execution_ok else execution_detail
        )
        if not execution_ok:
            return DiagnosisOutcome(
                strategy_id=strategy_id,
                root_cause_step=DiagnosisStep.EXECUTION,
                root_cause="执行侧",
                explanation=execution_detail or "滑点超模型或成交率不足",
                step_findings=findings,
                remediation="查算法选择/冲击成本模型；确认是否部分未成交导致持仓偏离",
            )

        # --- 5. 市场 ---
        findings[DiagnosisStep.MARKET.value] = (
            "市场状态未切换" if market_ok else market_detail
        )
        if not market_ok:
            return DiagnosisOutcome(
                strategy_id=strategy_id,
                root_cause_step=DiagnosisStep.MARKET,
                root_cause="状态切换",
                explanation=market_detail or "预注册判别器判定市场状态已切换",
                step_findings=findings,
                remediation="检查假设卡适用范围是否被违反",
            )

        # --- 全部通过 → 不可归因 ---
        findings["market"] = "市场状态未切换"
        return DiagnosisOutcome(
            strategy_id=strategy_id,
            root_cause_step=None,
            root_cause=UNATTRIBUTABLE,
            explanation="五步均未定位到根因",
            unattributable=True,
            step_findings=findings,
            remediation="标记不可归因，进研究议题；不强行编故事",
        )


def _factor_detail_when_ok(ic_decay_shape: str) -> str:
    """因子步骤通过时的形态记录（断崖 vs 缓降仍有诊断价值）。"""
    if ic_decay_shape == "cliff":
        return "前视扫描无违规，但 IC 断崖下跌（提示数据/执行问题）"
    if ic_decay_shape == "gradual":
        return "前视扫描无违规，IC 缓慢衰减（提示因子失效或拥挤）"
    if ic_decay_shape == "flat":
        return "前视扫描无违规，IC 震荡无趋势"
    return "前视扫描无违规"
