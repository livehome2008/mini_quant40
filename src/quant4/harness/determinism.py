"""非确定性声明与确定性基线（PRD 10.4）。

PRD 10.4 的处理原则一句话：

    **不假装确定，显式声明容差。**

    | 环节 | 处理 |
    |---|---|
    | GPU 训练/推理 | 声明 ``nondeterministic=true`` + 容差区间（如指标差异 ≤ 0.5%）；**上线要求用确定性配置重跑一次作为基准** |
    | 并行回测分片 | 分片边界固定（按日期切，不按任务队列切）；合并顺序确定 |
    | 浮点累加 | 关键指标用 ``Decimal`` 或 Kahan 求和 |
    | 第三方库 | 锁版本 + 记录 hash |

验收口径两条：

1. L2 一致率 100%（在容差内）；
2. **``nondeterministic`` 标注率 100%** —— 不能有"悄悄不确定"的环节。

第 2 条是最容易被糊弄过去的：只要**没人声明**，系统就默认是确定的，
于是"GPU 浮点归约顺序不同"这种真实存在的非确定性就永远不会被发现。
所以本模块做两件事：

1. **登记制**：每个可能非确定性的执行环节都要**显式登记**，
   未登记的环节默认按"确定性"处理，但审计时能查出哪些环节没登记；
2. **上线闸门**：声明了非确定性的策略，**必须先跑一次确定性基线**，
   否则不允许上线（PRD 10.4 "上线要求用确定性配置重跑一次作为基准"）。

三条不可让步的规则：

- **声明了 ``nondeterministic=true`` 却没给容差** → 直接拒绝（不允许"无限容差"）；
- **声明了容差却没给非确定性来源** → 直接拒绝（不允许"我不确定"）；
- **上线前没有确定性基线** → 直接拒绝（不允许"先上线再补"）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Sequence

from ..common.hashing import new_id, utc_now
from ..errors import ReasonCode, ValidationError

__all__ = [
    "NondeterminismKind",
    "NondeterminismDeclaration",
    "DeterminismRegistry",
    "DeterministicBaseline",
    "BaselineGate",
]


class NondeterminismKind(str, Enum):
    """非确定性来源分类（PRD 10.4 的四类环节）。"""

    #: GPU 浮点归约顺序
    GPU_FLOAT_REDUCTION = "gpu_float_reduction"
    #: 多线程调度
    MULTITHREAD_SCHEDULING = "multithread_scheduling"
    #: 第三方库的哈希遍历顺序
    THIRD_PARTY_HASH_ORDER = "third_party_hash_order"
    #: 分片边界不确定
    SHARD_BOUNDARY = "shard_boundary"
    #: 其他（必须写明）
    OTHER = "other"


@dataclass(frozen=True)
class NondeterminismDeclaration:
    """一个环节的非确定性声明。

    **要么声明它是确定的，要么声明它不确定并给出容差与来源** ——
    没有"沉默"这个选项。
    """

    stage: str
    deterministic: bool
    kind: NondeterminismKind | None = None
    #: 容差区间（绝对值）；deterministic=True 时必须为 0
    tolerance: float = 0.0
    #: 非确定性来源说明；deterministic=False 时必填
    reason: str = ""
    #: 该环节的具体处理措施（如"分片按日期切""Kahan 求和"）
    mitigation: str = ""

    def __post_init__(self) -> None:
        if self.deterministic:
            if self.tolerance != 0.0:
                raise ValidationError(
                    "确定性环节的容差必须为 0",
                    reason_code=ReasonCode.INVALID_ARGUMENT,
                    stage=self.stage,
                )
            return
        # --- 不确定的环节：容差与来源都必须给出 ---
        if self.tolerance <= 0:
            raise ValidationError(
                f"非确定性环节 {self.stage} 必须给出正容差"
                "（不允许'无限容差'）",
                reason_code=ReasonCode.NONDETERMINISTIC_UNDECLARED,
                stage=self.stage,
            )
        if not self.reason:
            raise ValidationError(
                f"非确定性环节 {self.stage} 必须说明非确定性来源"
                "（PRD 10.4：不假装确定）",
                reason_code=ReasonCode.NONDETERMINISTIC_UNDECLARED,
                stage=self.stage,
            )
        if self.kind is None:
            raise ValidationError(
                f"非确定性环节 {self.stage} 必须归类来源",
                reason_code=ReasonCode.NONDETERMINISTIC_UNDECLARED,
                stage=self.stage,
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "deterministic": self.deterministic,
            "kind": self.kind.value if self.kind else None,
            "tolerance": self.tolerance,
            "reason": self.reason,
            "mitigation": self.mitigation,
        }


@dataclass
class DeterministicBaseline:
    """确定性基线（PRD 10.4：上线要求用确定性配置重跑一次作为基准）。"""

    baseline_id: str
    run_id: str
    #: 基线自身的非确定性声明（基线必须是确定性的）
    declaration: NondeterminismDeclaration
    created_at: str
    #: 基线的确定性配置哈希
    config_hash: str = ""
    verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_id": self.baseline_id,
            "run_id": self.run_id,
            "declaration": self.declaration.to_dict(),
            "created_at": self.created_at,
            "config_hash": self.config_hash,
            "verified": self.verified,
        }


class DeterminismRegistry:
    """确定性登记簿。

    **登记制** —— 每个执行环节都要登记自己是确定还是不确定。
    未登记的环节会被 :meth:`undeclared_stages` 列出来，
    供审计追问（PRD 10.4 验收："不能有'悄悄不确定'的环节"）。
    """

    #: 标准执行环节（PRD 10.4 提到的 + 平台自身的）
    KNOWN_STAGES: tuple[str, ...] = (
        "data_ingest",
        "factor_expression_eval",
        "backtest_simulation",
        "backtest_sharding",
        "metric_accumulation",
        "portfolio_optimization",
        "attribution",
        "llm_inference",
        "order_execution",
    )

    def __init__(self) -> None:
        self._declarations: dict[str, NondeterminismDeclaration] = {}
        self._baselines: dict[str, DeterministicBaseline] = {}

    # ------------------------------------------------------------------
    def declare(self, declaration: NondeterminismDeclaration) -> NondeterminismDeclaration:
        """登记一个环节的确定性声明。"""
        self._declarations[declaration.stage] = declaration
        return declaration

    def declare_deterministic(self, stage: str, mitigation: str = "") -> NondeterminismDeclaration:
        return self.declare(
            NondeterminismDeclaration(
                stage=stage, deterministic=True, mitigation=mitigation
            )
        )

    def declare_nondeterministic(
        self,
        stage: str,
        *,
        kind: NondeterminismKind,
        tolerance: float,
        reason: str,
        mitigation: str = "",
    ) -> NondeterminismDeclaration:
        return self.declare(
            NondeterminismDeclaration(
                stage=stage, deterministic=False, kind=kind,
                tolerance=tolerance, reason=reason, mitigation=mitigation,
            )
        )

    # ------------------------------------------------------------------
    def get(self, stage: str) -> NondeterminismDeclaration | None:
        return self._declarations.get(stage)

    @property
    def declarations(self) -> dict[str, NondeterminismDeclaration]:
        return dict(self._declarations)

    def undeclared_stages(
        self, stages: Sequence[str] | None = None
    ) -> tuple[str, ...]:
        """哪些环节**还没登记** —— 审计时必须被追问。"""
        targets = tuple(stages) if stages is not None else self.KNOWN_STAGES
        return tuple(s for s in targets if s not in self._declarations)

    def nondeterministic_stages(self) -> tuple[str, ...]:
        return tuple(
            stage for stage, d in self._declarations.items() if not d.deterministic
        )

    # ------------------------------------------------------------------
    def register_baseline(
        self,
        *,
        run_id: str,
        config_hash: str = "",
        stage: str = "backtest_simulation",
        tolerance: float = 0.0,
        reason: str = "",
    ) -> DeterministicBaseline:
        """登记一次**确定性基线**。

        基线本身必须是确定性的 —— 一个"非确定性的基线"没有任何基准意义。
        """
        declaration = NondeterminismDeclaration(
            stage=stage,
            deterministic=True,
            mitigation="确定性配置重跑（PRD 10.4 上线基准）",
        )
        baseline = DeterministicBaseline(
            baseline_id=new_id("base"),
            run_id=run_id,
            declaration=declaration,
            created_at=utc_now().isoformat(),
            config_hash=config_hash,
            verified=True,
        )
        self._baselines[run_id] = baseline
        return baseline

    def get_baseline(self, run_id: str) -> DeterministicBaseline | None:
        return self._baselines.get(run_id)

    def has_baseline(self, run_id: str) -> bool:
        return run_id in self._baselines

    # ------------------------------------------------------------------
    def coverage(self, stages: Sequence[str] | None = None) -> float:
        """标注率 —— PRD 10.4 验收要求 100%。"""
        targets = tuple(stages) if stages is not None else self.KNOWN_STAGES
        if not targets:
            return 1.0
        declared = sum(1 for s in targets if s in self._declarations)
        return declared / len(targets)

    def to_dict(self) -> dict[str, Any]:
        return {
            "declarations": {
                stage: d.to_dict() for stage, d in self._declarations.items()
            },
            "nondeterministic_stages": list(self.nondeterministic_stages()),
            "undeclared_stages": list(self.undeclared_stages()),
            "coverage": self.coverage(),
            "baselines": [b.to_dict() for b in self._baselines.values()],
        }


class BaselineGate:
    """上线闸门（PRD 10.4）。

    规则：
    1. **全部环节必须已登记** —— 标注率 100%；
    2. 声明了非确定性的策略，**必须已有确定性基线**；
    3. 基线必须已验证。
    """

    def __init__(self, registry: DeterminismRegistry) -> None:
        self._registry = registry

    def check(
        self,
        *,
        run_id: str,
        stages: Sequence[str] | None = None,
    ) -> tuple[bool, list[str]]:
        """检查是否可以上线。返回 ``(是否通过, 阻断原因列表)``。"""
        reasons: list[str] = []

        undeclared = self._registry.undeclared_stages(stages)
        if undeclared:
            reasons.append(
                f"存在未登记确定性声明的环节: {list(undeclared)}"
                "（PRD 10.4 标注率 100%）"
            )

        nondet = self._registry.nondeterministic_stages()
        if nondet:
            baseline = self._registry.get_baseline(run_id)
            if baseline is None:
                reasons.append(
                    f"非确定性环节 {list(nondet)} 缺少确定性基线"
                    "（PRD 10.4：上线要求用确定性配置重跑一次作为基准）"
                )
            elif not baseline.verified:
                reasons.append(f"确定性基线 {baseline.baseline_id} 未通过验证")

        return (not reasons), reasons
