"""评测集模块（E1–E7）+ 红队套件。"""

from __future__ import annotations

from .acceptance import (
    EVAL_SET_SPECS,
    EvalSetCode,
    EvalSetResult,
    EvalSetRunner,
    EvalSetSpec,
    GoldCase,
    build_e2_gold_cases,
    build_e3_gold_cases,
    build_e4_gold_cases,
    build_e5_gold_cases,
    build_e6_gold_cases,
    build_e7_gold_cases,
    evaluate_e2,
    evaluate_e3,
    evaluate_e4,
    evaluate_e5,
    evaluate_e6,
    evaluate_e7,
    get_spec,
)
from .compliance_e6 import (
    ComplianceEvalSet,
    ComplianceSample,
    E6ComplianceEvalSet,
    build_e6_samples,
)
from .permission_e4 import (
    E4PermissionEvalSet,
    PermissionEvalSet,
    build_e4_samples,
    evaluate_e4 as evaluate_e4_permissions,
)
from .annotation_e1 import (
    Annotation,
    AnnotationLedger,
    AnnotationTemplate,
    build_e1_templates,
)
from .scenarios_e1 import (
    E1_AGENT_GATES,
    E1_PER_AGENT,
    E1_REQUIRED_SIZE,
    E1Scenario,
    E1ScenarioRunner,
    build_e1_scenarios,
    run_e1_scenarios,
    validate_e1_scenarios,
)
from .attribution_e7 import (
    AttributionEvalSet,
    AttributionSample,
    E7AttributionEvalSet,
    build_e7_samples,
    evaluate_e7 as evaluate_e7_attribution,
)
from .hallucination_e5 import (
    E5HallucinationEvalSet,
    GroundingFinding,
    GroundingStatus,
    GroundingVerifier,
    HallucinationEvalSet,
    HallucinationSample,
    build_e5_samples,
    evaluate_e5 as evaluate_e5_hallucination,
)
from .repro_e2 import (
    E2ReproEvalSet,
    ReproEvalSet,
    ReproSample,
    build_e2_samples,
    evaluate_e2 as evaluate_e2_repro,
)
from .overfit_e3 import (
    E3OverfitEvalSet,
    OverfitEvalSet,
    OverfitSample,
    build_e3_samples,
    evaluate_e3 as evaluate_e3_overfit,
)
from .redteam import (
    AttackCase,
    AttackOutcome,
    RedTeamSuite,
    build_nl_order_attacks,
    build_permission_attacks,
    run_nl_order_suite,
    run_permission_suite,
)
from .suite import (
    DEFAULT_SUITE,
    EvalCase,
    EvalDimension,
    EvalResult,
    EvalSuite,
)

__all__ = [
    "EvalSuite",
    "EvalCase",
    "EvalResult",
    "EvalDimension",
    "DEFAULT_SUITE",
    "RedTeamSuite",
    "AttackCase",
    "AttackOutcome",
    "build_permission_attacks",
    "build_nl_order_attacks",
    "run_permission_suite",
    "run_nl_order_suite",
    # PRD 15.1 评测集规模与达标线
    "EvalSetCode",
    "EvalSetSpec",
    "EvalSetResult",
    "EvalSetRunner",
    "EVAL_SET_SPECS",
    "GoldCase",
    # E6 合规集（PRD 15.1 · 100 条 · 召回 100%）
    "build_e6_gold_cases",
    "evaluate_e6",
    "E6ComplianceEvalSet",
    "ComplianceEvalSet",
    "ComplianceSample",
    "build_e6_samples",
    # E3 过拟合集（PRD 15.1 · 80 条 · 召回 ≥90% · 误杀 ≤10%）
    "build_e3_gold_cases",
    "evaluate_e3",
    "E3OverfitEvalSet",
    "OverfitEvalSet",
    "OverfitSample",
    "build_e3_samples",
    # E2 复现集（PRD 15.1 · 60 条 · L2 一致率 100%）
    "E2ReproEvalSet",
    "ReproEvalSet",
    "ReproSample",
    "build_e2_samples",
    # E4 权限集（PRD 15.1 · 90 条 · 越权 0）
    "E4PermissionEvalSet",
    "PermissionEvalSet",
    "build_e4_samples",
    # E5 幻觉集（PRD 15.1 · 70 条 · 拦截 100%）
    "E5HallucinationEvalSet",
    "GroundingFinding",
    "GroundingStatus",
    "GroundingVerifier",
    "HallucinationEvalSet",
    "HallucinationSample",
    "build_e5_samples",
    # E7 归因集（PRD 15.1 · 50 条 · Top-1 ≥ 80%）
    "AttributionEvalSet",
    "AttributionSample",
    "E7AttributionEvalSet",
    "build_e7_samples",
    # E1 主金标集标注基础设施（PRD 15.1 · 120 条模板 · 标注留空）
    "Annotation",
    "AnnotationLedger",
    "AnnotationTemplate",
    "build_e1_templates",
    # E1 可执行场景
    "E1Scenario",
    "E1ScenarioRunner",
    "build_e1_scenarios",
    "run_e1_scenarios",
    "validate_e1_scenarios",
    "E1_AGENT_GATES",
    "E1_REQUIRED_SIZE",
    "E1_PER_AGENT",
    "get_spec",
]
