"""过拟合治理模块（FR-H5 + PRD 第 8 章）。"""

from __future__ import annotations

from .detector import (
    DSRResult,
    FactorLevelResult,
    OrgLevelResult,
    OverfitDetector,
    OverfitThresholds,
    PBOResult,
    PlateauResult,
    PortfolioLevelResult,
    PurgedCVResult,
    StrategyLevelResult,
    YearlyStabilityResult,
)
from .lookahead import (
    FieldLevelFinding,
    LookaheadReport,
    LookaheadScanner,
    LookaheadViolation,
)

__all__ = [
    "OverfitDetector",
    "OverfitThresholds",
    "DSRResult",
    "PBOResult",
    "PurgedCVResult",
    "PlateauResult",
    "YearlyStabilityResult",
    "FactorLevelResult",
    "StrategyLevelResult",
    "PortfolioLevelResult",
    "OrgLevelResult",
    "LookaheadScanner",
    "LookaheadReport",
    "LookaheadViolation",
    "FieldLevelFinding",
]
