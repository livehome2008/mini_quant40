"""枚举与领域常量：四域、权限动作、自治等级、门禁代码、生命周期状态。"""

from __future__ import annotations

from enum import Enum

__all__ = [
    "Domain",
    "Action",
    "AutonomyLevel",
    "GateCode",
    "LifecycleState",
    "Verdict",
    "RejectReason",
    "DataClassification",
    "Role",
]


class Domain(str, Enum):
    """四域隔离模型（PRD 9.1）。

    D1 研究 / D2 仿真 / D3 预发 / D4 生产。
    隔离矩阵在 `quant4.harness.permission` 中以**部署级**常量表达。
    """

    RESEARCH = "research"
    SIM = "sim"
    PAPER = "paper"
    PROD = "prod"


class Action(str, Enum):
    """能力令牌的动作集合（PRD 6.7 / 9.4）。

    注意：A3 回测 Agent 的令牌里**根本不存在** ``SUBMIT_ORDER``，
    这不是"有但不许"，而是"不存在"（PRD 9.4）。
    """

    READ_DATA = "read_data"
    WRITE_ARTIFACT = "write_artifact"
    COMPUTE = "compute"
    SUBMIT_ORDER = "submit_order"


class AutonomyLevel(str, Enum):
    """自治分级 L0–L3（PRD 2.3）。"""

    L0_ADVICE = "L0"       # 只输出建议
    L1_DRAFT = "L1"        # 结构化草稿，需人签署
    L2_CONTROLLED = "L2"   # 沙箱自动执行
    L3_AUTONOMOUS = "L3"   # 本系统不启用

    @property
    def rank(self) -> int:
        return int(self.value[1])


class GateCode(str, Enum):
    """门禁代码 G0–G8（PRD 6.3）。"""

    G0_HYPOTHESIS = "G0"
    G1_DATA = "G1"
    G2_BACKTEST = "G2"
    G3_OVERFIT = "G3"
    G4_ATTRIBUTION = "G4"
    G5_COMPLIANCE = "G5"
    G6_LAUNCH = "G6"
    G7_GRAY = "G7"
    G8_CHANGE = "G8"


class LifecycleState(str, Enum):
    """策略生命周期状态机（PRD 7.4）。

    硬规则：
    1. 不可跳跃（``Draft -> Live`` 不存在路径）；
    2. ``Watch -> Live`` 必须人工确认（Agent 无权恢复，Q-8）；
    3. ``Rejected`` / ``Retired`` 不可删除。
    """

    DRAFT = "Draft"
    HYPOTHESIS_PENDING = "HypothesisPending"
    HYPOTHESIS_LOCKED = "HypothesisLocked"
    BACKTESTING = "Backtesting"
    VALIDATED = "Validated"
    ATTRIBUTION_PENDING = "AttributionPending"
    COMPLIANCE_PENDING = "CompliancePending"
    APPROVED = "Approved"
    PAPER = "Paper"
    LIVE = "Live"
    WATCH = "Watch"
    FROZEN = "Frozen"
    REJECTED = "Rejected"
    RETIRED = "Retired"


class Verdict(str, Enum):
    PASS = "PASS"
    REJECT = "REJECT"
    GREY = "GREY"      # 灰区：可上诉，但强制降额上线（PRD 8.5）
    BLOCKED = "BLOCKED"


class RejectReason(str, Enum):
    """驳回理由分类（PRD 6.9：驳回必须选理由分类 + 自由文本）。

    这些分类构成"驳回理由库"的 schema，是护城河之一（PRD 1.5.4）。
    """

    ECONOMIC_LOGIC_INVALID = "economic_logic_invalid"
    OVERFITTING = "overfitting"
    INSUFFICIENT_CAPACITY = "insufficient_capacity"
    COMPLIANCE_RISK = "compliance_risk"
    DATA_PROBLEM = "data_problem"
    OTHER = "other"


class DataClassification(str, Enum):
    """数据分级（PRD 14.4）。"""

    L1_PUBLIC = "L1"
    L2_INTERNAL = "L2"
    L3_CONFIDENTIAL = "L3"
    L4_TOP_SECRET = "L4"   # 不入库


class Role(str, Enum):
    """人类角色（PRD 2.1）。"""

    RESEARCHER = "R1"
    RESEARCH_DIRECTOR = "R2"
    RISK_MANAGER = "R3"
    COMPLIANCE_OFFICER = "R4"
    INVESTMENT_COMMITTEE = "R5"
    TRADING_SUPERVISOR = "R6"
