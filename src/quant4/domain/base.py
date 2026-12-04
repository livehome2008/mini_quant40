"""领域工件（Artifact）基类与通用模型。

对应 PRD 3.1 架构原则 3：**一切都是工件**。
没有工件 = 没有发生（PRD 3.1）。

每个工件都必须带：
- ``artifact_id``（内容派生的稳定 ID → 天然幂等）
- ``schema_version``
- ``artifact_hash``（对 payload 的确定性哈希）
- ``tenant_id``（PRD 11.2 第 4 项：tenant_id 必须进每一个工件）
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, computed_field

from ..common.enums import DataClassification
from ..common.hashing import hash_obj, stable_id

__all__ = ["Artifact", "SCHEMA_VERSION"]

SCHEMA_VERSION = "1.0"


class Artifact(BaseModel):
    """工件基类。"""

    model_config = ConfigDict(frozen=False, extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION)
    tenant_id: str = Field(min_length=1)

    # ------------------------------------------------------------------
    def _base_payload(self) -> dict[str, Any]:
        """参与哈希的规范 payload —— 排除两个派生字段，避免自引用。"""
        return self.model_dump(mode="json", exclude={"artifact_hash", "artifact_id"})

    @computed_field  # type: ignore[prop-decorator]
    @property
    def artifact_hash(self) -> str:
        """工件内容哈希（只覆盖基础字段）。"""
        return hash_obj(self._base_payload())

    @computed_field  # type: ignore[prop-decorator]
    @property
    def artifact_id(self) -> str:
        """内容派生的稳定 ID —— 同一内容重复产出得到同一 ID（幂等）。"""
        payload = {**self._base_payload(), "artifact_hash": self.artifact_hash}
        return stable_id(self.__class__.__name__.lower(), payload)

    def payload(self) -> dict[str, Any]:
        """用于落账本的规范 payload。"""
        return self._base_payload()

    def verify_integrity(self) -> bool:
        """自检：重算哈希是否一致。"""
        return self.artifact_hash == hash_obj(self._base_payload())


class DataClassificationMixin(BaseModel):
    """带密级的工件 mixin（L4 不入库）。"""

    classification: DataClassification = DataClassification.L2_INTERNAL
