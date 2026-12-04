"""确定性哈希与 ID 工具。

对应 PRD 第 10 章（Q-2 复现即身份）：
所有"指纹"必须由**确定性算法**产生 —— 同样的输入必须得到同样的哈希，
否则复现引擎的 L1/L2/L3 一致性判定无从谈起。

设计：
- `canonical_json`：键排序 + 紧凑分隔符 + UTF-8 不转义 → 跨语言稳定的 JSON 规范化形式。
- `sha256_hex`：唯一哈希实现（不使用 md5/sha1，SHA-256 抗碰撞足够且合规）。
- `stable_id`：由内容派生 ID（幂等：同输入 → 同 ID，符合 PRD 5.0 幂等契约）。
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any

__all__ = [
    "canonical_json",
    "sha256_hex",
    "hash_obj",
    "stable_id",
    "new_id",
    "utc_now",
]


def _default(obj: Any) -> Any:
    """把非原生类型转成可确定性序列化的形式。"""
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, Decimal):
        return format(obj, "f")
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=repr)
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    raise TypeError(f"不可确定性序列化的类型: {type(obj)!r}")


def canonical_json(payload: Any) -> str:
    """生成规范化 JSON 字符串（键排序、紧凑、无多余空白）。

    这是全系统哈希的**唯一**输入格式。任何绕过它直接 ``json.dumps`` 的地方
    都可能造成哈希漂移 —— 因此哈希函数内部强制走这条路径。
    """
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_default,
    )


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_obj(payload: Any) -> str:
    """对任意可 JSON 化对象求 SHA-256 十六进制摘要。"""
    return sha256_hex(canonical_json(payload))


def stable_id(prefix: str, payload: Any, length: int = 16) -> str:
    """由内容派生的稳定 ID。

    幂等性：相同 payload 永远得到相同 ID —— 用于
    "同一 task_id 重复执行返回同一 artifact_id"（PRD 5.0 幂等契约）。
    """
    digest = hash_obj(payload)
    return f"{prefix}-{digest[:length]}"


def new_id(prefix: str) -> str:
    """随机 ID（用于事件、审计记录等非幂等实体）。"""
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


def utc_now() -> datetime:
    """当前 UTC 时间（带 tzinfo）。"""
    return datetime.now(tz=utc_tz())


def utc_tz():
    from datetime import timezone

    return timezone.utc
