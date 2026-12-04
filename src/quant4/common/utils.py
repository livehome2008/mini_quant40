"""通用工具：时间、统计、安全随机、重试。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Iterable, Sequence

__all__ = [
    "utc_now",
    "to_datetime",
    "parse_date",
    "clamp",
    "safe_div",
    "percentile",
    "CorrelationResult",
    "correlation_matrix",
    "max_abs_correlation",
    "mean",
    "stdev",
]


def utc_now() -> datetime:
    return datetime.now(tz=timezone.utc)


def to_datetime(value: str | date | datetime) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def parse_date(value: str | date | datetime) -> date:
    return to_datetime(value).date()


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator == 0 or math.isnan(denominator):
        return default
    return numerator / denominator


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def stdev(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mu = mean(values)
    var = sum((v - mu) ** 2 for v in values) / (n - 1)
    return math.sqrt(var)


def percentile(values: Sequence[float], q: float) -> float:
    """线性插值分位数（q ∈ [0,1]）。"""
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * clamp(q, 0.0, 1.0)
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return ordered[int(pos)]
    return ordered[low] * (high - pos) + ordered[high] * (pos - low)


@dataclass(frozen=True)
class CorrelationResult:
    pairs: int
    max_abs: float
    max_pair: tuple[int, int] | None
    matrix: tuple[tuple[float, ...], ...]


def correlation_matrix(series: Sequence[Sequence[float]]) -> CorrelationResult:
    """皮尔逊相关矩阵（不依赖 numpy，便于纯 python 环境与确定性验证）。"""
    n = len(series)
    if n == 0:
        return CorrelationResult(pairs=0, max_abs=0.0, max_pair=None, matrix=())
    lengths = [len(s) for s in series]
    min_len = min(lengths)
    cols = [list(s[:min_len]) for s in series]
    means = [mean(c) for c in cols]
    stds = [stdev(c) for c in cols]
    matrix: list[tuple[float, ...]] = []
    for i in range(n):
        row: list[float] = []
        for j in range(n):
            if i == j:
                row.append(1.0)
                continue
            if stds[i] == 0 or stds[j] == 0:
                row.append(0.0)
                continue
            cov = sum(
                (cols[i][k] - means[i]) * (cols[j][k] - means[j])
                for k in range(min_len)
            ) / (min_len - 1) if min_len > 1 else 0.0
            row.append(cov / (stds[i] * stds[j]))
        matrix.append(tuple(row))
    max_abs = 0.0
    max_pair: tuple[int, int] | None = None
    for i in range(n):
        for j in range(i + 1, n):
            v = abs(matrix[i][j])
            if v > max_abs:
                max_abs = v
                max_pair = (i, j)
    return CorrelationResult(
        pairs=n * (n - 1) // 2,
        max_abs=max_abs,
        max_pair=max_pair,
        matrix=tuple(matrix),
    )


def max_abs_correlation(series: Sequence[Sequence[float]]) -> float:
    return correlation_matrix(series).max_abs


def iter_chunks(items: Iterable, size: int):
    buf = []
    for item in items:
        buf.append(item)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf
