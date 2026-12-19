"""Shared contiguous splits for in-memory datasets."""

from collections.abc import Sequence
from math import isclose, isfinite


def row_slice(size: int, names: Sequence[str], ratios: Sequence[float], split: str) -> slice:
    """Preserve row order and assign any rounding remainder to the last nonempty split."""
    if len(names) != len(ratios) or len(set(names)) != len(names) or split not in names:
        raise ValueError("Use distinct split names, one ratio per name, and select an existing split.")
    if any(not isfinite(r) or r < 0 for r in ratios) or not isclose(sum(ratios), 1, abs_tol=1e-4):
        raise ValueError("Split ratios must be nonnegative and sum to one.")
    last = max(i for i, ratio in enumerate(ratios) if ratio > 0)
    index = names.index(split)
    start = sum(int(size * r) for r in ratios[:index]) if index <= last else size
    end = start + int(size * ratios[index]) if index < last else size
    return slice(start, end)
