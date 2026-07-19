"""Generic fail-loud validation helpers.

Small, reusable precondition checks for the data, feature, and evaluation
layers. Per the project's engineering rules: missing data or credentials
must fail loudly and clearly - never silently mocked, fabricated, or
forward-filled to "make it work."
"""

from __future__ import annotations

import numbers
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd

T = TypeVar("T")


class ValidationError(ValueError):
    """Raised when a validation check fails."""


def require(condition: bool, message: str) -> None:
    """Raise :class:`ValidationError` with ``message`` unless ``condition`` is true.

    ``condition`` must be a plain bool; reduce array-likes first
    (e.g. ``bool(mask.all())``).
    """
    if not condition:
        raise ValidationError(message)


def require_not_none(value: T | None, name: str = "value") -> T:
    """Return ``value`` if it is not None, else raise."""
    if value is None:
        raise ValidationError(f"{name} must not be None")
    return value


def require_type(value: Any, expected: type | tuple[type, ...], name: str = "value") -> Any:
    """Return ``value`` if it is an instance of ``expected``, else raise."""
    if not isinstance(value, expected):
        expected_names = (
            expected.__name__
            if isinstance(expected, type)
            else " | ".join(t.__name__ for t in expected)
        )
        raise ValidationError(f"{name} must be {expected_names}, got {type(value).__name__}")
    return value


def require_in_range(
    value: float,
    minimum: float | None = None,
    maximum: float | None = None,
    name: str = "value",
) -> float:
    """Return ``value`` if minimum <= value <= maximum (inclusive bounds, each optional).

    Non-numeric values (None, pandas NA, bool, strings) and NaN fail loudly
    even when both bounds are omitted - a missing value must never pass a
    validation check.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValidationError(f"{name} must be a real number, got {value!r}")
    if value != value:  # NaN never satisfies a range check
        raise ValidationError(f"{name} must not be NaN")
    if minimum is not None and value < minimum:
        raise ValidationError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValidationError(f"{name} must be <= {maximum}, got {value}")
    return value


def require_env(name: str, hint: str | None = None) -> str:
    """Return the value of environment variable ``name``, failing loudly if unset/empty.

    Use for API credentials (e.g. ``FRED_API_KEY``): fetch code must never
    silently fall back to mock data when credentials are missing.
    """
    value = os.environ.get(name, "")
    if value == "":
        message = f"Required environment variable {name!r} is not set (or is empty)."
        if hint:
            message = f"{message} {hint}"
        raise ValidationError(message)
    return value


def require_file_exists(path: str | Path, name: str = "path") -> Path:
    """Return ``path`` as a :class:`~pathlib.Path` if it points to an existing file."""
    resolved = Path(path)
    if not resolved.is_file():
        raise ValidationError(f"{name} does not exist or is not a file: {resolved}")
    return resolved


def _as_column_list(columns: Iterable[str], name: str) -> list[str]:
    """Materialize ``columns`` as a list, rejecting a bare string.

    A single string would silently iterate per-character and check columns
    'a', 'b', ... instead of column 'ab'.
    """
    if isinstance(columns, str):
        raise ValidationError(
            f"columns for {name} must be an iterable of column names, "
            f"not the single string {columns!r}; wrap it in a list"
        )
    return list(columns)


def require_columns(
    frame: pd.DataFrame, columns: Iterable[str], name: str = "frame"
) -> pd.DataFrame:
    """Return ``frame`` if it contains every column in ``columns``."""
    require_type(frame, pd.DataFrame, name)
    missing = [column for column in _as_column_list(columns, name) if column not in frame.columns]
    if missing:
        raise ValidationError(f"{name} is missing required columns {missing}")
    return frame


def require_no_nulls(
    frame: pd.DataFrame, columns: Iterable[str] | None = None, name: str = "frame"
) -> pd.DataFrame:
    """Return ``frame`` if the given columns (default: all) contain no nulls."""
    checked = _as_column_list(columns, name) if columns is not None else list(frame.columns)
    require_columns(frame, checked, name)
    null_counts = frame[checked].isna().sum()
    offending = {column: int(count) for column, count in null_counts.items() if count > 0}
    if offending:
        raise ValidationError(f"{name} has null values (column -> count): {offending}")
    return frame


def require_unique(
    frame: pd.DataFrame, columns: Iterable[str], name: str = "frame"
) -> pd.DataFrame:
    """Return ``frame`` if the combination of ``columns`` has no duplicate rows."""
    key = _as_column_list(columns, name)
    require_columns(frame, key, name)
    duplicated = frame.duplicated(subset=key)
    if bool(duplicated.any()):
        examples = frame.loc[duplicated, key].head(5).to_dict(orient="records")
        raise ValidationError(
            f"{name} has {int(duplicated.sum())} duplicate rows on {key}; examples: {examples}"
        )
    return frame


def require_monotonic_increasing(
    values: pd.Series | pd.Index, name: str = "values", strict: bool = False
) -> pd.Series | pd.Index:
    """Return ``values`` if sorted ascending (strictly, when ``strict`` is true).

    Useful for asserting that event tables and time indexes are ordered before
    any as-of joins.
    """
    require_type(values, (pd.Series, pd.Index), name)
    if not values.is_monotonic_increasing:
        raise ValidationError(f"{name} is not monotonically increasing")
    if strict and not values.is_unique:
        raise ValidationError(f"{name} is not strictly increasing (contains duplicates)")
    return values
