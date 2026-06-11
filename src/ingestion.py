"""
Data ingestion & quality profiling.

These are plain, deterministic functions. The CrewAI tools in `tools.py` call
them and translate their structured results into text summaries for the agents.
Nothing here is dataset-specific: every threshold comes from Config.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .utils import get_logger

log = get_logger()


def load_csv(path: str, sep: str | None, encoding: str) -> pd.DataFrame:
    """
    Robustly load a CSV. Handles unknown separators and common encoding issues.

    Raises a clear, actionable error rather than a cryptic pandas traceback.
    """
    import os

    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found at '{path}'.")
    if os.path.getsize(path) == 0:
        raise ValueError(f"CSV at '{path}' is empty (0 bytes).")

    read_kwargs: Dict[str, Any] = {"encoding": encoding}
    if sep is None:
        # python engine + sep=None sniffs the delimiter automatically.
        read_kwargs.update(sep=None, engine="python")
    else:
        read_kwargs["sep"] = sep

    try:
        df = pd.read_csv(path, **read_kwargs)
    except UnicodeDecodeError:
        log.warning("UTF-8 decode failed; retrying with latin-1.")
        read_kwargs["encoding"] = "latin-1"
        df = pd.read_csv(path, **read_kwargs)

    if df.shape[1] == 0:
        raise ValueError("Parsed CSV has zero columns; check the separator.")
    if df.shape[0] == 0:
        raise ValueError("Parsed CSV has zero rows.")

    log.info("Loaded CSV: %d rows x %d columns", df.shape[0], df.shape[1])
    return df


def infer_column_types(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Classify columns into numeric, categorical, datetime, and boolean."""
    numeric, categorical, datetime, boolean = [], [], [], []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            boolean.append(col)
        elif pd.api.types.is_numeric_dtype(s):
            numeric.append(col)
        elif pd.api.types.is_datetime64_any_dtype(s):
            datetime.append(col)
        else:
            # Try to coerce object columns that are actually dates.
            # Suppress the noisy "could not infer format" warning from dateutil.
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                coerced = pd.to_datetime(s, errors="coerce")
            if coerced.notna().mean() > 0.9:
                datetime.append(col)
            else:
                categorical.append(col)
    return {
        "numeric": numeric,
        "categorical": categorical,
        "datetime": datetime,
        "boolean": boolean,
    }


def quality_report(df: pd.DataFrame, cfg) -> Dict[str, Any]:
    """
    Produce a structured data-quality report covering everything the
    Data Ingestion Agent is responsible for.
    """
    n_rows, n_cols = df.shape
    types = infer_column_types(df)

    missing_counts = df.isna().sum()
    missing_frac = (missing_counts / n_rows).round(4)

    # Constant columns (a single unique non-null value, or all null).
    constant_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]

    # ID-like columns: nearly unique values AND a dtype that looks like an
    # identifier (integer or string/object). Continuous float measurements are
    # almost always near-unique too, so we must NOT treat them as IDs — that
    # would silently delete the very signal clustering depends on.
    id_like_cols = []
    for c in df.columns:
        if c in constant_cols:
            continue
        s = df[c]
        is_float = pd.api.types.is_float_dtype(s)
        is_integer = pd.api.types.is_integer_dtype(s)
        is_text = (s.dtype == object) or pd.api.types.is_string_dtype(s)
        if is_float and not is_integer:
            continue  # continuous numeric -> never an ID
        if not (is_integer or is_text):
            continue
        unique_ratio = s.nunique(dropna=True) / max(n_rows, 1)
        if unique_ratio >= cfg.id_like_unique_ratio:
            id_like_cols.append(c)

    # High-cardinality categoricals (expensive / unstable to one-hot encode).
    high_card_cols = [
        c for c in types["categorical"]
        if df[c].nunique(dropna=True) > cfg.high_cardinality_threshold
    ]

    # Heuristic leakage / potential-target candidates: columns whose *name*
    # suggests an outcome. We only FLAG these; we never use them as labels.
    target_keywords = ("target", "label", "class", "outcome", "y", "churn", "fraud")
    potential_targets = [
        c for c in df.columns
        if c.lower() in target_keywords or c.lower().endswith("_target")
    ]

    duplicate_rows = int(df.duplicated().sum())

    # Columns that are mostly missing -> candidates for dropping.
    mostly_missing = missing_frac[missing_frac > cfg.drop_column_missing_frac].index.tolist()

    report = {
        "shape": {"rows": n_rows, "cols": n_cols},
        "column_types": types,
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing": {
            "per_column_fraction": missing_frac[missing_frac > 0].to_dict(),
            "total_missing_cells": int(missing_counts.sum()),
            "mostly_missing_columns": mostly_missing,
        },
        "duplicate_rows": duplicate_rows,
        "constant_columns": constant_cols,
        "id_like_columns": id_like_cols,
        "high_cardinality_columns": high_card_cols,
        "potential_target_or_leakage_columns": potential_targets,
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 3),
        "too_small_for_clustering": n_rows < cfg.min_samples_for_clustering,
    }

    # Recommended columns to drop before clustering (deduplicated, order-stable).
    drop_candidates = list(dict.fromkeys(constant_cols + id_like_cols + mostly_missing))
    report["recommended_drops"] = drop_candidates
    return report
