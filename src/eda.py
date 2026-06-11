"""
Exploratory Data Analysis: statistics, distributions, outliers, correlations,
and the EDA plots required by the spec (missingness, correlation heatmap).

All plots are saved to the output directory; functions return structured dicts.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless backend; safe on servers / CI
import matplotlib.pyplot as plt
import seaborn as sns

from .ingestion import infer_column_types
from .utils import get_logger

log = get_logger()
sns.set_theme(style="whitegrid")


def numeric_summary(df: pd.DataFrame, numeric_cols: List[str]) -> Dict[str, Any]:
    """Summary stats plus skewness for numeric columns."""
    if not numeric_cols:
        return {}
    desc = df[numeric_cols].describe().T
    desc["skew"] = df[numeric_cols].skew(numeric_only=True)
    desc["pct_missing"] = df[numeric_cols].isna().mean()
    return desc.round(4).to_dict(orient="index")


def categorical_summary(df: pd.DataFrame, cat_cols: List[str]) -> Dict[str, Any]:
    """Cardinality and top categories for categorical columns."""
    out = {}
    for c in cat_cols:
        vc = df[c].value_counts(dropna=False)
        out[c] = {
            "cardinality": int(df[c].nunique(dropna=True)),
            "top_values": vc.head(5).to_dict(),
            "pct_missing": float(df[c].isna().mean()),
        }
    return out


def detect_outliers(df: pd.DataFrame, numeric_cols: List[str], iqr_mult: float) -> Dict[str, Any]:
    """Flag outliers per numeric column using the IQR rule."""
    out = {}
    for c in numeric_cols:
        s = df[c].dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            out[c] = {"outlier_count": 0, "outlier_fraction": 0.0}
            continue
        low, high = q1 - iqr_mult * iqr, q3 + iqr_mult * iqr
        mask = (s < low) | (s > high)
        out[c] = {
            "outlier_count": int(mask.sum()),
            "outlier_fraction": round(float(mask.mean()), 4),
            "lower_bound": round(float(low), 4),
            "upper_bound": round(float(high), 4),
        }
    return out


def correlation_analysis(df: pd.DataFrame, numeric_cols: List[str], threshold: float) -> Dict[str, Any]:
    """Compute the correlation matrix and surface highly-correlated pairs."""
    if len(numeric_cols) < 2:
        return {"high_correlation_pairs": [], "note": "Too few numeric columns."}
    corr = df[numeric_cols].corr(numeric_only=True)
    pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr.iloc[i, j]
            if pd.notna(val) and abs(val) >= threshold:
                pairs.append({"a": cols[i], "b": cols[j], "corr": round(float(val), 4)})
    return {"high_correlation_pairs": pairs, "matrix": corr.round(3)}


def plot_missingness(df: pd.DataFrame, path: str) -> str:
    """Bar chart of missing-value fraction per column."""
    frac = df.isna().mean().sort_values(ascending=False)
    frac = frac[frac > 0]
    plt.figure(figsize=(10, max(3, 0.35 * len(frac) + 1)))
    if frac.empty:
        plt.text(0.5, 0.5, "No missing values", ha="center", va="center")
        plt.axis("off")
    else:
        sns.barplot(x=frac.values, y=frac.index, color="#d9534f")
        plt.xlabel("Fraction missing")
        plt.title("Missing values by column")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def plot_correlation_heatmap(corr: pd.DataFrame, path: str) -> str:
    """Correlation heatmap of numeric features."""
    plt.figure(figsize=(min(1 + 0.6 * len(corr), 16), min(1 + 0.6 * len(corr), 14)))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=len(corr) <= 12, fmt=".2f",
                square=True, cbar_kws={"shrink": 0.7})
    plt.title("Numeric feature correlation")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def run_eda(df: pd.DataFrame, cfg) -> Dict[str, Any]:
    """Orchestrate all EDA steps and produce plots + a structured summary."""
    types = infer_column_types(df)
    numeric_cols, cat_cols = types["numeric"], types["categorical"]

    corr_block = correlation_analysis(df, numeric_cols, cfg.high_correlation_threshold)

    plots = {"missingness": plot_missingness(df, cfg.path("plot_missingness.png"))}
    if "matrix" in corr_block:
        plots["correlation_heatmap"] = plot_correlation_heatmap(
            corr_block["matrix"], cfg.path("plot_correlation_heatmap.png")
        )

    # Features likely problematic for clustering: near-constant or extreme-outlier heavy.
    outliers = detect_outliers(df, numeric_cols, cfg.outlier_iqr_multiplier)
    problematic = [c for c, o in outliers.items() if o.get("outlier_fraction", 0) > 0.2]

    return {
        "numeric_summary": numeric_summary(df, numeric_cols),
        "categorical_summary": categorical_summary(df, cat_cols),
        "outliers": outliers,
        "correlation": {"high_correlation_pairs": corr_block["high_correlation_pairs"]},
        "problematic_for_clustering": problematic,
        "useful_numeric_features": [c for c in numeric_cols if c not in problematic],
        "plots": plots,
    }
