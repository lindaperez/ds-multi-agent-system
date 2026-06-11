"""
Cluster interpretation & feature-difference analysis (unsupervised).

Since there is no target, "feature importance" means: which features most
strongly *separate* the clusters? We measure this with a between-cluster
dispersion ratio (variance of per-cluster means / overall variance) for numeric
features, and with the largest deviation in category proportions for
categoricals. We then build human-readable profiles per cluster.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .utils import get_logger

log = get_logger()


def numeric_feature_separation(df: pd.DataFrame, numeric_cols: List[str], labels: np.ndarray) -> pd.DataFrame:
    """
    Score each numeric feature by how much its mean varies across clusters,
    normalized by its overall std. Higher score => more cluster-distinguishing.
    """
    tmp = df[numeric_cols].copy()
    tmp["_cluster"] = labels
    rows = []
    for col in numeric_cols:
        overall_std = df[col].std(ddof=0)
        if not overall_std or np.isnan(overall_std):
            score = 0.0
        else:
            cluster_means = tmp.groupby("_cluster")[col].mean()
            score = float(cluster_means.std(ddof=0) / overall_std)
        rows.append({"feature": col, "separation_score": round(score, 4)})
    out = pd.DataFrame(rows).sort_values("separation_score", ascending=False)
    return out.reset_index(drop=True)


def categorical_feature_separation(df: pd.DataFrame, cat_cols: List[str], labels: np.ndarray) -> pd.DataFrame:
    """
    Score categoricals by the maximum absolute deviation of any category's
    within-cluster proportion from its global proportion.
    """
    rows = []
    n = len(labels)
    for col in cat_cols:
        global_prop = df[col].value_counts(normalize=True)
        max_dev = 0.0
        for c in sorted(set(labels)):
            sub = df.loc[labels == c, col].value_counts(normalize=True)
            for cat_val, p in sub.items():
                dev = abs(p - global_prop.get(cat_val, 0.0))
                max_dev = max(max_dev, dev)
        rows.append({"feature": col, "separation_score": round(float(max_dev), 4)})
    out = pd.DataFrame(rows).sort_values("separation_score", ascending=False)
    return out.reset_index(drop=True)


def build_cluster_profiles(df: pd.DataFrame, numeric_cols: List[str], cat_cols: List[str],
                           labels: np.ndarray, top_features: List[str]) -> pd.DataFrame:
    """
    One row per cluster summarizing size and the means/modes of the most
    distinguishing features. Also assigns a heuristic, human-readable name.
    """
    work = df.copy()
    work["_cluster"] = labels
    profiles = []
    overall_means = df[numeric_cols].mean() if numeric_cols else pd.Series(dtype=float)

    for c in sorted(set(labels)):
        sub = work[work["_cluster"] == c]
        row: Dict[str, Any] = {"cluster": int(c), "size": int(len(sub)),
                               "share": round(len(sub) / len(work), 4)}
        descriptors = []
        for feat in top_features:
            if feat in numeric_cols:
                mean_val = sub[feat].mean()
                row[f"{feat}__mean"] = round(float(mean_val), 4)
                # Describe relative to global mean for the auto-name.
                if overall_means.get(feat, 0):
                    rel = mean_val - overall_means[feat]
                    descriptors.append(f"{'high' if rel >= 0 else 'low'} {feat}")
            elif feat in cat_cols and not sub[feat].mode().empty:
                mode_val = sub[feat].mode().iloc[0]
                row[f"{feat}__mode"] = mode_val
                descriptors.append(f"{feat}={mode_val}")
        row["auto_label"] = "Cluster %d: %s" % (c, ", ".join(descriptors[:3]) or "mixed profile")
        profiles.append(row)
    return pd.DataFrame(profiles)


def plot_feature_comparison(df: pd.DataFrame, numeric_cols: List[str], labels: np.ndarray,
                            top_features: List[str], path: str, max_features: int = 6) -> str:
    """Grouped bar chart of cluster means for the top distinguishing numeric features."""
    feats = [f for f in top_features if f in numeric_cols][:max_features]
    if not feats:
        plt.figure(figsize=(6, 3))
        plt.text(0.5, 0.5, "No numeric features to compare", ha="center", va="center")
        plt.axis("off")
        plt.savefig(path, dpi=120)
        plt.close()
        return path

    work = df[feats].copy()
    work["_cluster"] = labels
    # Standardize so features on different scales are comparable in one chart.
    means = work.groupby("_cluster")[feats].mean()
    stds = df[feats].std(ddof=0).replace(0, 1)
    z = (means - df[feats].mean()) / stds

    z.T.plot(kind="bar", figsize=(max(8, 1.2 * len(feats)), 5))
    plt.axhline(0, color="black", lw=0.8)
    plt.ylabel("Standardized mean (z-score vs. global)")
    plt.title("Cluster feature comparison (top distinguishing features)")
    plt.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def interpret(df: pd.DataFrame, numeric_cols: List[str], cat_cols: List[str],
              labels: np.ndarray, cfg) -> Dict[str, Any]:
    """Run the full interpretation pipeline and return profiles + scores + plot path."""
    num_sep = numeric_feature_separation(df, numeric_cols, labels) if numeric_cols else pd.DataFrame()
    cat_sep = categorical_feature_separation(df, cat_cols, labels) if cat_cols else pd.DataFrame()

    combined = pd.concat([num_sep, cat_sep], ignore_index=True) \
        .sort_values("separation_score", ascending=False).reset_index(drop=True)
    top_features = combined["feature"].head(10).tolist() if not combined.empty else []

    profiles = build_cluster_profiles(df, numeric_cols, cat_cols, labels, top_features)
    plot_path = plot_feature_comparison(
        df, numeric_cols, labels, top_features, cfg.path("plot_cluster_feature_comparison.png")
    )
    return {
        "feature_separation": combined,
        "top_features": top_features,
        "profiles": profiles,
        "comparison_plot": plot_path,
    }
