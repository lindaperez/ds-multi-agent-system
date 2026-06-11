"""
Feature engineering & preprocessing.

Builds a scikit-learn ColumnTransformer pipeline that:
  * drops unsuitable columns (constant, ID-like, mostly-missing, datetime),
  * imputes missing values (median for numeric, most-frequent for categorical),
  * scales numeric features robustly (RobustScaler resists extreme outliers),
  * one-hot encodes categoricals, capping high-cardinality columns,
  * optionally projects to PCA space for clustering.

The fitted pipeline and the transformed dense matrix are returned so the
clustering stage can reuse them. Nothing here assumes a target column.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.decomposition import PCA

from .ingestion import infer_column_types
from .utils import get_logger

log = get_logger()


class QuantileClipper(BaseEstimator, TransformerMixin):
    """
    Winsorize numeric features to learned per-column quantile bounds.

    Fitted on the training data only (so it's reproducible and leak-free), it
    clamps extreme values into [q_low, q_high]. This keeps a few extreme outliers
    from hijacking distance-based clustering, while preserving every row.
    """

    def __init__(self, q_low: float = 0.01, q_high: float = 0.99):
        self.q_low = q_low
        self.q_high = q_high

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(X, self.q_low, axis=0)
        self.upper_ = np.nanquantile(X, self.q_high, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        # Clipping is shape-preserving, so feature names pass through unchanged.
        return np.asarray(input_features) if input_features is not None else None


def _make_ohe() -> OneHotEncoder:
    """OneHotEncoder compatible across sklearn versions (sparse arg renamed)."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # older sklearn
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def select_clustering_columns(df: pd.DataFrame, cfg, drops: List[str]) -> Tuple[List[str], List[str]]:
    """
    Decide which numeric and categorical columns feed the model.

    `drops` comes from the ingestion report (constant/ID-like/mostly-missing).
    High-cardinality categoricals are excluded to avoid an explosion of sparse
    one-hot columns that destabilizes distance-based clustering.
    """
    types = infer_column_types(df)
    keep = [c for c in df.columns if c not in set(drops)]

    numeric = [c for c in types["numeric"] if c in keep]
    categorical = [
        c for c in types["categorical"]
        if c in keep and df[c].nunique(dropna=True) <= cfg.high_cardinality_threshold
    ]
    # Booleans are treated as numeric 0/1.
    numeric += [c for c in types["boolean"] if c in keep]
    return numeric, categorical


def build_preprocessor(numeric: List[str], categorical: List[str],
                       clip_outliers: bool = True,
                       clip_quantiles: tuple = (0.01, 0.99)) -> ColumnTransformer:
    """Construct the ColumnTransformer with separate numeric/categorical pipelines."""
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if clip_outliers:
        # Clip extreme values, then scale robustly. Order matters: clip needs
        # imputed (non-NaN) input and must precede scaling.
        numeric_steps.append(("clip", QuantileClipper(clip_quantiles[0], clip_quantiles[1])))
    numeric_steps.append(("scale", RobustScaler()))
    numeric_pipe = Pipeline(steps=numeric_steps)
    categorical_pipe = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", _make_ohe()),
    ])

    transformers = []
    if numeric:
        transformers.append(("num", numeric_pipe, numeric))
    if categorical:
        transformers.append(("cat", categorical_pipe, categorical))

    if not transformers:
        raise ValueError(
            "No usable columns remain after preprocessing. The dataset may be "
            "all-constant, all-ID, or all high-cardinality."
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_feature_names(preprocessor: ColumnTransformer, n_features: int | None = None) -> List[str]:
    """Recover output feature names across sklearn versions, with a safe fallback."""
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        n = n_features if n_features is not None else 0
        return [f"f{i}" for i in range(n)]


def preprocess(df: pd.DataFrame, cfg, drops: List[str]) -> Dict[str, Any]:
    """
    Fit the preprocessing pipeline and return the transformed matrix + metadata.

    Includes defensive guards for sparse / wide / tiny datasets.
    """
    numeric, categorical = select_clustering_columns(df, cfg, drops)
    log.info("Preprocessing with %d numeric and %d categorical columns",
             len(numeric), len(categorical))

    preprocessor = build_preprocessor(
        numeric, categorical,
        clip_outliers=getattr(cfg, "clip_outliers", True),
        clip_quantiles=getattr(cfg, "clip_quantiles", (0.01, 0.99)),
    )
    pipe = Pipeline(steps=[("pre", preprocessor)])

    matrix = pipe.fit_transform(df)
    matrix = np.asarray(matrix, dtype=float)
    feature_names = get_feature_names(pipe.named_steps["pre"], matrix.shape[1])

    warnings: List[str] = []
    if matrix.shape[1] > cfg.wide_matrix_feature_warning:
        warnings.append(
            f"Transformed matrix is wide ({matrix.shape[1]} features); "
            "PCA is recommended to stabilize distance-based clustering."
        )

    pca_info = None
    used_matrix = matrix
    used_names = feature_names
    if cfg.use_pca_for_clustering and matrix.shape[1] > 2:
        n_comp = cfg.pca_variance_target
        if cfg.pca_max_components:
            n_comp = min(cfg.pca_max_components, matrix.shape[1])
        pca = PCA(n_components=n_comp, random_state=cfg.random_seed)
        used_matrix = pca.fit_transform(matrix)
        used_names = [f"PC{i+1}" for i in range(used_matrix.shape[1])]
        pca_info = {
            "n_components": int(used_matrix.shape[1]),
            "explained_variance_ratio": pca.explained_variance_ratio_.round(4).tolist(),
            "cumulative_variance": float(np.cumsum(pca.explained_variance_ratio_)[-1]),
        }
        log.info("PCA reduced %d -> %d dims", matrix.shape[1], used_matrix.shape[1])

    return {
        "pipeline": pipe,
        "matrix": used_matrix,           # what clustering actually runs on
        "raw_matrix": matrix,            # pre-PCA, for reference
        "feature_names": used_names,
        "raw_feature_names": feature_names,
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "n_samples": int(used_matrix.shape[0]),
        "n_features": int(used_matrix.shape[1]),
        "pca": pca_info,
        "warnings": warnings,
    }
