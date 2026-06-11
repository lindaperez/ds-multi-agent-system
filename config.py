"""
Central configuration for the CrewAI unsupervised-clustering system.

Everything that a user might reasonably want to tune lives here so the rest of
the codebase never hard-codes magic numbers or dataset-specific assumptions.

You can override any value with an environment variable of the same name
(see `Config.from_env`), which keeps the system reproducible and CI-friendly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Config:
    # ----- I/O -------------------------------------------------------------
    csv_path: str = "data/dataset.csv"          # input dataset
    output_dir: str = "outputs"                 # where every artifact is written
    csv_sep: Optional[str] = None               # None -> let pandas sniff the separator
    csv_encoding: str = "utf-8"

    # ----- Reproducibility -------------------------------------------------
    random_seed: int = 42

    # ----- Data-quality / preprocessing heuristics -------------------------
    # A column is dropped as "ID-like" if its share of unique values exceeds this.
    id_like_unique_ratio: float = 0.95
    # Categorical columns above this cardinality are flagged as high-cardinality.
    high_cardinality_threshold: int = 50
    # Drop rows/cols only when missingness exceeds these fractions.
    drop_column_missing_frac: float = 0.6
    # Columns with a single unique value (constant) are always dropped.
    # Outlier detection: values beyond this many IQRs are flagged.
    outlier_iqr_multiplier: float = 1.5
    # Extreme-outlier handling: clip numeric features to these quantiles before
    # scaling so a handful of extreme values can't dominate distance-based
    # clustering. Set clip_outliers=False to disable.
    clip_outliers: bool = True
    clip_quantiles: tuple = (0.01, 0.99)
    # Correlation above this absolute value is reported as multicollinearity.
    high_correlation_threshold: float = 0.9

    # ----- Dimensionality reduction ---------------------------------------
    use_pca_for_clustering: bool = False         # cluster on PCA space instead of raw features
    pca_variance_target: float = 0.95            # keep enough components for this variance
    pca_max_components: Optional[int] = None     # hard cap; None = no cap

    # ----- K-Means ---------------------------------------------------------
    kmeans_k_min: int = 2
    kmeans_k_max: int = 10                        # auto-clamped to n_samples - 1
    kmeans_n_init: int = 10

    # ----- Hierarchical ----------------------------------------------------
    # Linkage methods to compare; the best by silhouette is selected.
    hierarchical_linkages: tuple = ("ward", "complete", "average", "single")
    hierarchical_k_min: int = 2
    hierarchical_k_max: int = 10

    # ----- Robustness guards ----------------------------------------------
    min_samples_for_clustering: int = 20         # below this, clustering is unreliable
    # If a transformed matrix is very wide, warn and lean on PCA.
    wide_matrix_feature_warning: int = 200

    # ----- LLM / CrewAI ----------------------------------------------------
    # Model used by the agents' reasoning. Override via OPENAI_MODEL_NAME etc.
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    crew_verbose: bool = True

    def __post_init__(self) -> None:
        os.makedirs(self.output_dir, exist_ok=True)

    @classmethod
    def from_env(cls) -> "Config":
        """Build a Config, letting environment variables override defaults."""
        cfg = cls()
        for key in asdict(cfg):
            env_val = os.getenv(key.upper())
            if env_val is None:
                continue
            current = getattr(cfg, key)
            # Cast the string env value to the field's existing type.
            if isinstance(current, bool):
                setattr(cfg, key, env_val.lower() in {"1", "true", "yes", "on"})
            elif isinstance(current, int):
                setattr(cfg, key, int(env_val))
            elif isinstance(current, float):
                setattr(cfg, key, float(env_val))
            else:
                setattr(cfg, key, env_val)
        return cfg

    def path(self, filename: str) -> str:
        """Resolve a filename inside the output directory."""
        return os.path.join(self.output_dir, filename)
