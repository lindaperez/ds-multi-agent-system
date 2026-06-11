"""
CrewAI tools.

Each tool is a thin, deterministic wrapper around the analysis modules. It:
  1. loads the artifacts it depends on from the ArtifactStore,
  2. runs the heavy computation,
  3. persists results back to the store and to disk,
  4. returns a SHORT text summary for the agent's reasoning.

This pattern keeps numpy matrices and fitted models out of the LLM context
while letting the agents orchestrate and narrate the pipeline.
"""

from __future__ import annotations

import json
from typing import Any, Type

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from crewai.tools import BaseTool

from . import ingestion, eda, preprocessing, clustering, interpretation, reporting
from .utils import ArtifactStore, get_logger, save_json

log = get_logger()


class _NoArgs(BaseModel):
    """Most tools operate on shared artifacts and need no LLM-supplied args."""
    note: str = Field(default="", description="Optional free-text note from the agent (ignored).")


def _summary(obj: Any, limit: int = 1500) -> str:
    """Compact JSON summary capped in length for the LLM."""
    text = json.dumps(obj, default=str, indent=2)
    return text if len(text) <= limit else text[:limit] + "\n... (truncated)"


# --------------------------------------------------------------------------- #
class DataIngestionTool(BaseTool):
    name: str = "data_ingestion_tool"
    description: str = (
        "Load the CSV at the configured path, infer column types, and produce a "
        "data-quality report (missing values, duplicates, constant/ID-like/"
        "high-cardinality/potential-target columns). Stores the raw DataFrame."
    )
    args_schema: Type[BaseModel] = _NoArgs
    cfg: Any = None

    def _run(self, note: str = "") -> str:
        store = ArtifactStore.instance()
        df = ingestion.load_csv(self.cfg.csv_path, self.cfg.csv_sep, self.cfg.csv_encoding)
        report = ingestion.quality_report(df, self.cfg)
        store.put("raw_df", df)
        store.put("quality_report", report)
        save_json(report, self.cfg.path("data_quality_report.json"))
        return "Data loaded and profiled.\n" + _summary(report)


class EDATool(BaseTool):
    name: str = "eda_tool"
    description: str = (
        "Run exploratory data analysis on the loaded dataset: summary statistics, "
        "distributions, outliers, correlations/multicollinearity, and saves the "
        "missingness and correlation-heatmap plots."
    )
    args_schema: Type[BaseModel] = _NoArgs
    cfg: Any = None

    def _run(self, note: str = "") -> str:
        store = ArtifactStore.instance()
        store.require("raw_df")
        df = store.get("raw_df")
        result = eda.run_eda(df, self.cfg)
        store.put("eda_result", result)
        # Also write the EDA markdown summary now (combines quality + eda).
        reporting.write_eda_summary(store.get("quality_report"), result,
                                    self.cfg.path("eda_summary.md"))
        brief = {
            "high_correlation_pairs": result["correlation"]["high_correlation_pairs"],
            "problematic_for_clustering": result["problematic_for_clustering"],
            "plots": result["plots"],
        }
        return "EDA complete; eda_summary.md written.\n" + _summary(brief)


class PreprocessingTool(BaseTool):
    name: str = "preprocessing_tool"
    description: str = (
        "Build and fit a scikit-learn preprocessing pipeline (impute, robust "
        "scale, one-hot encode; optional PCA). Drops constant/ID-like/mostly-"
        "missing/high-cardinality columns. Produces the transformed feature matrix."
    )
    args_schema: Type[BaseModel] = _NoArgs
    cfg: Any = None

    def _run(self, note: str = "") -> str:
        store = ArtifactStore.instance()
        store.require("raw_df", "quality_report")
        df = store.get("raw_df")
        drops = store.get("quality_report")["recommended_drops"]
        result = preprocessing.preprocess(df, self.cfg, drops)
        store.put("preprocess_result", result)
        brief = {k: result[k] for k in
                 ("numeric_columns", "categorical_columns", "n_samples", "n_features", "pca", "warnings")}
        return "Preprocessing complete.\n" + _summary(brief)


class KMeansTool(BaseTool):
    name: str = "kmeans_tool"
    description: str = (
        "Run K-Means: sweep k with the elbow method + silhouette, pick the best k, "
        "fit the final model, and save the elbow, silhouette, and PCA-cluster plots."
    )
    args_schema: Type[BaseModel] = _NoArgs
    cfg: Any = None

    def _run(self, note: str = "") -> str:
        store = ArtifactStore.instance()
        store.require("preprocess_result")
        pre = store.get("preprocess_result")
        X = pre["matrix"]
        if X.shape[0] < self.cfg.min_samples_for_clustering:
            log.warning("Only %d samples; clustering may be unreliable.", X.shape[0])

        sweep = clustering.kmeans_select_k(X, self.cfg)
        result = clustering.kmeans_fit(X, sweep["best_k"], self.cfg)
        clustering.plot_elbow(sweep, self.cfg.path("plot_elbow.png"))
        clustering.plot_silhouette_sweep(sweep, self.cfg.path("plot_silhouette.png"))
        clustering.plot_pca_scatter(X, result["labels"], self.cfg.path("plot_pca_kmeans.png"),
                                    self.cfg.random_seed, "K-Means clusters (PCA 2D)")
        store.put("kmeans_sweep", sweep)
        store.put("kmeans_result", result)
        brief = {"best_k": sweep["best_k"], "silhouettes": sweep["silhouettes"],
                 "metrics": result["metrics"], "cluster_sizes": result["cluster_sizes"]}
        return "K-Means complete.\n" + _summary(brief)


class HierarchicalTool(BaseTool):
    name: str = "hierarchical_tool"
    description: str = (
        "Run hierarchical (agglomerative) clustering: compare ward/complete/"
        "average/single linkages, pick the best (linkage, k) by silhouette, fit, "
        "and save a dendrogram plus a PCA-cluster plot."
    )
    args_schema: Type[BaseModel] = _NoArgs
    cfg: Any = None

    def _run(self, note: str = "") -> str:
        store = ArtifactStore.instance()
        store.require("preprocess_result")
        X = store.get("preprocess_result")["matrix"]
        comparison = clustering.hierarchical_compare(X, self.cfg)
        best = comparison["best"]
        if best["linkage"] is None:
            return "Hierarchical clustering could not find a valid configuration (dataset too small?)."
        result = clustering.hierarchical_fit(X, best["linkage"], best["k"])
        clustering.plot_dendrogram(X, best["linkage"], self.cfg.path("plot_dendrogram.png"))
        clustering.plot_pca_scatter(X, result["labels"], self.cfg.path("plot_pca_hierarchical.png"),
                                    self.cfg.random_seed, "Hierarchical clusters (PCA 2D)")
        store.put("hierarchical_result", result)
        brief = {"best": best, "metrics": result["metrics"],
                 "cluster_sizes": result["cluster_sizes"], "linkage_comparison": comparison["per_linkage"]}
        return "Hierarchical clustering complete.\n" + _summary(brief)


class EvaluationTool(BaseTool):
    name: str = "evaluation_tool"
    description: str = (
        "Compare K-Means and hierarchical results across silhouette, Davies-"
        "Bouldin, and Calinski-Harabasz indices; recommend the better method and "
        "explain trade-offs. Writes cluster_metrics.csv."
    )
    args_schema: Type[BaseModel] = _NoArgs
    cfg: Any = None

    def _run(self, note: str = "") -> str:
        store = ArtifactStore.instance()
        store.require("kmeans_result", "hierarchical_result")
        km = store.get("kmeans_result")
        hi = store.get("hierarchical_result")

        # Deterministic scoring: higher silhouette & Calinski better, lower DB better.
        def score(m):
            return (m["metrics"]["silhouette"], -m["metrics"]["davies_bouldin"],
                    m["metrics"]["calinski_harabasz"])

        km_better = score(km) >= score(hi)
        recommended = "kmeans" if km_better else "hierarchical"
        rationale = (
            f"{recommended} has the stronger internal validity profile "
            f"(silhouette {km['metrics']['silhouette']} vs {hi['metrics']['silhouette']}; "
            f"Davies-Bouldin {km['metrics']['davies_bouldin']} vs {hi['metrics']['davies_bouldin']})."
        )
        narrative = (
            "K-Means assumes roughly spherical, equally-sized clusters and scales well; "
            "hierarchical clustering captures nested structure and needs no preset k but "
            "is O(n^2) in memory and sensitive to linkage choice. Both were evaluated only "
            "with internal indices since no ground-truth labels exist."
        )
        evaluation = {"recommended_method": recommended, "rationale": rationale,
                      "narrative": narrative,
                      "kmeans_metrics": km["metrics"], "hierarchical_metrics": hi["metrics"]}
        store.put("evaluation_result", evaluation)
        reporting.write_metric_csv(km, hi, self.cfg.path("cluster_metrics.csv"))
        return "Evaluation complete; cluster_metrics.csv written.\n" + _summary(evaluation)


class InterpretationTool(BaseTool):
    name: str = "interpretation_tool"
    description: str = (
        "For the recommended clustering, identify the features that most separate "
        "clusters, build human-readable cluster profiles with auto-labels, and save "
        "the cluster feature-comparison chart. Writes cluster_profiles.csv."
    )
    args_schema: Type[BaseModel] = _NoArgs
    cfg: Any = None

    def _run(self, note: str = "") -> str:
        store = ArtifactStore.instance()
        store.require("evaluation_result", "preprocess_result", "raw_df")
        df = store.get("raw_df")
        pre = store.get("preprocess_result")
        recommended = store.get("evaluation_result")["recommended_method"]
        labels = store.get(f"{recommended}_result")["labels"]

        result = interpretation.interpret(
            df, pre["numeric_columns"], pre["categorical_columns"], labels, self.cfg
        )
        store.put("interpretation_result", result)
        reporting.write_profiles_csv(result["profiles"], self.cfg.path("cluster_profiles.csv"))
        brief = {"recommended_method": recommended, "top_features": result["top_features"],
                 "cluster_labels": result["profiles"]["auto_label"].tolist()}
        return "Interpretation complete; cluster_profiles.csv written.\n" + _summary(brief)


class ReportingTool(BaseTool):
    name: str = "reporting_tool"
    description: str = (
        "Compile every prior result into clustering_report.md and export "
        "clustered_output.csv (original data + kmeans & hierarchical labels)."
    )
    args_schema: Type[BaseModel] = _NoArgs
    cfg: Any = None

    def _run(self, note: str = "") -> str:
        store = ArtifactStore.instance()
        store.require("quality_report", "preprocess_result", "kmeans_result",
                      "hierarchical_result", "evaluation_result", "interpretation_result", "raw_df")
        df = store.get("raw_df")
        km = store.get("kmeans_result")
        hi = store.get("hierarchical_result")

        clustered_path = reporting.write_clustered_csv(
            df, km["labels"], hi["labels"], self.cfg.path("clustered_output.csv")
        )
        artifacts = {
            "clustered_output": clustered_path,
            "eda_summary": self.cfg.path("eda_summary.md"),
            "cluster_metrics": self.cfg.path("cluster_metrics.csv"),
            "cluster_profiles": self.cfg.path("cluster_profiles.csv"),
            "elbow_plot": self.cfg.path("plot_elbow.png"),
            "silhouette_plot": self.cfg.path("plot_silhouette.png"),
            "pca_kmeans_plot": self.cfg.path("plot_pca_kmeans.png"),
            "dendrogram_plot": self.cfg.path("plot_dendrogram.png"),
            "feature_comparison_plot": self.cfg.path("plot_cluster_feature_comparison.png"),
        }
        context = {
            "quality": store.get("quality_report"),
            "preprocess": store.get("preprocess_result"),
            "kmeans": km,
            "hierarchical": hi,
            "evaluation": store.get("evaluation_result"),
            "interpretation": store.get("interpretation_result"),
            "artifacts": artifacts,
        }
        report_path = reporting.write_clustering_report(context, self.cfg.path("clustering_report.md"))
        return (f"Final report written to {report_path}. "
                f"Clustered dataset at {clustered_path}.")


def build_tools(cfg) -> dict:
    """Instantiate all tools bound to the given Config."""
    return {
        "ingestion": DataIngestionTool(cfg=cfg),
        "eda": EDATool(cfg=cfg),
        "preprocessing": PreprocessingTool(cfg=cfg),
        "kmeans": KMeansTool(cfg=cfg),
        "hierarchical": HierarchicalTool(cfg=cfg),
        "evaluation": EvaluationTool(cfg=cfg),
        "interpretation": InterpretationTool(cfg=cfg),
        "reporting": ReportingTool(cfg=cfg),
    }