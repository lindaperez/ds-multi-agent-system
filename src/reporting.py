"""
Reporting: write the EDA summary, clustering report (markdown), metric/profile
CSVs, and the final cluster-labeled dataset.

These functions take already-computed structured results and render them; they
do no analysis themselves, which keeps formatting concerns isolated.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from .utils import get_logger

log = get_logger()


def write_eda_summary(quality: Dict[str, Any], eda: Dict[str, Any], path: str) -> str:
    """Render the data-quality + EDA findings as markdown."""
    lines = ["# EDA & Data Quality Summary\n"]
    s = quality["shape"]
    lines.append(f"**Dataset shape:** {s['rows']} rows × {s['cols']} columns\n")

    ct = quality["column_types"]
    lines.append("## Column types")
    for k, v in ct.items():
        lines.append(f"- **{k}** ({len(v)}): {', '.join(v) if v else '—'}")
    lines.append("")

    lines.append("## Data quality flags")
    lines.append(f"- Duplicate rows: **{quality['duplicate_rows']}**")
    lines.append(f"- Constant columns: {quality['constant_columns'] or '—'}")
    lines.append(f"- ID-like columns: {quality['id_like_columns'] or '—'}")
    lines.append(f"- High-cardinality categoricals: {quality['high_cardinality_columns'] or '—'}")
    lines.append(f"- Potential target/leakage (flagged, not used): "
                 f"{quality['potential_target_or_leakage_columns'] or '—'}")
    lines.append(f"- Columns recommended to drop: {quality['recommended_drops'] or '—'}")
    if quality["too_small_for_clustering"]:
        lines.append("- ⚠️ **Dataset is small; clustering results may be unreliable.**")
    lines.append("")

    miss = quality["missing"]["per_column_fraction"]
    if miss:
        lines.append("## Missing values (fraction, columns with any missing)")
        for c, f in sorted(miss.items(), key=lambda x: -x[1]):
            lines.append(f"- {c}: {f:.2%}")
        lines.append("")

    if eda.get("correlation", {}).get("high_correlation_pairs"):
        lines.append("## Highly correlated feature pairs (multicollinearity)")
        for p in eda["correlation"]["high_correlation_pairs"]:
            lines.append(f"- {p['a']} ↔ {p['b']}: r = {p['corr']}")
        lines.append("")

    if eda.get("problematic_for_clustering"):
        lines.append("## Features flagged as problematic for clustering")
        lines.append(", ".join(eda["problematic_for_clustering"]))
        lines.append("")

    lines.append("## Generated plots")
    for name, p in eda.get("plots", {}).items():
        lines.append(f"- {name}: `{p}`")
    lines.append("")

    text = "\n".join(lines)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    log.info("Wrote EDA summary -> %s", path)
    return path


def write_metric_csv(kmeans: Dict[str, Any], hierarchical: Dict[str, Any], path: str) -> str:
    """Side-by-side metric comparison of the two clustering methods."""
    rows = [
        {"method": "kmeans", "k": kmeans["k"], "linkage": "-", **kmeans["metrics"],
         "cluster_sizes": str(kmeans["cluster_sizes"])},
        {"method": "hierarchical", "k": hierarchical["k"], "linkage": hierarchical["linkage"],
         **hierarchical["metrics"], "cluster_sizes": str(hierarchical["cluster_sizes"])},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    log.info("Wrote cluster metrics -> %s", path)
    return path


def write_profiles_csv(profiles: pd.DataFrame, path: str) -> str:
    profiles.to_csv(path, index=False)
    log.info("Wrote cluster profiles -> %s", path)
    return path


def write_clustered_csv(df: pd.DataFrame, kmeans_labels, hier_labels, path: str) -> str:
    """Append both methods' labels to the original data and export."""
    out = df.copy()
    out["kmeans_cluster"] = kmeans_labels
    out["hierarchical_cluster"] = hier_labels
    out.to_csv(path, index=False)
    log.info("Wrote clustered dataset -> %s", path)
    return path


def write_clustering_report(context: Dict[str, Any], path: str) -> str:
    """
    Compose the final markdown report. `context` bundles every prior result.
    The agent's narrative text is interleaved with the deterministic numbers.
    """
    q = context["quality"]
    pre = context["preprocess"]
    km = context["kmeans"]
    hi = context["hierarchical"]
    ev = context["evaluation"]
    interp = context["interpretation"]

    L = ["# Unsupervised Clustering Report\n"]
    L.append(f"_Dataset: {q['shape']['rows']} rows × {q['shape']['cols']} columns._\n")

    L.append("## 1. Data quality findings")
    L.append(f"- Duplicates: {q['duplicate_rows']}; constant cols: {q['constant_columns'] or '—'}; "
             f"ID-like: {q['id_like_columns'] or '—'}.")
    L.append(f"- Columns dropped before modeling: {q['recommended_drops'] or '—'}.\n")

    L.append("## 2. Preprocessing decisions")
    L.append(f"- Numeric features used ({len(pre['numeric_columns'])}): {pre['numeric_columns'] or '—'}")
    L.append(f"- Categorical features used ({len(pre['categorical_columns'])}): {pre['categorical_columns'] or '—'}")
    L.append("- Numeric: median impute + RobustScaler. Categorical: most-frequent impute + one-hot.")
    if pre.get("pca"):
        L.append(f"- PCA applied: {pre['pca']['n_components']} components "
                 f"({pre['pca']['cumulative_variance']:.1%} variance retained).")
    L.append(f"- Final matrix: {pre['n_samples']} × {pre['n_features']}.")
    for w in pre.get("warnings", []):
        L.append(f"- ⚠️ {w}")
    L.append("")

    L.append("## 3. K-Means")
    L.append(f"- Selected k = **{km['k']}** (chosen by best silhouette over the elbow sweep).")
    L.append(f"- Metrics: {km['metrics']}")
    L.append(f"- Cluster sizes: {km['cluster_sizes']}\n")

    L.append("## 4. Hierarchical clustering")
    L.append(f"- Selected linkage = **{hi['linkage']}**, k = **{hi['k']}**.")
    L.append(f"- Metrics: {hi['metrics']}")
    L.append(f"- Cluster sizes: {hi['cluster_sizes']}\n")

    L.append("## 5. Evaluation & method comparison")
    L.append(ev["narrative"])
    L.append(f"\n- Recommended method: **{ev['recommended_method']}**.")
    L.append(f"- Rationale: {ev['rationale']}\n")

    L.append("## 6. Feature insights (what separates the clusters)")
    if not interp["feature_separation"].empty:
        L.append("Top distinguishing features (separation score):")
        for _, r in interp["feature_separation"].head(8).iterrows():
            L.append(f"- {r['feature']}: {r['separation_score']}")
    L.append("")

    L.append("## 7. Cluster profiles")
    for _, r in interp["profiles"].iterrows():
        L.append(f"- **{r['auto_label']}** — size {r['size']} ({r['share']:.1%}).")
    L.append("")

    L.append("## 8. Limitations")
    L.append("- Clustering is unsupervised; cluster counts/labels are heuristic, not ground truth.")
    L.append("- High-cardinality categoricals were excluded; consider target/embedding encoders to include them.")
    L.append("- Internal indices (silhouette, etc.) reward convex, well-separated clusters and can "
             "undervalue density-based or non-globular structure.\n")

    L.append("## 9. Recommended next steps")
    L.append("- Validate cluster stability via bootstrapping or repeated subsampling.")
    L.append("- Try DBSCAN/HDBSCAN for non-globular structure; try Gaussian Mixtures for soft assignment.")
    L.append("- Review cluster profiles with a domain expert to confirm the auto-generated labels.\n")

    L.append("## Artifacts")
    for name, p in context.get("artifacts", {}).items():
        L.append(f"- {name}: `{p}`")

    text = "\n".join(L)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    log.info("Wrote clustering report -> %s", path)
    return path