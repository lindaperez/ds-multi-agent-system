"""
Clustering: K-Means, hierarchical (agglomerative), model selection, evaluation,
and all required plots (elbow, silhouette, PCA scatter, dendrogram).

Everything is unsupervised. Model selection uses internal validity indices only
(silhouette / Davies-Bouldin / Calinski-Harabasz) — no ground-truth labels.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import dendrogram, linkage, fcluster

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    davies_bouldin_score,
    calinski_harabasz_score,
)

from .utils import get_logger

log = get_logger()


def _safe_k_range(k_min: int, k_max: int, n_samples: int) -> List[int]:
    """Clamp the candidate-k range so k < n_samples (silhouette needs >= 2 clusters)."""
    upper = min(k_max, n_samples - 1)
    lower = max(2, k_min)
    if upper < lower:
        return [2] if n_samples > 2 else []
    return list(range(lower, upper + 1))


def _internal_metrics(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Compute the three internal validity indices, guarding degenerate cases."""
    n_labels = len(set(labels))
    if n_labels < 2 or n_labels >= len(labels):
        return {"silhouette": float("nan"),
                "davies_bouldin": float("nan"),
                "calinski_harabasz": float("nan")}
    return {
        "silhouette": round(float(silhouette_score(X, labels)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(X, labels)), 4),
    }


# --------------------------------------------------------------------------- #
# K-Means                                                                      #
# --------------------------------------------------------------------------- #
def kmeans_select_k(X: np.ndarray, cfg) -> Dict[str, Any]:
    """
    Sweep k, recording inertia (for the elbow) and silhouette.
    Choose the k with the best silhouette as the primary criterion.
    """
    ks = _safe_k_range(cfg.kmeans_k_min, cfg.kmeans_k_max, X.shape[0])
    if not ks:
        raise ValueError("Too few samples to run K-Means.")

    inertias, silhouettes = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=cfg.kmeans_n_init, random_state=cfg.random_seed)
        labels = km.fit_predict(X)
        inertias.append(float(km.inertia_))
        sil = silhouette_score(X, labels) if len(set(labels)) > 1 else float("nan")
        silhouettes.append(round(float(sil), 4))

    best_idx = int(np.nanargmax(silhouettes))
    return {
        "ks": ks,
        "inertias": inertias,
        "silhouettes": silhouettes,
        "best_k": ks[best_idx],
        "best_silhouette": silhouettes[best_idx],
    }


def kmeans_fit(X: np.ndarray, k: int, cfg) -> Dict[str, Any]:
    """Fit the final K-Means model and gather metrics + centroids."""
    km = KMeans(n_clusters=k, n_init=cfg.kmeans_n_init, random_state=cfg.random_seed)
    labels = km.fit_predict(X)
    sizes = {int(c): int((labels == c).sum()) for c in sorted(set(labels))}
    return {
        "model": km,
        "labels": labels,
        "k": k,
        "centroids": km.cluster_centers_,
        "cluster_sizes": sizes,
        "metrics": _internal_metrics(X, labels),
    }


# --------------------------------------------------------------------------- #
# Hierarchical                                                                 #
# --------------------------------------------------------------------------- #
def hierarchical_compare(X: np.ndarray, cfg) -> Dict[str, Any]:
    """
    For each linkage method, sweep k and record the best silhouette.
    Return the (linkage, k) combination with the highest silhouette overall.
    """
    ks = _safe_k_range(cfg.hierarchical_k_min, cfg.hierarchical_k_max, X.shape[0])
    results = {}
    best = {"linkage": None, "k": None, "silhouette": float("-inf")}

    for method in cfg.hierarchical_linkages:
        # `ward` requires Euclidean distance; the others accept it too.
        per_k = []
        for k in ks:
            model = AgglomerativeClustering(n_clusters=k, linkage=method)
            try:
                labels = model.fit_predict(X)
            except Exception as exc:  # e.g. ward on incompatible metric
                log.warning("Linkage %s failed at k=%d: %s", method, k, exc)
                continue
            if len(set(labels)) < 2:
                continue
            sil = round(float(silhouette_score(X, labels)), 4)
            per_k.append({"k": k, "silhouette": sil})
            if sil > best["silhouette"]:
                best = {"linkage": method, "k": k, "silhouette": sil}
        results[method] = per_k

    return {"per_linkage": results, "best": best}


def hierarchical_fit(X: np.ndarray, linkage_method: str, k: int) -> Dict[str, Any]:
    """Fit the chosen agglomerative model and gather metrics."""
    model = AgglomerativeClustering(n_clusters=k, linkage=linkage_method)
    labels = model.fit_predict(X)
    sizes = {int(c): int((labels == c).sum()) for c in sorted(set(labels))}
    return {
        "model": model,
        "labels": labels,
        "k": k,
        "linkage": linkage_method,
        "cluster_sizes": sizes,
        "metrics": _internal_metrics(X, labels),
    }


# --------------------------------------------------------------------------- #
# Plots                                                                        #
# --------------------------------------------------------------------------- #
def plot_elbow(sweep: Dict[str, Any], path: str) -> str:
    plt.figure(figsize=(7, 4))
    plt.plot(sweep["ks"], sweep["inertias"], "o-", color="#0275d8")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Inertia (within-cluster SSE)")
    plt.title("K-Means elbow curve")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def plot_silhouette_sweep(sweep: Dict[str, Any], path: str) -> str:
    plt.figure(figsize=(7, 4))
    plt.plot(sweep["ks"], sweep["silhouettes"], "o-", color="#5cb85c")
    plt.axvline(sweep["best_k"], ls="--", color="grey",
                label=f"best k = {sweep['best_k']}")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Mean silhouette score")
    plt.title("Silhouette score vs. k")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def plot_pca_scatter(X: np.ndarray, labels: np.ndarray, path: str, seed: int, title: str) -> str:
    """Project to 2D with PCA and color by cluster label."""
    if X.shape[1] >= 2:
        coords = PCA(n_components=2, random_state=seed).fit_transform(X)
    else:
        coords = np.column_stack([X[:, 0], np.zeros(len(X))])
    plt.figure(figsize=(7, 6))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=18, alpha=0.8)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(title)
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def plot_dendrogram(X: np.ndarray, linkage_method: str, path: str, max_points: int = 1000) -> str:
    """
    Plot a dendrogram. For large datasets we sample rows to keep it readable
    (the full linkage of tens of thousands of points is unreadable anyway).
    """
    Z_input = X
    note = ""
    if X.shape[0] > max_points:
        rng = np.random.RandomState(0)
        idx = rng.choice(X.shape[0], max_points, replace=False)
        Z_input = X[idx]
        note = f" (sampled {max_points} of {X.shape[0]} rows)"
    method = linkage_method if linkage_method in {"ward", "complete", "average", "single"} else "ward"
    Z = linkage(Z_input, method=method)
    plt.figure(figsize=(11, 5))
    dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=90, leaf_font_size=8)
    plt.title(f"Hierarchical dendrogram — {method} linkage{note}")
    plt.xlabel("Sample / cluster index")
    plt.ylabel("Linkage distance")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path
