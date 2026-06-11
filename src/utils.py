"""
Shared utilities: logging, reproducible seeds, and a process-wide artifact store.

WHY AN ARTIFACT STORE?
----------------------
CrewAI agents communicate through an LLM. You cannot (and must not) shove a
50,000 x 200 numpy matrix or a fitted scikit-learn pipeline through an LLM
context window. Instead, each tool persists heavy artifacts (DataFrames,
matrices, fitted models, metrics) to disk and to an in-memory registry, and
returns only a compact *text summary* to the agent. Downstream tools then load
the artifacts they need by key. This keeps the agents reasoning over summaries
while the real computation stays deterministic and out-of-band.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import random
from typing import Any, Dict

import numpy as np

_LOGGER_NAME = "crew_clustering"


def get_logger() -> logging.Logger:
    """Return a configured, singleton logger."""
    logger = logging.getLogger(_LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def set_global_seed(seed: int) -> None:
    """Make runs reproducible across random, numpy (and anything that reads them)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    get_logger().info("Global random seed set to %s", seed)


class ArtifactStore:
    """
    A tiny in-memory + on-disk key/value store for heavy objects.

    Keys are simple strings (e.g. "raw_df", "transformed_matrix", "kmeans_model").
    The store is a process singleton so every tool sees the same artifacts within
    a single crew run.
    """

    _instance: "ArtifactStore | None" = None

    def __init__(self, base_dir: str = "outputs/_artifacts") -> None:
        self.base_dir = base_dir
        os.makedirs(self.base_dir, exist_ok=True)
        self._mem: Dict[str, Any] = {}
        self.log = get_logger()

    @classmethod
    def instance(cls, base_dir: str = "outputs/_artifacts") -> "ArtifactStore":
        if cls._instance is None:
            cls._instance = ArtifactStore(base_dir)
        return cls._instance

    def put(self, key: str, value: Any, persist: bool = True) -> None:
        self._mem[key] = value
        if persist:
            with open(os.path.join(self.base_dir, f"{key}.pkl"), "wb") as fh:
                pickle.dump(value, fh)
        self.log.debug("Artifact stored: %s", key)

    def get(self, key: str) -> Any:
        if key in self._mem:
            return self._mem[key]
        # Fall back to disk so the store survives across processes if needed.
        disk_path = os.path.join(self.base_dir, f"{key}.pkl")
        if os.path.exists(disk_path):
            with open(disk_path, "rb") as fh:
                value = pickle.load(fh)
            self._mem[key] = value
            return value
        raise KeyError(f"Artifact '{key}' not found. Did an earlier task fail?")

    def has(self, key: str) -> bool:
        if key in self._mem:
            return True
        return os.path.exists(os.path.join(self.base_dir, f"{key}.pkl"))

    def require(self, *keys: str) -> None:
        """Defensive check: raise a clear error if a dependency is missing."""
        missing = [k for k in keys if not self.has(k)]
        if missing:
            raise RuntimeError(
                f"Required artifacts missing: {missing}. "
                "Ensure the upstream task ran successfully before this one."
            )


def save_json(obj: Any, path: str) -> None:
    """Serialize a dict/list to JSON, coercing numpy types."""
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.ndarray,)):
            return o.tolist()
        return str(o)

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=default)
