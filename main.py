"""
Entry point for the CrewAI unsupervised-clustering system.

Two run modes:
  * crew  (default): full CrewAI orchestration — agents reason and call tools.
                     Requires an LLM API key (e.g. OPENAI_API_KEY).
  * direct          : runs the same tools sequentially WITHOUT any LLM. Useful
                     for CI, offline runs, debugging, and verifying the analysis
                     independently of the agents.

Usage:
    python main.py --csv data/dataset.csv --out outputs
    python main.py --csv data/dataset.csv --pca --mode direct
"""

from __future__ import annotations

import argparse
import sys

from config import Config
from src.utils import set_global_seed, get_logger, ArtifactStore
from src.tools import build_tools

log = get_logger()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CrewAI unsupervised clustering system")
    p.add_argument("--csv", help="Path to the input CSV", default=None)
    p.add_argument("--out", help="Output directory", default=None)
    p.add_argument("--sep", help="CSV separator (default: auto-detect)", default=None)
    p.add_argument("--seed", type=int, default=None, help="Random seed")
    p.add_argument("--pca", action="store_true", help="Cluster on PCA-reduced features")
    p.add_argument("--kmax", type=int, default=None, help="Max k to consider")
    p.add_argument("--mode", choices=["crew", "direct"], default="crew",
                   help="crew = full CrewAI agents; direct = run tools without an LLM")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config.from_env()
    if args.csv:
        cfg.csv_path = args.csv
    if args.out:
        cfg.output_dir = args.out
    if args.sep is not None:
        cfg.csv_sep = args.sep
    if args.seed is not None:
        cfg.random_seed = args.seed
    if args.pca:
        cfg.use_pca_for_clustering = True
    if args.kmax is not None:
        cfg.kmeans_k_max = args.kmax
        cfg.hierarchical_k_max = args.kmax
    cfg.__post_init__()  # ensure output dir exists after overrides
    return cfg


def run_direct(cfg: Config) -> None:
    """Run the pipeline deterministically, bypassing the LLM. Same tools, same outputs."""
    tools = build_tools(cfg)
    order = ["ingestion", "eda", "preprocessing", "kmeans",
             "hierarchical", "evaluation", "interpretation", "reporting"]
    for name in order:
        log.info("=== Running stage: %s ===", name)
        result = tools[name]._run()
        log.info("%s ->\n%s", name, result)
    log.info("Direct run complete. Artifacts in %s", cfg.output_dir)


def run_crew(cfg: Config) -> None:
    """Run the full CrewAI crew (sequential)."""
    try:
        from crewai import Crew, Process
    except ImportError:
        log.error("crewai is not installed. `pip install crewai` or use --mode direct.")
        sys.exit(1)

    from src.agents import build_agents
    from src.tasks import build_tasks

    tools = build_tools(cfg)
    agents = build_agents(tools, cfg)
    tasks = build_tasks(agents)

    crew = Crew(
        agents=list(agents.values()),
        tasks=tasks,
        process=Process.sequential,
        verbose=cfg.crew_verbose,
    )
    log.info("Launching CrewAI crew over %s", cfg.csv_path)
    result = crew.kickoff()
    log.info("Crew finished.\n%s", result)


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    set_global_seed(cfg.random_seed)
    # Reset the artifact store to the configured output dir.
    ArtifactStore._instance = None
    ArtifactStore.instance(base_dir=cfg.path("_artifacts"))

    log.info("Config: csv=%s out=%s pca=%s seed=%s mode=%s",
             cfg.csv_path, cfg.output_dir, cfg.use_pca_for_clustering, cfg.random_seed, args.mode)

    try:
        if args.mode == "direct":
            run_direct(cfg)
        else:
            run_crew(cfg)
    except (FileNotFoundError, ValueError) as exc:
        log.error("Run aborted: %s", exc)
        sys.exit(2)


if __name__ == "__main__":
    main()