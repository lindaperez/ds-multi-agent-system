<p align="center">
  <img src="docs/assets/title.png" alt="CrewAI Clustering Minds — A Multi-Agent System for Unsupervised Clustering & Cluster Interpretation" width="820">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-2d3e50?style=flat&labelColor=eef3f8&color=dbe6f0" alt="Python">
  <img src="https://img.shields.io/badge/CrewAI-0.70+-2d3e50?style=flat&labelColor=eef3f8&color=dfeae2" alt="CrewAI">
  <img src="https://img.shields.io/badge/scikit--learn-1.3+-2d3e50?style=flat&labelColor=eef3f8&color=e6e2f0" alt="scikit-learn">
  <img src="https://img.shields.io/badge/pandas-2.0+-2d3e50?style=flat&labelColor=eef3f8&color=dbe6f0" alt="pandas">
  <img src="https://img.shields.io/badge/SciPy-1.10+-2d3e50?style=flat&labelColor=eef3f8&color=dfeae2" alt="SciPy">
  <img src="https://img.shields.io/badge/matplotlib-3.7+-2d3e50?style=flat&labelColor=eef3f8&color=e6e2f0" alt="matplotlib">
  <img src="https://img.shields.io/badge/seaborn-0.12+-2d3e50?style=flat&labelColor=eef3f8&color=dbe6f0" alt="seaborn">
  <img src="https://img.shields.io/badge/LLM-gpt--4o--mini-2d3e50?style=flat&labelColor=eef3f8&color=e6e2f0" alt="LLM">
  <img src="https://img.shields.io/badge/License-MIT-2d3e50?style=flat&labelColor=eef3f8&color=f0ebe0" alt="License">
</p>

## Overview

CrewAI Clustering Minds is a multi-agent data-science pipeline that takes an arbitrary tabular CSV and answers one question end-to-end: **what natural groups exist in this data, and which clustering method describes them best?** It ingests the file, profiles its data quality, runs exploratory analysis, builds a reproducible preprocessing pipeline, fits and compares **K-Means** and **hierarchical** clustering, interprets the winning clusters, and compiles a complete, honest report.

The work is divided across **eight specialized [CrewAI](https://github.com/crewAIInc/crewAI) agents**, each owning exactly one stage of the pipeline and holding exactly one tool. Heavy data — DataFrames, feature matrices, fitted models — never flows through the LLM. It is parked in a shared **ArtifactStore**, and agents reason only over compact text summaries. The numerical work stays deterministic and seeded; the LLM orchestrates and narrates.

The platform supports two interchangeable run modes from a single codebase:

- **Crew mode** *(default)* — full CrewAI orchestration where agents reason and call tools via an LLM backend
- **Direct mode** — runs the identical tool logic sequentially **without any LLM**, for CI, offline runs, and deterministic verification

Both modes execute the same tools and produce the same artifacts; only the orchestration differs.

## Core Architecture

The platform follows a layered separation of concerns where:

- **The orchestration layer** (`agents.py`, `tasks.py`, `tools.py`) wires CrewAI agents to tasks and tools, enforcing single-responsibility scoping with `allow_delegation=False` so no agent re-delegates work
- **The deterministic analysis core** (`ingestion.py`, `eda.py`, `preprocessing.py`, `clustering.py`, `interpretation.py`, `reporting.py`) holds all pure pandas / scikit-learn / scipy computation, callable with or without an LLM
- **The shared state layer** (`utils.ArtifactStore`, `config.Config`) carries heavy artifacts by key and centralizes every tunable heuristic

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'Segoe UI, Helvetica, Arial, sans-serif','fontSize':'13px','primaryTextColor':'#2d3e50','lineColor':'#8aa1b5','clusterBkg':'#f4f7fa','clusterBorder':'#c8d4e0'}}}%%
flowchart TB
    CSV[("data/dataset.csv")] --> M

    subgraph L1["🎬 Orchestration Layer"]
        M["main.py"] --> CR["Crew · sequential process"]
        CR --> AG["agents.py — 8 Agents"]
        CR --> TK["tasks.py — 8 Tasks + context DAG"]
        CR --> TL["tools.py — 8 BaseTool wrappers"]
    end

    subgraph L2["⚙️ Deterministic Analysis Core"]
        ING["ingestion.py"]
        EDA["eda.py"]
        PRE["preprocessing.py"]
        CLU["clustering.py"]
        INT["interpretation.py"]
        REP["reporting.py"]
    end

    subgraph L3["🗄️ Shared State Layer"]
        AS[("ArtifactStore<br/>in-memory dict + .pkl on disk")]
        CFG["Config — tunable heuristics"]
    end

    TL --> L2
    L2 <--> AS
    L2 --> CFG
    L2 --> OUT[("report · clustered CSV · metrics · profiles · plots")]

    classDef orch fill:#dbe6f0,stroke:#7a9bbb,color:#23364a
    classDef core fill:#dfeae2,stroke:#8ab39a,color:#26402f
    classDef state fill:#e6e2f0,stroke:#a99ec9,color:#352b4a
    classDef io fill:#f0ebe0,stroke:#c9b88a,color:#4a3f23
    class M,CR,AG,TK,TL orch
    class ING,EDA,PRE,CLU,INT,REP core
    class AS,CFG state
    class CSV,OUT io
```

### The crew

Agents run sequentially under `Process.sequential`. K-Means and Hierarchical depend only on preprocessing and are independent siblings; the Evaluation Judge is the decision point that picks the winning method, and the Reporting Lead pulls context from every prior stage.

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'Segoe UI, Helvetica, Arial, sans-serif','fontSize':'13px','primaryTextColor':'#2d3e50','lineColor':'#8aa1b5'}}}%%
flowchart TD
    A1["🧹 Data Ingestion Specialist"] --> A2["📊 Exploratory Data Analyst"]
    A2 --> A3["🔧 Preprocessing Engineer"]
    A3 --> A4["🔵 K-Means Scientist"]
    A3 --> A5["🌳 Hierarchical Scientist"]
    A4 --> A6["⚖️ Evaluation Judge"]
    A5 --> A6
    A6 --> A7["🏷️ Interpretation Analyst"]
    A7 --> A8["📝 Reporting Lead"]
    A8 --> OUT[("clustering_report.md + artifacts")]

    classDef agent fill:#dbe6f0,stroke:#7a9bbb,color:#23364a
    classDef model fill:#dfeae2,stroke:#8ab39a,color:#26402f
    classDef judge fill:#e6e2f0,stroke:#a99ec9,color:#352b4a
    classDef io fill:#f0ebe0,stroke:#c9b88a,color:#4a3f23
    class A1,A2,A3,A8 agent
    class A4,A5 model
    class A6,A7 judge
    class OUT io
```

### Agent communication

Agents never message each other directly. They communicate over two channels: a **text channel** (each task's `context=[...]` exposes the previous step's summary to the LLM) and a **data channel** (the real numbers move through the ArtifactStore, out of band). The anatomy of a single tool call:

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'Segoe UI, Helvetica, Arial, sans-serif','fontSize':'13px','actorBkg':'#e7eef5','actorBorder':'#9fb8d0','actorTextColor':'#27384a','signalColor':'#7a8a99','signalTextColor':'#2d3e50','labelBoxBkgColor':'#eef3f8','labelTextColor':'#2d3e50','noteBkgColor':'#f0ebe0','noteBorderColor':'#c9b88a','noteTextColor':'#4a3f23'}}}%%
sequenceDiagram
    participant A as Agent (LLM)
    participant T as Tool._run()
    participant S as ArtifactStore
    participant D as Disk (outputs/)

    A->>T: invoke tool (reasoning)
    T->>S: get(dependencies) / require(...)
    S-->>T: artifacts (df, matrix, model)
    Note over T: heavy computation<br/>numpy · scikit-learn · scipy
    T->>S: put(result)
    T->>D: write plots / CSVs
    T-->>A: short text summary (≤ 1500 chars)
    Note over A: agent narrates, never sees raw data
```

## Technical Foundation

The system runs on Python 3.10+ with CrewAI for orchestration and a scikit-learn / pandas / scipy core. The LLM integration uses a configurable backend (default `gpt-4o-mini`) that drives only reasoning and narration — never the math. Clustering is strictly unsupervised: model selection relies on internal validity indices (silhouette, Davies-Bouldin, Calinski-Harabasz) and never assumes ground-truth labels.

Key implementation patterns include:

- **Single-responsibility agents** — one agent, one goal, one tool; `allow_delegation=False` keeps each focused
- **Out-of-band heavy data** — tools persist matrices and fitted models to the ArtifactStore and return only short JSON summaries, keeping the LLM context light
- **Deterministic dual-mode execution** — the same `Tool._run()` logic powers both `crew` and `direct` modes, so results are reproducible and CI-friendly
- **Fail-fast dependency checks** — `ArtifactStore.require(*keys)` raises a clear error if an upstream task failed, instead of a cryptic `KeyError` deep in the math
- **Evidence-based model selection** — deterministic scoring across three validity indices decides the recommended clustering method

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'Segoe UI, Helvetica, Arial, sans-serif','fontSize':'13px','primaryTextColor':'#2d3e50','lineColor':'#8aa1b5','clusterBkg':'#f4f7fa','clusterBorder':'#c8d4e0'}}}%%
flowchart LR
    subgraph ORCH["Orchestration"]
        C["CrewAI"]
        L["LLM · gpt-4o-mini"]
    end
    subgraph DATA["Data / ML"]
        P["pandas"]
        N["numpy"]
        SK["scikit-learn"]
        SP["scipy"]
    end
    subgraph VIZ["Visualization"]
        MP["matplotlib"]
        SB["seaborn"]
    end

    classDef orch fill:#dbe6f0,stroke:#7a9bbb,color:#23364a
    classDef data fill:#dfeae2,stroke:#8ab39a,color:#26402f
    classDef viz fill:#e6e2f0,stroke:#a99ec9,color:#352b4a
    class C,L orch
    class P,N,SK,SP data
    class MP,SB viz
```

## Agents, Tasks &amp; Tools

Eight agents, each a `role → goal → backstory → [one tool]` triple. The table maps every agent to its tool and the artifacts it reads and writes.

| # | Agent (role) | Tool | Reads | Writes | Files on disk |
|---|--------------|------|-------|--------|---------------|
| 1 | **Data Ingestion Specialist** | `data_ingestion_tool` | *(reads CSV)* | `raw_df`, `quality_report` | `data_quality_report.json` |
| 2 | **Exploratory Data Analyst** | `eda_tool` | `raw_df` | `eda_result` | `eda_summary.md`, `plot_missingness.png`, `plot_correlation_heatmap.png` |
| 3 | **Feature Engineering &amp; Preprocessing Engineer** | `preprocessing_tool` | `raw_df`, `quality_report` | `preprocess_result` | — |
| 4 | **K-Means Clustering Scientist** | `kmeans_tool` | `preprocess_result` | `kmeans_sweep`, `kmeans_result` | `plot_elbow.png`, `plot_silhouette.png`, `plot_pca_kmeans.png` |
| 5 | **Hierarchical Clustering Scientist** | `hierarchical_tool` | `preprocess_result` | `hierarchical_result` | `plot_dendrogram.png`, `plot_pca_hierarchical.png` |
| 6 | **Cluster Evaluation Judge** | `evaluation_tool` | `kmeans_result`, `hierarchical_result` | `evaluation_result` | `cluster_metrics.csv` |
| 7 | **Cluster Interpretation Analyst** | `interpretation_tool` | `evaluation_result`, `preprocess_result`, `raw_df` | `interpretation_result` | `cluster_profiles.csv`, `plot_cluster_feature_comparison.png` |
| 8 | **Reporting Lead** | `reporting_tool` | *all of the above* | — | `clustering_report.md`, `clustered_output.csv` |

<details open>
<summary><b>1. Data Ingestion Specialist</b></summary>

- **Goal** — load the CSV reliably, infer column types, and surface every data-quality issue (missing values, duplicates, constant / ID-like / high-cardinality / potential-target columns) before any modeling begins.
- **Backstory** — *a meticulous data engineer who has been burned by silently malformed CSVs and now validates everything up front.*
- **Task** — produce a data-quality report and state which columns to drop; never treat any column as a supervised target.
- **Tool** — `data_ingestion_tool`: loads the CSV, infers types, flags quality issues, stores the raw DataFrame.
</details>

<details>
<summary><b>2. Exploratory Data Analyst</b></summary>

- **Goal** — characterize distributions, outliers, cardinality, and correlations; recommend useful vs. problematic features for clustering.
- **Backstory** — *a statistician who believes no model should be trained before the data is understood, and who distrusts features that leak or dominate.*
- **Task** — report distributions, outlier-heavy features, high-cardinality categoricals, and multicollinear pairs.
- **Tool** — `eda_tool`: summary statistics, outliers, correlation/multicollinearity; saves missingness and correlation-heatmap plots plus `eda_summary.md`.
</details>

<details>
<summary><b>3. Feature Engineering &amp; Preprocessing Engineer</b></summary>

- **Goal** — produce a clean, scaled, encoded feature matrix suitable for distance-based clustering; drop unsuitable columns; optionally apply PCA.
- **Backstory** — *an ML engineer who knows that for unsupervised learning the preprocessing pipeline is the model, and builds reproducible scikit-learn pipelines.*
- **Task** — fit the pipeline, drop flagged columns, report kept feature counts and final matrix shape.
- **Tool** — `preprocessing_tool`: impute → robust-scale → one-hot encode → optional PCA, producing the transformed feature matrix.
</details>

<details>
<summary><b>4. K-Means Clustering Scientist</b></summary>

- **Goal** — select a sensible *k* via elbow + silhouette analysis, fit the final K-Means model, and report cluster quality.
- **Backstory** — *a clustering practitioner who treats k-selection as a diagnostic, not a guess, and always inspects centroids and cluster balance.*
- **Task** — sweep *k*, pick the best, fit, report metrics and cluster sizes.
- **Tool** — `kmeans_tool`: elbow + silhouette k-selection; saves elbow, silhouette, and PCA-cluster plots.
</details>

<details>
<summary><b>5. Hierarchical Clustering Scientist</b></summary>

- **Goal** — compare linkage strategies, choose a reasonable cut, and describe the nested cluster structure via a dendrogram.
- **Backstory** — *a researcher who appreciates that hierarchical methods reveal structure flat clustering hides, and who picks linkage by evidence.*
- **Task** — compare `ward / complete / average / single` linkages; report the selected linkage, *k*, and structure.
- **Tool** — `hierarchical_tool`: picks the best `(linkage, k)` by silhouette; saves a dendrogram and PCA-cluster plot.
</details>

<details>
<summary><b>6. Cluster Evaluation Judge</b></summary>

- **Goal** — objectively compare both methods using internal validity indices and recommend the more suitable one, explaining each method's limitations.
- **Backstory** — *a skeptical reviewer who trusts metrics over intuition and always names the trade-offs behind a recommendation.*
- **Task** — compare on silhouette, Davies-Bouldin, and Calinski-Harabasz; recommend and justify.
- **Tool** — `evaluation_tool`: deterministic scoring → `recommended_method`; writes `cluster_metrics.csv`.
</details>

<details>
<summary><b>7. Cluster Interpretation Analyst</b></summary>

- **Goal** — explain what each cluster means: distinguishing features, profile vs. population, and a human-readable label.
- **Backstory** — *a translator between math and business who turns cluster ids into stories stakeholders can act on.*
- **Task** — identify the most distinguishing features, build per-cluster profiles, and propose labels.
- **Tool** — `interpretation_tool`: profiles and auto-labels the recommended method's clusters; writes `cluster_profiles.csv` and the feature-comparison chart.
</details>

<details>
<summary><b>8. Reporting Lead</b></summary>

- **Goal** — compile a complete, honest report (data quality, preprocessing, methodology, metrics, profiles, limitations, next steps) and export all artifacts.
- **Backstory** — *a technical writer who insists that an analysis no one can read or reproduce is worthless.*
- **Task** — compile `clustering_report.md`, export `clustered_output.csv`, and confirm every artifact exists.
- **Tool** — `reporting_tool`: merges every prior result into the final report and clustered CSV (original data + both label sets).
</details>

## Data Model

The `ArtifactStore` (`src/utils.py`) is a process-wide singleton — an in-memory dict backed by pickled `.pkl` files in `outputs/_artifacts/`. Each tool `put`s its output under a stable key; downstream tools `require` and `get` what they need. The in-memory layer is fast within a run; the on-disk layer lets the store survive across processes, so `crew` and `direct` modes are interchangeable and failed runs remain inspectable.

The `context=[...]` wiring in `src/tasks.py` enforces this execution DAG:

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'Segoe UI, Helvetica, Arial, sans-serif','fontSize':'13px','primaryTextColor':'#2d3e50','lineColor':'#8aa1b5'}}}%%
flowchart TD
    ingestion --> eda --> preprocessing
    preprocessing --> kmeans
    preprocessing --> hierarchical
    kmeans --> evaluation
    hierarchical --> evaluation
    evaluation --> interpretation --> report
    ingestion -. context .-> report
    eda -. context .-> report
    preprocessing -. context .-> report
    kmeans -. context .-> report
    hierarchical -. context .-> report
    evaluation -. context .-> report

    classDef stage fill:#dbe6f0,stroke:#7a9bbb,color:#23364a
    classDef model fill:#dfeae2,stroke:#8ab39a,color:#26402f
    classDef judge fill:#e6e2f0,stroke:#a99ec9,color:#352b4a
    classDef io fill:#f0ebe0,stroke:#c9b88a,color:#4a3f23
    class ingestion,eda,preprocessing stage
    class kmeans,hierarchical model
    class evaluation,interpretation judge
    class report io
```

| Task | `context=[...]` dependencies |
|------|------------------------------|
| `ingestion_task` | — |
| `eda_task` | `ingestion` |
| `preprocessing_task` | `ingestion`, `eda` |
| `kmeans_task` | `preprocessing` |
| `hierarchical_task` | `preprocessing` |
| `evaluation_task` | `kmeans`, `hierarchical` |
| `interpretation_task` | `evaluation` |
| `report_task` | **all seven** prior tasks |

## Installation

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) generate a synthetic dataset to test against
python make_sample_data.py
```

Crew mode requires an LLM backend — set the matching API key in your environment (`OPENAI_API_KEY` by default, or configure another provider per the CrewAI docs). Choose the model with the `LLM_MODEL` environment variable (defaults to `gpt-4o-mini`). Direct mode needs no key.

## Usage

```bash
# Full multi-agent crew (requires an LLM API key)
python main.py --csv data/dataset.csv --out outputs

# Deterministic, no-LLM run — same tools, same outputs (ideal for CI / debugging)
python main.py --csv data/dataset.csv --mode direct

# Cluster on PCA-reduced features, capping k at 6
python main.py --csv data/dataset.csv --pca --kmax 6
```

| Flag | Description | Default |
|------|-------------|---------|
| `--csv` | Path to the input CSV | `data/dataset.csv` |
| `--out` | Output directory | `outputs` |
| `--sep` | CSV separator | auto-detect |
| `--seed` | Random seed | `42` |
| `--pca` | Cluster on PCA-reduced features | off |
| `--kmax` | Max *k* to consider | `10` |
| `--mode` | `crew` (agents) or `direct` (no LLM) | `crew` |

### Outputs

Everything lands in `outputs/`:

| Artifact | Produced by | Description |
|----------|-------------|-------------|
| `clustering_report.md` | Reporting | The full narrative report |
| `eda_summary.md` | EDA | Data-quality + EDA narrative |
| `clustered_output.csv` | Reporting | Original data + K-Means &amp; hierarchical labels |
| `cluster_metrics.csv` | Evaluation | Both methods' validity indices |
| `cluster_profiles.csv` | Interpretation | Per-cluster profiles + auto-labels |
| `plot_missingness.png` | EDA | Missing-value map |
| `plot_correlation_heatmap.png` | EDA | Feature correlation heatmap |
| `plot_elbow.png` | K-Means | Elbow curve for k-selection |
| `plot_silhouette.png` | K-Means | Silhouette sweep across k |
| `plot_pca_kmeans.png` | K-Means | K-Means clusters in 2D PCA space |
| `plot_dendrogram.png` | Hierarchical | Linkage dendrogram |
| `plot_cluster_feature_comparison.png` | Interpretation | Feature profiles across clusters |
| `data_quality_report.json` | Ingestion | Machine-readable quality flags |
| `_artifacts/*.pkl` | All tools | Pickled intermediate artifacts |

## Configuration

Every tunable heuristic lives in `config.py` and can be overridden by an environment variable of the same name (uppercased).

| Setting | Default | Purpose |
|---------|---------|---------|
| `random_seed` | `42` | Reproducibility across `random` + `numpy` |
| `id_like_unique_ratio` | `0.95` | Drop columns whose unique-value share exceeds this (ID-like) |
| `high_cardinality_threshold` | `50` | Flag categoricals above this cardinality |
| `drop_column_missing_frac` | `0.6` | Drop columns missing more than this fraction |
| `high_correlation_threshold` | `0.9` | Report multicollinearity above this |
| `clip_outliers` | `True` | Winsorize numeric features to `clip_quantiles` before scaling so extreme values can't dominate clustering |
| `clip_quantiles` | `(0.01, 0.99)` | Lower/upper quantile bounds for clipping |
| `use_pca_for_clustering` | `False` | Cluster in PCA space instead of raw features |
| `kmeans_k_min / k_max` | `2 / 10` | K-Means search range (auto-clamped to `n−1`) |
| `hierarchical_linkages` | `ward, complete, average, single` | Linkages compared |
| `min_samples_for_clustering` | `20` | Below this, clustering is flagged unreliable |
| `llm_model` | `gpt-4o-mini` | Agent reasoning model (`LLM_MODEL` env var) |

```bash
# Example: override via environment
RANDOM_SEED=7 USE_PCA_FOR_CLUSTERING=true LLM_MODEL=gpt-4o python main.py
```

## Project Structure

```
crewai_clustering/
├── main.py                 # entry point — crew | direct run modes, CLI args
├── config.py               # all tunable heuristics; env-overridable Config
├── make_sample_data.py     # generates a synthetic dataset for testing
├── requirements.txt
│
├── src/
│   ├── agents.py           # build_agents()  — 8 CrewAI Agents
│   ├── tasks.py            # build_tasks()   — 8 Tasks + context DAG
│   ├── tools.py            # build_tools()   — 8 BaseTool wrappers
│   │
│   ├── ingestion.py        # load_csv + quality_report
│   ├── eda.py              # run_eda (stats, outliers, correlation)
│   ├── preprocessing.py    # impute / scale / encode / PCA pipeline
│   ├── clustering.py       # K-Means, hierarchical, metrics, all plots
│   ├── interpretation.py   # cluster profiling + auto-labels
│   ├── reporting.py        # markdown report + CSV exports
│   └── utils.py            # ArtifactStore, logging, seeding
│
├── data/
│   └── dataset.csv         # input
│
└── outputs/                # all generated artifacts
```

## Roadmap

- Add density-based (DBSCAN / HDBSCAN) and Gaussian-mixture agents as additional clustering scientists
- Support multi-file / database ingestion sources beyond a single CSV
- Persist run metadata for cross-run comparison and experiment tracking
- Optional HTML / PDF export of the final report alongside markdown

## Notes on Production Readiness

This project is built for learning and reproducible experimentation. Before production use, consider: securing the LLM API key via a secrets manager, adding schema validation and size limits on uploaded CSVs, sandboxing the pickle-based ArtifactStore (pickles are not safe to load from untrusted sources), and adding automated tests around the deterministic `direct` mode as a regression baseline.

## License

Released under the MIT License.

---

<div align="center"><sub>Deterministic math underneath · LLM reasoning on top · heavy data never touches the context window.</sub></div>