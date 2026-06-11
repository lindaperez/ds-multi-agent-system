"""
CrewAI task definitions and execution ordering.

Tasks run sequentially. Although each tool reads its inputs from the shared
ArtifactStore (so heavy data never flows through the LLM), we still wire
`context=[...]` dependencies so CrewAI enforces order and each agent can see the
previous step's text summary when narrating.
"""

from __future__ import annotations

from crewai import Task


def build_tasks(agents: dict) -> list:
    ingestion_task = Task(
        description=(
            "Use your tool to load the configured CSV and produce a data-quality report. "
            "Summarize the dataset shape, column types, and every quality flag (missing "
            "values, duplicates, constant/ID-like/high-cardinality/potential-target columns) "
            "and state which columns should be dropped before clustering. Do NOT treat any "
            "column as a supervised target."
        ),
        expected_output=(
            "A concise data-quality summary listing shape, column types, quality flags, and "
            "recommended columns to drop."
        ),
        agent=agents["data_ingestion"],
    )

    eda_task = Task(
        description=(
            "Use your tool to run EDA on the loaded dataset. Report notable distributions, "
            "outlier-heavy features, high-cardinality categoricals, and highly correlated "
            "(multicollinear) pairs. Recommend which features look useful vs. problematic for "
            "clustering. The eda_summary.md file is written by the tool."
        ),
        expected_output="An EDA narrative highlighting outliers, correlations, and feature recommendations.",
        agent=agents["eda"],
        context=[ingestion_task],
    )

    preprocessing_task = Task(
        description=(
            "Use your tool to build and fit the preprocessing pipeline, dropping the columns "
            "flagged earlier. Report how many numeric/categorical features were kept, the final "
            "matrix shape, whether PCA was applied, and any robustness warnings."
        ),
        expected_output="A summary of preprocessing decisions and the resulting feature-matrix shape.",
        agent=agents["preprocessing"],
        context=[ingestion_task, eda_task],
    )

    kmeans_task = Task(
        description=(
            "Use your tool to run K-Means with elbow + silhouette k-selection, fit the final "
            "model, and report the chosen k, silhouette curve, quality metrics, and cluster sizes."
        ),
        expected_output="A summary of the chosen k, quality metrics, and cluster sizes for K-Means.",
        agent=agents["kmeans"],
        context=[preprocessing_task],
    )

    hierarchical_task = Task(
        description=(
            "Use your tool to run hierarchical clustering, comparing ward/complete/average/single "
            "linkages. Report the selected linkage and k, the metrics, and how the dendrogram "
            "structure looks."
        ),
        expected_output="A summary of the selected linkage, k, metrics, and cluster structure.",
        agent=agents["hierarchical"],
        context=[preprocessing_task],
    )

    evaluation_task = Task(
        description=(
            "Use your tool to compare K-Means and hierarchical results across silhouette, "
            "Davies-Bouldin, and Calinski-Harabasz indices. Recommend the more suitable method "
            "and clearly explain the limitations and trade-offs of each."
        ),
        expected_output="A reasoned recommendation of the better method with metric evidence and caveats.",
        agent=agents["evaluation"],
        context=[kmeans_task, hierarchical_task],
    )

    interpretation_task = Task(
        description=(
            "Use your tool to interpret the recommended clustering: identify the most "
            "distinguishing features, build per-cluster profiles, and propose human-readable "
            "labels with their analytical meaning."
        ),
        expected_output="Cluster profiles with distinguishing features and proposed labels.",
        agent=agents["interpretation"],
        context=[evaluation_task],
    )

    report_task = Task(
        description=(
            "Use your tool to compile the final clustering_report.md and export "
            "clustered_output.csv. Confirm every required artifact (report, clustered CSV, "
            "metrics CSV, profiles CSV, and all plots) was produced."
        ),
        expected_output="Confirmation that the final report and all artifacts were written, with their paths.",
        agent=agents["report"],
        context=[ingestion_task, eda_task, preprocessing_task, kmeans_task,
                 hierarchical_task, evaluation_task, interpretation_task],
    )

    return [ingestion_task, eda_task, preprocessing_task, kmeans_task,
            hierarchical_task, evaluation_task, interpretation_task, report_task]