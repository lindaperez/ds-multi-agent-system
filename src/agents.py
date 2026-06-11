"""
CrewAI agent definitions.

Each agent owns one stage of the pipeline and is given exactly the tool it needs.
Agents are deliberately scoped narrowly (single responsibility) so the crew is
easy to reason about and extend. `allow_delegation=False` keeps each agent
focused on its own tool rather than re-delegating work.
"""

from __future__ import annotations

from crewai import Agent


def build_agents(tools: dict, cfg) -> dict:
    common = dict(llm=cfg.llm_model, verbose=cfg.crew_verbose, allow_delegation=False)

    data_ingestion_agent = Agent(
        role="Data Ingestion Specialist",
        goal=("Load the CSV reliably, infer column types, and surface every data-quality "
              "issue (missing values, duplicates, constant/ID-like/high-cardinality/"
              "potential-target columns) before any modeling begins."),
        backstory=("A meticulous data engineer who has been burned by silently malformed "
                   "CSVs too many times and now validates everything up front."),
        tools=[tools["ingestion"]],
        **common,
    )

    eda_agent = Agent(
        role="Exploratory Data Analyst",
        goal=("Characterize distributions, outliers, cardinality, and correlations, and "
              "recommend which features are useful or problematic for clustering."),
        backstory=("A statistician who believes no model should be trained before the data "
                   "is understood, and who distrusts features that leak or dominate."),
        tools=[tools["eda"]],
        **common,
    )

    preprocessing_agent = Agent(
        role="Feature Engineering & Preprocessing Engineer",
        goal=("Produce a clean, scaled, encoded feature matrix suitable for distance-based "
              "clustering, dropping unsuitable columns and optionally applying PCA."),
        backstory=("An ML engineer who knows that for unsupervised learning the preprocessing "
                   "pipeline is the model, and builds reproducible scikit-learn pipelines."),
        tools=[tools["preprocessing"]],
        **common,
    )

    kmeans_agent = Agent(
        role="K-Means Clustering Scientist",
        goal=("Select a sensible number of clusters via the elbow method and silhouette "
              "analysis, fit the final K-Means model, and report cluster quality."),
        backstory=("A clustering practitioner who treats k-selection as a diagnostic, not a "
                   "guess, and always inspects centroids and cluster balance."),
        tools=[tools["kmeans"]],
        **common,
    )

    hierarchical_agent = Agent(
        role="Hierarchical Clustering Scientist",
        goal=("Compare linkage strategies, choose a reasonable cut, and describe the nested "
              "cluster structure via a dendrogram."),
        backstory=("A researcher who appreciates that hierarchical methods reveal structure "
                   "that flat clustering hides, and who picks linkage by evidence."),
        tools=[tools["hierarchical"]],
        **common,
    )

    evaluation_agent = Agent(
        role="Cluster Evaluation Judge",
        goal=("Objectively compare the two clustering methods using internal validity indices "
              "and recommend the more suitable one, explaining each method's limitations."),
        backstory=("A skeptical reviewer who trusts metrics over intuition and always names "
                   "the trade-offs behind a recommendation."),
        tools=[tools["evaluation"]],
        **common,
    )

    interpretation_agent = Agent(
        role="Cluster Interpretation Analyst",
        goal=("Explain what each cluster means: which features distinguish it, how its profile "
              "differs from the population, and a human-readable label."),
        backstory=("A translator between math and business who turns cluster ids into stories "
                   "stakeholders can act on."),
        tools=[tools["interpretation"]],
        **common,
    )

    report_agent = Agent(
        role="Reporting Lead",
        goal=("Compile a complete, honest report covering data quality, preprocessing, "
              "methodology, metrics, cluster profiles, limitations, and next steps, and export "
              "all artifacts."),
        backstory=("A technical writer who insists that an analysis no one can read or "
                   "reproduce is worthless."),
        tools=[tools["reporting"]],
        **common,
    )

    return {
        "data_ingestion": data_ingestion_agent,
        "eda": eda_agent,
        "preprocessing": preprocessing_agent,
        "kmeans": kmeans_agent,
        "hierarchical": hierarchical_agent,
        "evaluation": evaluation_agent,
        "interpretation": interpretation_agent,
        "report": report_agent,
    }