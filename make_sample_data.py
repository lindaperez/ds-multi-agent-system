"""
Generate a messy synthetic CSV for testing: numeric + categorical features,
3 latent clusters, plus missing values, duplicates, a constant column, an
ID-like column, a high-cardinality column, and outliers.

    python make_sample_data.py            # writes data/dataset.csv
"""

import numpy as np
import pandas as pd

rng = np.random.RandomState(42)
N = 600
centers = np.array([[0, 0], [6, 6], [0, 8]])
labels = rng.randint(0, 3, N)
xy = centers[labels] + rng.randn(N, 2) * 1.1

df = pd.DataFrame({
    "id": np.arange(1000, 1000 + N),                          # ID-like
    "feature_x": xy[:, 0],
    "feature_y": xy[:, 1],
    "income": np.abs(rng.randn(N) * 15000 + 50000 + labels * 12000),  # skewed
    "age": rng.randint(18, 70, N),
    "region": rng.choice(["north", "south", "east", "west"], N),       # categorical
    "segment": np.where(labels == 0, "A", np.where(labels == 1, "B", "C")),
    "user_code": [f"U{rng.randint(0, 100000)}" for _ in range(N)],     # high-cardinality
    "constant_flag": 1,                                                # constant
})

# Inject some real-world mess.
df.loc[rng.choice(N, 40, replace=False), "income"] = np.nan          # missing
df.loc[rng.choice(N, 10, replace=False), "feature_x"] *= 25          # extreme outliers
df = pd.concat([df, df.iloc[:15]], ignore_index=True)                # duplicate rows

df.to_csv("data/dataset.csv", index=False)
print(f"Wrote data/dataset.csv with shape {df.shape}")