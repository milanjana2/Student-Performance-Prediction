"""Synthetic student dataset (1000 students) with non-linear effects, noise and missing values.

Replace data/student_data.csv with real data (same columns) or use train_uci.py for the
real UCI Student Performance dataset.
"""
import numpy as np
import pandas as pd
from config import CLASSES, DATA_PATH, SEED

rng = np.random.default_rng(SEED)
N = 1000

df = pd.DataFrame({
    "student_id": [f"S{i:04d}" for i in range(1, N + 1)],
    "gender": rng.choice(["Male", "Female"], N),
    "age": rng.integers(18, 25, N),
    "study_hours_per_day": np.clip(rng.normal(3.5, 1.5, N), 0, 10).round(1),
    "attendance_pct": np.clip(rng.normal(78, 14, N), 30, 100).round(1),
    "previous_cgpa": np.clip(rng.normal(6.8, 1.2, N), 3, 10).round(2),
    "assignment_score": np.clip(rng.normal(70, 15, N), 10, 100).round(1),
    "internal_marks": np.clip(rng.normal(68, 16, N), 10, 100).round(1),
    "sleep_hours": np.clip(rng.normal(6.8, 1.2, N), 3, 10).round(1),
    "mobile_usage_hours": np.clip(rng.normal(4.0, 1.8, N), 0.5, 12).round(1),
    "internet_access": rng.choice(["Yes", "No"], N, p=[0.85, 0.15]),
    "extracurricular": rng.choice(["Yes", "No"], N, p=[0.45, 0.55]),
    "parental_support": rng.choice(["Low", "Medium", "High"], N, p=[0.2, 0.5, 0.3]),
})

support = df["parental_support"].map({"Low": 0, "Medium": 3, "High": 6})
score = (
    2.0 * df["previous_cgpa"] * 10 * 0.2                          # past record
    + 0.20 * df["internal_marks"]
    + 0.12 * df["assignment_score"]
    + 0.12 * df["attendance_pct"] + 5 * (df["attendance_pct"] >= 75)   # threshold effect
    + 12 * (1 - np.exp(-df["study_hours_per_day"] / 2.5))              # diminishing returns
    - 1.3 * np.clip(df["mobile_usage_hours"] - 3, 0, None)             # only heavy use hurts
    - 0.9 * (df["sleep_hours"] - 7.5) ** 2                             # best around 7-8 h
    + 0.15 * df["previous_cgpa"] * df["study_hours_per_day"]           # interaction
    + support + 2 * (df["internet_access"] == "Yes")
    + rng.normal(0, 3.5, N)                                            # real-life randomness
)
df["final_score"] = np.clip(score, 0, 100).round(1)

lo, hi = df["final_score"].quantile([0.30, 0.75])
df["performance"] = pd.cut(df["final_score"], [-1, lo, hi, 101], labels=CLASSES).astype(str)

# ~3% missing values in some columns (the pipeline imputes them)
for col in ["sleep_hours", "assignment_score", "attendance_pct", "parental_support"]:
    df.loc[rng.random(N) < 0.03, col] = np.nan

df.to_csv(DATA_PATH, index=False)
# small file without target for the app's batch-prediction demo
df.sample(25, random_state=SEED).drop(columns=["final_score", "performance"]).to_csv(
    "data/sample_batch.csv", index=False)
print(df["performance"].value_counts())
print("Saved", DATA_PATH, df.shape, "| missing cells:", int(df.isna().sum().sum()))
