"""Validate the approach on the REAL UCI "Student Performance" dataset (Cortez & Silva, 2008).

1. Download student.zip from https://archive.ics.uci.edu/dataset/320/student+performance
2. Extract student-mat.csv into the data/ folder
3. Run:   python train_uci.py                 (early prediction: G1/G2 NOT used)
          python train_uci.py --with-grades   (G1 and G2 used -> much easier, higher accuracy)

Target classes from the final grade G3 (0-20 scale):  <10 At-Risk | 10-14 Average | >=15 High
"""
import argparse
import json
import sys
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from config import CLASSES, SEED
from ml_utils import build_preprocessor, compare_classifiers, plot_model_comparison

ap = argparse.ArgumentParser()
ap.add_argument("--file", default="data/student-mat.csv")
ap.add_argument("--with-grades", action="store_true", help="use G1/G2 as inputs")
args = ap.parse_args()

try:
    df = pd.read_csv(args.file, sep=";")
except FileNotFoundError:
    sys.exit(f"File not found: {args.file}\nDownload student.zip from UCI and put student-mat.csv in data/")

df["performance"] = pd.cut(df["G3"], [-1, 9, 14, 20], labels=CLASSES).astype(str)
drop = ["G3", "performance"] + ([] if args.with_grades else ["G1", "G2"])
X = df.drop(columns=drop)
y = df["performance"]
numeric = X.select_dtypes(include="number").columns.tolist()
categorical = [c for c in X.columns if c not in numeric]
print(f"Rows: {len(df)} | features: {X.shape[1]} | mode: "
      f"{'with G1/G2' if args.with_grades else 'early prediction (no G1/G2)'}")
print(y.value_counts().to_string(), "\n")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
pre = build_preprocessor(numeric, categorical)
results, fitted = compare_classifiers(pre, X_train, y_train, X_test, y_test, CLASSES)
best = max(results, key=lambda k: results[k]["cv_accuracy"])
print("\nBest model:", best)
print(classification_report(y_test, fitted[best].predict(X_test), labels=CLASSES))

tag = "with_grades" if args.with_grades else "early"
plot_model_comparison(results, f"outputs_uci/model_comparison_{tag}.png")
json.dump({"best_model": best, "results": results}, open(f"outputs_uci/metrics_{tag}.json", "w"), indent=2)
print(f"Saved outputs_uci/metrics_{tag}.json")
