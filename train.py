"""Train + evaluate classification and regression models, explain them, save everything.

Run:  python generate_data.py  then  python train.py
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report, mean_absolute_error,
                             mean_squared_error, r2_score, roc_curve, auc, accuracy_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_score,
                                     learning_curve, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize
from config import (CATEGORICAL, CLASSES, CLASSIFIER_PATH, DATA_PATH, FEATURES, NUMERIC,
                    REGRESSOR_PATH, SEED)
from ml_utils import (GRIDS, build_preprocessor, candidate_classifiers, compare_classifiers,
                      plot_model_comparison)

df = pd.read_csv(DATA_PATH)
X = df[FEATURES]
y = df["performance"]
y_score = df["final_score"]          # only used by the regression model (never as an input)

# ---------------- EDA plots ----------------
df["performance"].value_counts().reindex(CLASSES).plot(
    kind="bar", color=["#d9534f", "#f0ad4e", "#5cb85c"], title="Class Distribution")
plt.ylabel("Students"); plt.xticks(rotation=0); plt.tight_layout()
plt.savefig("outputs/class_distribution.png", dpi=150); plt.close()

corr = df[NUMERIC + ["final_score"]].corr()
fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_yticks(range(len(corr)))
ax.set_xticklabels(corr.columns, rotation=60, ha="right"); ax.set_yticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im); ax.set_title("Correlation Heatmap"); plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png", dpi=150); plt.close()

# ---------------- Classification ----------------
X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
    X, y, y_score, test_size=0.2, stratify=y, random_state=SEED)
pre = build_preprocessor(NUMERIC, CATEGORICAL)

print("== Classification ==")
results, fitted = compare_classifiers(pre, X_train, y_train, X_test, y_test, CLASSES)
plot_model_comparison(results, "outputs/model_comparison.png")
pd.DataFrame(results).T.to_csv("outputs/model_comparison.csv")

best_name = max(results, key=lambda k: results[k]["cv_accuracy"])
print("\nBest base model:", best_name)
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
grid = GRIDS[best_name]
if grid:
    gs = GridSearchCV(Pipeline([("pre", pre), ("clf", candidate_classifiers()[best_name])]),
                      grid, cv=skf, scoring="accuracy", n_jobs=-1)
    gs.fit(X_train, y_train)
    final, best_params = gs.best_estimator_, gs.best_params_
else:
    final, best_params = fitted[best_name], {}
print("Best params:", best_params)

pred = final.predict(X_test)
proba = final.predict_proba(X_test)
report = classification_report(y_test, pred, labels=CLASSES)
print("\nFinal test report:\n", report)
open("outputs/classification_report.txt", "w").write(report)

# confusion matrix (counts + normalised)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=CLASSES, cmap="Blues", ax=axes[0])
axes[0].set_title("Confusion Matrix (counts)")
ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=CLASSES, cmap="Blues",
                                        normalize="true", values_format=".2f", ax=axes[1])
axes[1].set_title("Confusion Matrix (normalised)")
plt.suptitle(f"{best_name}"); plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=150); plt.close()

# ROC curves (one-vs-rest)
yb = label_binarize(y_test, classes=list(final.classes_))
plt.figure(figsize=(6.5, 5))
aucs = {}
for i, c in enumerate(final.classes_):
    fpr, tpr, _ = roc_curve(yb[:, i], proba[:, i])
    aucs[c] = round(float(auc(fpr, tpr)), 3)
    plt.plot(fpr, tpr, label=f"{c} (AUC={aucs[c]:.2f})")
plt.plot([0, 1], [0, 1], "k--", lw=1); plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate"); plt.title("ROC Curves (one-vs-rest)")
plt.legend(); plt.tight_layout(); plt.savefig("outputs/roc_curves.png", dpi=150); plt.close()

# permutation importance on ORIGINAL features (works for every model type)
pi = permutation_importance(final, X_test, y_test, n_repeats=15, random_state=SEED, scoring="accuracy")
imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values()
imp.plot(kind="barh", xerr=pd.Series(pi.importances_std, index=FEATURES)[imp.index],
         figsize=(8, 5.5), color="teal", title="Permutation Feature Importance (drop in accuracy)")
plt.tight_layout(); plt.savefig("outputs/feature_importance.png", dpi=150); plt.close()
imp.sort_values(ascending=False).round(4).to_csv("outputs/feature_importance.csv", header=["importance"])

# learning curve (is the model under/over-fitting?)
sizes, tr, va = learning_curve(final, X_train, y_train, cv=skf, scoring="accuracy",
                               train_sizes=np.linspace(0.2, 1.0, 6), n_jobs=-1)
plt.figure(figsize=(7, 4.6))
plt.plot(sizes, tr.mean(1), "o-", label="Training accuracy")
plt.plot(sizes, va.mean(1), "o-", label="Cross-validation accuracy")
plt.xlabel("Training examples"); plt.ylabel("Accuracy"); plt.title("Learning Curve")
plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig("outputs/learning_curve.png", dpi=150); plt.close()

# ---------------- Regression (exact score) ----------------
print("\n== Regression (final score) ==")
regs = {"Ridge": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=SEED),
        "Gradient Boosting": GradientBoostingRegressor(random_state=SEED)}
reg_results, reg_fitted = {}, {}
for name, r in regs.items():
    p = Pipeline([("pre", pre), ("reg", r)])
    cv_r2 = cross_val_score(p, X_train, s_train, cv=5, scoring="r2").mean()
    p.fit(X_train, s_train)
    sp = p.predict(X_test)
    reg_results[name] = {"cv_r2": round(float(cv_r2), 4),
                         "test_r2": round(float(r2_score(s_test, sp)), 4),
                         "test_mae": round(float(mean_absolute_error(s_test, sp)), 3),
                         "test_rmse": round(float(np.sqrt(mean_squared_error(s_test, sp))), 3)}
    reg_fitted[name] = p
    print(f"{name:20s} {reg_results[name]}")
best_reg = max(reg_results, key=lambda k: reg_results[k]["cv_r2"])
reg_final = reg_fitted[best_reg]
sp = reg_final.predict(X_test)
plt.figure(figsize=(5.8, 5.4))
plt.scatter(s_test, sp, alpha=.6, s=18)
lim = [min(s_test.min(), sp.min()) - 2, max(s_test.max(), sp.max()) + 2]
plt.plot(lim, lim, "r--"); plt.xlim(lim); plt.ylim(lim)
plt.xlabel("Actual final score"); plt.ylabel("Predicted final score")
plt.title(f"Actual vs Predicted ({best_reg})"); plt.tight_layout()
plt.savefig("outputs/actual_vs_predicted.png", dpi=150); plt.close()

# ---------------- Save ----------------
joblib.dump(final, CLASSIFIER_PATH)
joblib.dump(reg_final, REGRESSOR_PATH)
json.dump({
    "dataset": {"rows": int(len(df)), "features": len(FEATURES),
                "missing_cells": int(df[FEATURES].isna().sum().sum()),
                "class_counts": df["performance"].value_counts().to_dict(),
                "train_size": int(len(X_train)), "test_size": int(len(X_test))},
    "classification": {"best_model": best_name,
                       "best_params": {k: ("None" if v is None else v) for k, v in best_params.items()},
                       "final_test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
                       "roc_auc_per_class": aucs, "all_results": results},
    "regression": {"best_model": best_reg, "all_results": reg_results},
    "top_features": imp.sort_values(ascending=False).head(5).round(4).to_dict(),
}, open("outputs/metrics.json", "w"), indent=2)
print("\nSaved models/ and outputs/. Best classifier:", best_name,
      "| test accuracy:", round(accuracy_score(y_test, pred), 4))
