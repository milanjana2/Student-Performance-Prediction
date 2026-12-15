"""Reusable ML helpers (used by train.py and train_uci.py)."""
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from config import SEED


def build_preprocessor(numeric, categorical):
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(drop="if_binary", handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)])


def candidate_classifiers():
    lr = LogisticRegression(max_iter=2000)
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED)
    gb = GradientBoostingClassifier(random_state=SEED)
    return {
        "Logistic Regression": lr,
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "SVM": SVC(probability=True, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=SEED),
        "Random Forest": rf,
        "Gradient Boosting": gb,
        "Voting Ensemble": VotingClassifier([("lr", lr), ("rf", rf), ("gb", gb)], voting="soft"),
    }


GRIDS = {
    "Logistic Regression": {"clf__C": [0.1, 1, 10]},
    "KNN": {"clf__n_neighbors": [5, 7, 11, 15]},
    "SVM": {"clf__C": [0.5, 1, 5], "clf__kernel": ["rbf", "linear"]},
    "Decision Tree": {"clf__max_depth": [4, 6, 8], "clf__min_samples_leaf": [1, 5, 10]},
    "Random Forest": {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 8, 12]},
    "Gradient Boosting": {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05, 0.1]},
    "Voting Ensemble": {},
}


def compare_classifiers(pre, X_train, y_train, X_test, y_test, classes):
    """Train every candidate; return (results dict, fitted pipelines dict)."""
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    results, fitted = {}, {}
    for name, clf in candidate_classifiers().items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        cv = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="accuracy")
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)
        results[name] = {
            "cv_accuracy": round(float(cv.mean()), 4),
            "cv_std": round(float(cv.std()), 4),
            "test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision_macro": round(float(precision_score(y_test, pred, average="macro")), 4),
            "recall_macro": round(float(recall_score(y_test, pred, average="macro")), 4),
            "f1_macro": round(float(f1_score(y_test, pred, average="macro")), 4),
            "roc_auc_ovr": round(float(roc_auc_score(y_test, proba, multi_class="ovr",
                                                     labels=list(pipe.classes_))), 4),
        }
        fitted[name] = pipe
        print(f"{name:20s} CV {results[name]['cv_accuracy']:.3f}±{results[name]['cv_std']:.3f}"
              f" | test {results[name]['test_accuracy']:.3f} | F1 {results[name]['f1_macro']:.3f}"
              f" | AUC {results[name]['roc_auc_ovr']:.3f}")
    return results, fitted


def plot_model_comparison(results, path):
    df = pd.DataFrame(results).T[["cv_accuracy", "test_accuracy", "f1_macro"]]
    ax = df.plot(kind="bar", figsize=(10, 5))
    ax.set_ylim(0, 1); ax.set_title("Model Comparison"); ax.set_ylabel("Score")
    plt.xticks(rotation=25, ha="right"); plt.tight_layout()
    plt.savefig(path, dpi=150); plt.close()
