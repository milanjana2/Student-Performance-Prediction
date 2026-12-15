"""Run with:  pytest -q   (after python generate_data.py and python train.py)"""
import joblib
import numpy as np
import pandas as pd
import pytest
from config import CLASSES, CLASSIFIER_PATH, FEATURES, REGRESSOR_PATH


@pytest.fixture(scope="module")
def sample():
    return pd.read_csv("data/sample_batch.csv")


@pytest.fixture(scope="module")
def clf():
    return joblib.load(CLASSIFIER_PATH)


def test_dataset_has_all_features(sample):
    assert set(FEATURES).issubset(sample.columns)


def test_predictions_are_valid_classes(clf, sample):
    assert set(clf.predict(sample[FEATURES])).issubset(set(CLASSES))


def test_probabilities_sum_to_one(clf, sample):
    p = clf.predict_proba(sample[FEATURES])
    assert np.allclose(p.sum(axis=1), 1.0)


def test_missing_values_are_handled(clf, sample):
    row = sample[FEATURES].iloc[[0]].copy()
    row["sleep_hours"] = np.nan
    row["parental_support"] = np.nan
    assert clf.predict(row)[0] in CLASSES


def test_unseen_category_does_not_crash(clf, sample):
    row = sample[FEATURES].iloc[[0]].copy()
    row["parental_support"] = "Unknown"
    assert clf.predict(row)[0] in CLASSES


def test_score_prediction_in_range(sample):
    reg = joblib.load(REGRESSOR_PATH)
    s = reg.predict(sample[FEATURES])
    assert s.min() > -20 and s.max() < 120


def test_strong_student_beats_weak_student(clf):
    strong = dict(gender="Male", age=20, study_hours_per_day=6, attendance_pct=95, previous_cgpa=9,
                  assignment_score=92, internal_marks=90, sleep_hours=7.5, mobile_usage_hours=1.5,
                  internet_access="Yes", extracurricular="Yes", parental_support="High")
    weak = dict(strong, study_hours_per_day=0.5, attendance_pct=40, previous_cgpa=4,
                assignment_score=30, internal_marks=30, mobile_usage_hours=9, parental_support="Low")
    out = clf.predict(pd.DataFrame([strong, weak]))
    assert out[0] == "High" and out[1] == "At-Risk"
