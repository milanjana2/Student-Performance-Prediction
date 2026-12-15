"""Shared settings used by every script in the project."""
SEED = 42
CLASSES = ["At-Risk", "Average", "High"]          # order used everywhere
DATA_PATH = "data/student_data.csv"
CLASSIFIER_PATH = "models/classifier.joblib"
REGRESSOR_PATH = "models/regressor.joblib"

NUMERIC = ["age", "study_hours_per_day", "attendance_pct", "previous_cgpa",
           "assignment_score", "internal_marks", "sleep_hours", "mobile_usage_hours"]
CATEGORICAL = ["gender", "internet_access", "extracurricular", "parental_support"]
FEATURES = ["gender", "age", "study_hours_per_day", "attendance_pct", "previous_cgpa",
            "assignment_score", "internal_marks", "sleep_hours", "mobile_usage_hours",
            "internet_access", "extracurricular", "parental_support"]
