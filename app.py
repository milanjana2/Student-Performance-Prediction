"""Student Performance Predictor - Streamlit app.   Run:  streamlit run app.py"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from auth import delete_user, load_users, require_login, sidebar_user_box
from config import CLASSES, CLASSIFIER_PATH, DATA_PATH, FEATURES, NUMERIC, REGRESSOR_PATH

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")

user = require_login()          # shows the login page and stops here until signed in
sidebar_user_box(user)

COLORS = {"At-Risk": "🔴", "Average": "🟡", "High": "🟢"}


@st.cache_resource
def load_models():
    return joblib.load(CLASSIFIER_PATH), joblib.load(REGRESSOR_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_metrics():
    with open("outputs/metrics.json") as f:
        return json.load(f)


if not (os.path.exists(CLASSIFIER_PATH) and os.path.exists(REGRESSOR_PATH)):
    st.error("Model files not found. Run `python generate_data.py` and `python train.py` first.")
    st.stop()

clf, reg = load_models()


def predict(df: pd.DataFrame):
    """Return class, probabilities (DataFrame) and predicted score for each row."""
    df = df[FEATURES]
    proba = pd.DataFrame(clf.predict_proba(df), columns=clf.classes_)[CLASSES]
    return clf.predict(df), proba, np.clip(reg.predict(df), 0, 100)


def advice(r: dict) -> list:
    tips = []
    if r["attendance_pct"] < 75:
        tips.append("📅 Attendance is below 75%. Try to attend regularly; this is one of the strongest factors.")
    if r["study_hours_per_day"] < 2.5:
        tips.append("📚 Study time is low. Aim for 3-4 focused hours per day.")
    if r["mobile_usage_hours"] > 5:
        tips.append("📱 Mobile usage is high. Reduce screen time, especially during study hours.")
    if r["sleep_hours"] < 6 or r["sleep_hours"] > 9:
        tips.append("😴 Sleep outside the 7-8 hour range can hurt concentration.")
    if r["previous_cgpa"] < 6:
        tips.append("📈 Previous CGPA is low. Revise basics and take help from faculty/peers.")
    if r["assignment_score"] < 60:
        tips.append("📝 Assignment scores are low. Submit on time and ask for feedback.")
    if r["internal_marks"] < 55:
        tips.append("🧪 Internal marks are low. Focus on the next internal test with a revision plan.")
    return tips or ["✅ Habits look healthy. Keep it up!"]


st.title("🎓 Student Performance Prediction")
st.caption("Machine-learning based early warning system: predicts **At-Risk / Average / High** and the likely final score.")

tab_names = ["🔮 Predict", "📂 Batch Prediction", "📊 Model Performance", "🗂️ Data Explorer"]
if user["role"] == "admin":
    tab_names.append("👥 Users")
tabs = st.tabs(tab_names)
tab1, tab2, tab3, tab4 = tabs[:4]

# --------------------------------------------------------------------- 1. single prediction
with tab1:
    with st.form("student_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            age = st.slider("Age", 18, 24, 20)
            study = st.slider("Study hours per day", 0.0, 10.0, 3.5, 0.5)
            attendance = st.slider("Attendance (%)", 30.0, 100.0, 80.0)
        with c2:
            cgpa = st.slider("Previous CGPA", 3.0, 10.0, 7.0, 0.1)
            assignment = st.slider("Assignment score", 10.0, 100.0, 70.0)
            internal = st.slider("Internal marks", 10.0, 100.0, 68.0)
            sleep = st.slider("Sleep hours", 3.0, 10.0, 7.0, 0.5)
        with c3:
            mobile = st.slider("Mobile usage hours", 0.5, 12.0, 4.0, 0.5)
            internet = st.selectbox("Internet access", ["Yes", "No"])
            extra = st.selectbox("Extracurricular activities", ["Yes", "No"])
            support = st.selectbox("Parental support", ["Low", "Medium", "High"], index=1)
        go = st.form_submit_button("Predict", type="primary")

    if go:
        row = dict(gender=gender, age=age, study_hours_per_day=study, attendance_pct=attendance,
                   previous_cgpa=cgpa, assignment_score=assignment, internal_marks=internal,
                   sleep_hours=sleep, mobile_usage_hours=mobile, internet_access=internet,
                   extracurricular=extra, parental_support=support)
        cls, proba, score = predict(pd.DataFrame([row]))
        cls, score = cls[0], float(score[0])
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted category", f"{COLORS[cls]} {cls}")
        m2.metric("Predicted final score", f"{score:.1f} / 100")
        m3.metric("Model confidence", f"{proba.iloc[0].max() * 100:.0f}%")
        st.subheader("Class probabilities")
        st.bar_chart(proba.iloc[0])

        st.subheader("Personalised suggestions")
        for t in advice(row):
            st.write(t)

        st.subheader("What-if simulator")
        st.caption("What happens if the student improves attendance by 10 points, studies 1 hour more and cuts mobile use by 1 hour?")
        better = dict(row, attendance_pct=min(100, attendance + 10),
                      study_hours_per_day=min(10, study + 1), mobile_usage_hours=max(0.5, mobile - 1))
        cls2, proba2, score2 = predict(pd.DataFrame([better]))
        w1, w2 = st.columns(2)
        w1.metric("New category", f"{COLORS[cls2[0]]} {cls2[0]}", delta=f"was {cls}", delta_color="off")
        w2.metric("New predicted score", f"{float(score2[0]):.1f}", delta=f"{float(score2[0]) - score:+.1f}")

# --------------------------------------------------------------------- 2. batch prediction
with tab2:
    st.write("Upload a CSV with one row per student. Required columns: " + ", ".join(f"`{c}`" for c in FEATURES))
    if os.path.exists("data/sample_batch.csv"):
        st.download_button("⬇️ Download sample CSV", open("data/sample_batch.csv", "rb").read(),
                           "sample_batch.csv", "text/csv")
    up = st.file_uploader("Upload CSV", type="csv")
    if up is not None:
        try:
            data = pd.read_csv(up)
            missing = [c for c in FEATURES if c not in data.columns]
            if missing:
                st.error("Missing columns: " + ", ".join(missing))
            else:
                cls, proba, score = predict(data)
                out = data.copy()
                out["predicted_performance"] = cls
                out["predicted_score"] = score.round(1)
                for c in CLASSES:
                    out[f"prob_{c}"] = proba[c].round(3).values
                st.success(f"Predicted {len(out)} students.")
                st.bar_chart(out["predicted_performance"].value_counts().reindex(CLASSES).fillna(0))
                st.dataframe(out)
                at_risk = out[out["predicted_performance"] == "At-Risk"]
                st.info(f"⚠️ {len(at_risk)} student(s) flagged At-Risk.")
                st.download_button("⬇️ Download predictions", out.to_csv(index=False).encode(),
                                   "predictions.csv", "text/csv")
        except Exception as e:
            st.error(f"Could not process the file: {e}")

# --------------------------------------------------------------------- 3. performance
with tab3:
    if not os.path.exists("outputs/metrics.json"):
        st.warning("Run `python train.py` to generate metrics.")
    else:
        mt = load_metrics()
        c = mt["classification"]
        st.subheader("Classification")
        k1, k2, k3 = st.columns(3)
        k1.metric("Best model", c["best_model"])
        k2.metric("Test accuracy", f"{c['final_test_accuracy'] * 100:.1f}%")
        k3.metric("Test set size", mt["dataset"]["test_size"])
        st.dataframe(pd.DataFrame(c["all_results"]).T)
        a, b = st.columns(2)
        a.image("outputs/model_comparison.png", caption="Model comparison")
        b.image("outputs/confusion_matrix.png", caption="Confusion matrix")
        a, b = st.columns(2)
        a.image("outputs/roc_curves.png", caption="ROC curves")
        b.image("outputs/feature_importance.png", caption="Permutation feature importance")
        st.image("outputs/learning_curve.png", caption="Learning curve", width=520)
        st.subheader("Score prediction (regression)")
        st.dataframe(pd.DataFrame(mt["regression"]["all_results"]).T)
        st.image("outputs/actual_vs_predicted.png", caption=f"Best: {mt['regression']['best_model']}", width=420)

# --------------------------------------------------------------------- 4. data explorer
with tab4:
    d = load_data()
    st.write(f"**{d.shape[0]} students**, {d.shape[1]} columns · missing cells: {int(d[FEATURES].isna().sum().sum())}")
    st.dataframe(d.head(50))
    st.subheader("Summary statistics")
    st.dataframe(d[NUMERIC].describe().T)
    col = st.selectbox("Pick a numeric feature", NUMERIC)
    cnt, edges = np.histogram(d[col].dropna(), bins=20)
    st.bar_chart(pd.Series(cnt, index=np.round(edges[:-1], 1)))
    st.subheader(f"Average {col} by performance class")
    st.bar_chart(d.groupby("performance")[col].mean().reindex(CLASSES))

# --------------------------------------------------------------------- 5. user management (admin only)
if user["role"] == "admin":
    with tabs[4]:
        st.subheader("Registered users")
        users = load_users()
        st.dataframe(pd.DataFrame([{"username": k, "name": v["name"], "role": v["role"], "created": v["created"]}
                                   for k, v in users.items()]))
        removable = [k for k in users if k != "admin"]
        if removable:
            who = st.selectbox("Remove a user", removable)
            if st.button("Delete selected user"):
                delete_user(who)
                st.success(f"Deleted {who}")
                st.rerun()
