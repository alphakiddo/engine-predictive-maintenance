"""Streamlit app: engine condition prediction for predictive maintenance."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
MODEL_PATH = BASE / "models" / "best_model.pkl"
METRICS_PATH = BASE / "models" / "metrics.json"

FEATURES = ["Engine rpm", "Lub oil pressure", "Fuel pressure",
            "Coolant pressure", "lub oil temp", "Coolant temp"]

# (min, max, default = typical value, step, help text) taken from the training data
SPECS = {
    "Engine rpm": (61, 2239, 746, 1, "Engine speed in revolutions per minute"),
    "Lub oil pressure": (0.0, 7.3, 3.16, 0.01, "Pressure of the lubricating oil"),
    "Fuel pressure": (0.0, 21.2, 6.20, 0.01, "Pressure at which fuel is supplied"),
    "Coolant pressure": (0.0, 7.5, 2.17, 0.01, "Pressure of the coolant"),
    "lub oil temp": (71.0, 90.0, 76.82, 0.01, "Lubricating oil temperature in °C"),
    "Coolant temp": (61.0, 100.0, 78.35, 0.01, "Coolant temperature in °C"),
}

st.set_page_config(page_title="Engine Predictive Maintenance", page_icon="🔧", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return None


st.title("Engine Predictive Maintenance")
st.write("Enter the six sensor readings of an engine. The model estimates the chance that the "
         "engine is **faulty and needs maintenance**.")

model = load_model()
metrics = load_metrics()

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Decision threshold", 0.10, 0.90, 0.50, 0.05,
                          help="Engines with a fault probability at or above this value are flagged. "
                               "A lower threshold catches more faults but raises more false alarms.")
    if metrics:
        st.header("Model")
        st.write(f"**{metrics['best_model']}**")
        tm = metrics["test_metrics"]
        st.write(f"Recall: {tm['test_recall']:.2f}")
        st.write(f"Precision: {tm['test_precision']:.2f}")
        st.write(f"ROC-AUC: {tm['test_roc_auc']:.2f}")
        st.caption("Scores on 3,907 engines the model had never seen.")

st.subheader("Sensor readings")
values = {}
cols = st.columns(2)
for i, name in enumerate(FEATURES):
    lo, hi, default, step, help_ = SPECS[name]
    with cols[i % 2]:
        if name == "Engine rpm":
            values[name] = st.number_input(name, int(lo), int(hi), int(default), int(step), help=help_)
        else:
            values[name] = st.number_input(name, float(lo), float(hi), float(default), float(step),
                                           format="%.2f", help=help_)

if st.button("Predict engine condition", type="primary"):
    X = pd.DataFrame([values], columns=FEATURES)
    prob = float(model.predict_proba(X)[0, 1])
    flagged = prob >= threshold

    st.subheader("Result")
    st.metric("Probability of a fault", f"{prob:.2%}")
    st.progress(min(max(prob, 0.0), 1.0))
    if flagged:
        st.error("FAULTY: this engine should be inspected.")
        st.write("**Suggested action:** schedule an inspection soon. Check the readings that are unusual "
                 "for this engine, especially engine speed and fuel pressure.")
    else:
        st.success("NORMAL: no maintenance flag raised.")
        st.write("**Suggested action:** continue normal operation and keep monitoring.")
    st.caption(f"Decision threshold used: {threshold:.2f}. This is a screening tool based on six sensors, "
               "not a final diagnosis.")
