
import streamlit as st
import pandas as pd
import joblib

# ==============================
# LOAD TRAINED MODEL
# ==============================

MODEL_PATH = "models/faultlens_random_forest.pkl"
THRESHOLD_PATH = "models/decision_threshold.txt"

model = joblib.load(MODEL_PATH)

with open(THRESHOLD_PATH, "r") as file:
    threshold = float(file.read().strip())

# ==============================
# PAGE CONFIGURATION
# ==============================

st.set_page_config(
    page_title="FaultLens | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ FaultLens")
st.subheader("Explainable Predictive Maintenance System")

st.write(
    "Explore machine operating conditions and estimate "
    "failure probability using a trained machine-learning model."
)

st.divider()

# ==============================
# MACHINE INPUTS
# ==============================

st.header("Machine Condition Simulator")

col1, col2 = st.columns(2)

with col1:
    machine_type = st.selectbox(
        "Machine Type",
        ["L", "M", "H"]
    )

    air_temp = st.slider(
        "Air Temperature (K)",
        295.0, 305.0, 300.0, 0.1
    )

    process_temp = st.slider(
        "Process Temperature (K)",
        305.0, 315.0, 310.0, 0.1
    )

with col2:
    rotational_speed = st.slider(
        "Rotational Speed (rpm)",
        1100, 2900, 1500
    )

    torque = st.slider(
        "Torque (Nm)",
        3.0, 80.0, 40.0, 0.1
    )

    tool_wear = st.slider(
        "Tool Wear (min)",
        0, 250, 100
    )

# ==============================
# PREDICTION
# ==============================

input_data = pd.DataFrame([{
    "Type": machine_type,
    "Air temperature [K]": air_temp,
    "Process temperature [K]": process_temp,
    "Rotational speed [rpm]": rotational_speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": tool_wear
}])

probability = model.predict_proba(input_data)[0][1]
prediction = int(probability >= threshold)

st.divider()
st.header("Prediction Results")

result_col1, result_col2 = st.columns(2)

with result_col1:
    st.metric(
        "Failure Probability",
        f"{probability * 100:.2f}%"
    )

with result_col2:
    st.metric(
        "Decision Threshold",
        f"{threshold * 100:.0f}%"
    )

if prediction == 1:
    st.error("⚠️ Elevated Failure Risk — Model predicts failure.")
else:
    st.success("✅ Normal Classification — Model does not predict failure.")

st.caption(
    "This is a machine-learning estimate based on the AI4I 2020 "
    "benchmark dataset, not a physical diagnosis or guaranteed forecast."
)

with st.expander("View Machine Input Details"):
    st.dataframe(input_data, use_container_width=True)
