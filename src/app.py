
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FaultLens | Predictive Maintenance",
    page_icon="assets/faultlens_logo.png",
    layout="wide",
    initial_sidebar_state="expanded"
)
# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "faultlens_random_forest.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "decision_threshold.txt"


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)

    with open(THRESHOLD_PATH, "r") as file:
        threshold = float(file.read().strip())

    return model, threshold


try:
    model, threshold = load_model()

except Exception as error:
    st.error("Unable to load the trained model.")
    st.exception(error)
    st.stop()


# ==========================================
# APPLICATION HEADER
# ==========================================

st.title("FaultLens")
st.subheader("Explainable Predictive Maintenance System")

st.write(
    "Explore machine operating conditions and estimate "
    "failure probability using a trained Random Forest model."
)

st.caption(
    "Powered by the AI4I 2020 Predictive Maintenance Dataset"
)

st.divider()


# ==========================================
# MACHINE CONDITION SIMULATOR
# ==========================================

st.header("Machine Condition Simulator")

st.write(
    "Adjust the operating parameters below to investigate "
    "how the trained model responds to different conditions."
)

col1, col2 = st.columns(2)

with col1:

    machine_type = st.selectbox(
        "Machine Type",
        ["L", "M", "H"]
    )

    air_temp = st.slider(
        "Air Temperature (K)",
        min_value=295.0,
        max_value=305.0,
        value=300.0,
        step=0.1
    )

    process_temp = st.slider(
        "Process Temperature (K)",
        min_value=305.0,
        max_value=315.0,
        value=310.0,
        step=0.1
    )


with col2:

    rotational_speed = st.slider(
        "Rotational Speed (rpm)",
        min_value=1100,
        max_value=2900,
        value=1500,
        step=1
    )

    torque = st.slider(
        "Torque (Nm)",
        min_value=3.0,
        max_value=80.0,
        value=40.0,
        step=0.1
    )

    tool_wear = st.slider(
        "Tool Wear (min)",
        min_value=0,
        max_value=250,
        value=100,
        step=1
    )


# ==========================================
# MODEL PREDICTION
# ==========================================

input_data = pd.DataFrame([{
    "Type": machine_type,
    "Air temperature [K]": air_temp,
    "Process temperature [K]": process_temp,
    "Rotational speed [rpm]": rotational_speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": tool_wear
}])

try:

    probability = model.predict_proba(input_data)[0][1]

    prediction = int(probability >= threshold)

except Exception as error:

    st.error("Prediction could not be generated.")
    st.exception(error)
    st.stop()


# ==========================================
# PREDICTION RESULTS
# ==========================================

st.divider()

st.header("Prediction Results")

result_col1, result_col2 = st.columns(2)

with result_col1:

    st.metric(
        label="Failure Probability",
        value=f"{probability * 100:.2f}%"
    )

with result_col2:

    st.metric(
        label="Decision Threshold",
        value=f"{threshold * 100:.0f}%"
    )


# ==========================================
# CLASSIFICATION
# ==========================================

st.subheader("Machine Classification")

if prediction == 1:

    st.error(
        "ELEVATED FAILURE RISK - "
        "The model predicts a machine failure."
    )

else:

    st.success(
        "NORMAL CLASSIFICATION - "
        "The model does not predict a machine failure."
    )


# ==========================================
# PROBABILITY VISUALIZATION
# ==========================================

st.subheader("Failure Probability Indicator")

st.progress(float(probability))

st.caption(
    f"Model-estimated failure probability: "
    f"{probability * 100:.2f}%"
)


# ==========================================
# MACHINE INPUT DETAILS
# ==========================================

with st.expander("View Machine Input Details"):

    st.dataframe(
        input_data,
        use_container_width=True
    )


# ==========================================
# MODEL INFORMATION
# ==========================================

st.divider()

st.subheader("About This Prediction")

st.write(
    """
    FaultLens uses a trained Random Forest classifier to estimate
    machine failure probability from six operating parameters.

    The classification threshold is selected through validation.

    These predictions represent learned statistical patterns in
    the AI4I 2020 benchmark dataset. They should not be interpreted
    as physical diagnoses, causal explanations, or guaranteed
    forecasts of real-world machine failures.
    """
)

st.caption(
    "FaultLens | Explainable Predictive Maintenance | 2026"
)
