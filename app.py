
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# ==========================================
# PAGE CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "assets" / "faultlens_logo.png"

MODEL_PATH = BASE_DIR / "models" / "faultlens_random_forest.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "decision_threshold.txt"

st.set_page_config(
    page_title="FaultLens | Predictive Maintenance",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM DARK THEME
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background:
        radial-gradient(ellipse at 15% 0%, #17133b 0%, transparent 38%),
        radial-gradient(ellipse at 90% 20%, #101d38 0%, transparent 35%),
        #080b16;
    color: #edf0ff;
    font-family: 'Inter', sans-serif;
}

[data-testid="stHeader"] {
    background: rgba(8, 11, 22, 0.85);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101329 0%, #090d1b 100%);
    border-right: 1px solid #28264b;
}

[data-testid="stSidebar"] * {
    color: #d9dcf4;
}

h1, h2, h3 {
    color: #f4f3ff !important;
    font-family: 'Inter', sans-serif !important;
}

p, label, .stCaption {
    color: #aeb5d0;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

.hero {
    padding: 1.7rem 1.8rem;
    border: 1px solid #34305f;
    border-radius: 20px;
    background: linear-gradient(
        115deg, #171633 0%, #10182c 65%, #101d36 100%
    );
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 40px rgba(0,0,0,0.25);
}

.hero-title {
    font-size: 2.65rem;
    font-weight: 800;
    letter-spacing: -1.5px;
    color: #ffffff;
    margin: 0;
}

.hero-title span {
    color: #a879ff;
}

.hero-subtitle {
    color: #aeb5d0;
    font-size: 1.05rem;
    margin-top: 0.3rem;
}

.hero-tagline {
    color: #8d9ac1;
    font-size: 0.88rem;
    margin-top: 0.9rem;
    letter-spacing: 1px;
}

.section-heading {
    font-size: 1.15rem;
    font-weight: 700;
    color: #f1efff;
    margin: 1.4rem 0 0.8rem 0;
}

.metric-card {
    background: linear-gradient(145deg, #171a31, #101526);
    border: 1px solid #302d54;
    border-radius: 16px;
    padding: 1.15rem 1.2rem;
    min-height: 125px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.18);
}

.metric-label {
    color: #9da8c8;
    font-size: 0.83rem;
    margin-bottom: 0.55rem;
}

.metric-value {
    color: #f5f3ff;
    font-size: 1.8rem;
    font-weight: 750;
}

.metric-note {
    color: #8290b5;
    font-size: 0.75rem;
    margin-top: 0.3rem;
}

.result-normal {
    background: linear-gradient(120deg, #0c2928, #10232c);
    border: 1px solid #167c70;
    border-radius: 18px;
    padding: 1.35rem;
}

.result-risk {
    background: linear-gradient(120deg, #351a2a, #24182e);
    border: 1px solid #a34c79;
    border-radius: 18px;
    padding: 1.35rem;
}

.result-title {
    font-size: 1.35rem;
    font-weight: 750;
    margin-bottom: 0.3rem;
}

.result-description {
    color: #c0c8df;
    font-size: 0.9rem;
}

.stSlider [data-baseweb="slider"] div[role="slider"] {
    background-color: #a879ff;
    border-color: #a879ff;
}

.stSelectbox > div > div {
    background-color: #171c31;
}

.stButton > button {
    background: linear-gradient(100deg, #7438ed, #4168f5);
    color: white;
    border: 0;
    border-radius: 10px;
    font-weight: 650;
}

.stButton > button:hover {
    border: 1px solid #b18aff;
    color: white;
    box-shadow: 0 0 18px rgba(130, 80, 255, 0.3);
}

.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #7044ed, #38c9e8);
}

hr {
    border-color: #282d49;
}

[data-testid="stExpander"] {
    background: #111729;
    border: 1px solid #2c3151;
    border-radius: 12px;
}

.nav-links {
    display: flex;
    flex-direction: column;
    gap: 9px;
    margin-top: 12px;
}

.nav-links a {
    display: block;
    padding: 11px 13px;
    border-radius: 10px;
    color: #b8bfdc !important;
    text-decoration: none !important;
    font-size: 0.9rem;
    border: 1px solid transparent;
    transition: 0.2s ease;
}

.nav-links a:hover {
    background: #242044;
    border-color: #7952d9;
    color: #ffffff !important;
}

html {
    scroll-behavior: smooth;
}

[id] {
    scroll-margin-top: 90px;
}

.status-panel {
    background: #171a31;
    border: 1px solid #34305f;
    border-radius: 12px;
    padding: 13px;
    margin-top: 8px;
}

.status-label {
    color: #aeb5d0;
    font-size: 0.73rem;
    margin-top: 12px;
}

.status-value {
    color: #ffffff;
    font-size: 1.2rem;
    font-weight: 750;
    margin-top: 3px;
}

.footer-note {
    color: #7783a6;
    font-size: 0.75rem;
    text-align: center;
    margin-top: 2rem;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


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

    st.error("Unable to load the trained FaultLens model.")
    st.exception(error)
    st.stop()


# ==========================================
# SIDEBAR BRANDING AND NAVIGATION
# ==========================================

with st.sidebar:

    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=155)

    st.markdown(
        """
        <h2 style='margin-bottom:0;color:#ffffff;'>
            Fault<span style='color:#a879ff;'>Lens</span>
        </h2>
        """,
        unsafe_allow_html=True
    )

    st.caption("SEE. UNDERSTAND. PREVENT.")

    st.divider()

    st.markdown("### NAVIGATION")

    st.markdown("""
    <div class="nav-links">
        <a href="#dashboard">⌂ &nbsp; Dashboard</a>
        <a href="#machine-simulator">⚙ &nbsp; Machine Simulator</a>
        <a href="#model-insights">▥ &nbsp; Model Insights</a>
        <a href="#about-faultlens">ⓘ &nbsp; About FaultLens</a>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### SYSTEM STATUS")

    st.caption("Loading current machine analysis...")

    st.divider()

    st.caption("Random Forest Classifier")
    st.caption("AI4I 2020 Dataset")

    st.divider()

    st.caption("Predict · Prevent · Perform")


# ==========================================
# DASHBOARD HERO
# ==========================================

st.markdown(
    '<div id="dashboard"></div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="hero">
    <div class="hero-title">
        Fault<span>Lens</span>
    </div>

    <div class="hero-subtitle">
        Explainable Predictive Maintenance System
    </div>

    <div class="hero-tagline">
        MONITOR. ANALYZE. PREVENT.
        &nbsp; | &nbsp;
        Intelligent machine failure prediction
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# MACHINE CONDITION SIMULATOR
# ==========================================

st.markdown(
    '<div id="machine-simulator"></div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-heading">⚙️ Machine Condition Simulator</div>',
    unsafe_allow_html=True
)

st.write(
    "Adjust the operating parameters to explore how machine "
    "conditions influence the model's failure prediction."
)

col1, col2 = st.columns(2)

with col1:

    machine_type = st.selectbox(
        "Machine Type",
        ["L", "M", "H"],
        help="Select the machine product quality type."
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
# MODEL INPUT DATA
# ==========================================

input_data = pd.DataFrame([{
    "Type": machine_type,
    "Air temperature [K]": air_temp,
    "Process temperature [K]": process_temp,
    "Rotational speed [rpm]": rotational_speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": tool_wear
}])


# ==========================================
# MODEL PREDICTION
# ==========================================

try:

    probability = float(
        model.predict_proba(input_data)[0][1]
    )

    prediction = int(probability >= threshold)

except Exception as error:

    st.error("Prediction could not be generated.")
    st.exception(error)
    st.stop()


# ==========================================
# DYNAMIC SYSTEM STATUS
# ==========================================

default_inputs = (
    "L",
    300.0,
    310.0,
    1500,
    40.0,
    100
)

current_inputs = (
    machine_type,
    air_temp,
    process_temp,
    rotational_speed,
    torque,
    tool_wear
)

inputs_modified = current_inputs != default_inputs

if inputs_modified:
    system_status = "INPUTS MODIFIED"
    system_color = "#a879ff"
else:
    system_status = "MODEL READY"
    system_color = "#38bdf8"

classification_status = (
    "ELEVATED FAILURE RISK"
    if prediction == 1
    else "NORMAL OPERATION"
)

classification_color = (
    "#ff79ad"
    if prediction == 1
    else "#31d99a"
)


# ==========================================
# UPDATE SIDEBAR STATUS
# ==========================================

with st.sidebar:

    st.markdown("### SYSTEM STATUS")

    st.markdown(
        f"""
        <div class="status-panel">

            <div style="
                color:{system_color};
                font-size:0.83rem;
                font-weight:700;
            ">
                ● {system_status}
            </div>

            <div class="status-label">
                MODEL
            </div>

            <div style="
                color:#31d99a;
                font-size:0.88rem;
                font-weight:650;
            ">
                ● Loaded successfully
            </div>

            <div class="status-label">
                CURRENT CLASSIFICATION
            </div>

            <div style="
                color:{classification_color};
                font-size:0.85rem;
                font-weight:700;
                margin-top:4px;
            ">
                {classification_status}
            </div>

            <div class="status-label">
                FAILURE PROBABILITY
            </div>

            <div class="status-value">
                {probability * 100:.2f}%
            </div>

            <div class="status-label">
                DECISION THRESHOLD
            </div>

            <div style="
                color:#ffffff;
                font-size:0.95rem;
                font-weight:650;
                margin-top:4px;
            ">
                {threshold * 100:.0f}%
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption("Analysis updates automatically.")


# ==========================================
# MACHINE INTELLIGENCE OVERVIEW
# ==========================================

st.markdown(
    '<div class="section-heading">📡 Machine Intelligence Overview</div>',
    unsafe_allow_html=True
)

k1, k2, k3 = st.columns(3)

with k1:

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">
            FAILURE PROBABILITY
        </div>

        <div class="metric-value">
            {probability * 100:.2f}%
        </div>

        <div class="metric-note">
            Model-estimated probability
        </div>
    </div>
    """, unsafe_allow_html=True)


with k2:

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">
            DECISION THRESHOLD
        </div>

        <div class="metric-value">
            {threshold * 100:.0f}%
        </div>

        <div class="metric-note">
            Validation-selected threshold
        </div>
    </div>
    """, unsafe_allow_html=True)


with k3:

    status_text = (
        "Elevated Risk"
        if prediction == 1
        else "Normal"
    )

    status_color = (
        "#ff79ad"
        if prediction == 1
        else "#31d99a"
    )

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">
            MACHINE CLASSIFICATION
        </div>

        <div class="metric-value"
             style="color:{status_color};">
            {status_text}
        </div>

        <div class="metric-note">
            Based on the trained classifier
        </div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# PREDICTION RESULT
# ==========================================

st.markdown(
    '<div class="section-heading">🎯 Analysis Result</div>',
    unsafe_allow_html=True
)

if prediction == 1:

    st.markdown("""
    <div class="result-risk">

        <div class="result-title" style="color:#ff79ad;">
            ⚠ Elevated Failure Risk
        </div>

        <div class="result-description">
            The model predicts a machine failure under the
            selected operating conditions. Inspect the machine
            and investigate its operating parameters.
        </div>

    </div>
    """, unsafe_allow_html=True)

else:

    st.markdown("""
    <div class="result-normal">

        <div class="result-title" style="color:#31d99a;">
            ✓ Normal Classification
        </div>

        <div class="result-description">
            The model does not predict a machine failure under
            the selected operating conditions.
        </div>

    </div>
    """, unsafe_allow_html=True)


# ==========================================
# PROBABILITY INDICATOR
# ==========================================

st.markdown(
    '<div class="section-heading">Failure Probability Indicator</div>',
    unsafe_allow_html=True
)

st.progress(probability)

st.caption(
    f"Estimated probability: {probability * 100:.2f}%"
)


# ==========================================
# MODEL FEATURE IMPORTANCE
# ==========================================

st.markdown(
    '<div id="model-insights"></div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-heading">🧠 Model Feature Importance</div>',
    unsafe_allow_html=True
)

if hasattr(model, "feature_importances_"):

    feature_names = [
        "Machine Type",
        "Air Temperature",
        "Process Temperature",
        "Rotational Speed",
        "Torque",
        "Tool Wear"
    ]

    importances = model.feature_importances_

    if len(importances) == len(feature_names):

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values(
            "Importance",
            ascending=True
        ).set_index("Feature")

        st.write(
            "These values show the relative contribution of each "
            "feature to the Random Forest model's decision process."
        )

        st.bar_chart(
            importance_df,
            horizontal=True,
            color="#9467f5"
        )

else:

    st.info(
        "Feature importance is not available for this model."
    )


# ==========================================
# INPUT DETAILS
# ==========================================

with st.expander("View Complete Machine Input Details"):

    st.dataframe(
        input_data,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# ABOUT FAULTLENS
# ==========================================

st.markdown(
    '<div id="about-faultlens"></div>',
    unsafe_allow_html=True
)

st.divider()

st.markdown("### About FaultLens")

st.write("""
FaultLens is an explainable predictive-maintenance demonstration
powered by a trained Random Forest classifier.

It analyzes six machine operating parameters to estimate the
probability of failure and classify the selected operating condition.

The feature-importance chart displays the Random Forest model's
built-in feature importance values. These are not causal explanations
or SHAP values.
""")

st.warning("""
**Important limitation:** FaultLens uses patterns learned from the
AI4I 2020 benchmark dataset. Its predictions are not validated
physical diagnoses, guaranteed forecasts, or substitutes for
industrial safety systems and real machine inspections.
""")

st.markdown("""
<div class="footer-note">
    FAULTLENS &nbsp; | &nbsp;
    EXPLAINABLE PREDICTIVE MAINTENANCE &nbsp; | &nbsp; 2026
</div>
""", unsafe_allow_html=True)
