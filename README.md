
# FaultLens
### Explainable Predictive Maintenance System

**Monitor. Analyze. Prevent.**
 <table>
  <tr>
    <td width="120" align="center" valign="middle">
      <img src="https://raw.githubusercontent.com/tamanna-jr/FaultLens/main/assets/faultlens_logo.png" width="100" alt="FaultLens Logo">
    </td>
    <td valign="middle">
      <h1>FaultLens</h1>
      <h3>Explainable Predictive Maintenance System</h3>
      <b>Monitor. Analyze. Prevent.</b>
    </td>
  </tr>
</table>

<p align="center">
  <a href="https://faultlens.streamlit.app/">
    <strong>🌐 LAUNCH FAULTLENS — LIVE DEMO</strong>
  </a>
</p>

---
FaultLens is a machine-learning-powered predictive maintenance application that estimates the probability of machine failure based on operating conditions. It combines classification, anomaly detection, and model explainability to help users understand potential equipment risks.

<p align="center">

  **🌐 [LAUNCH FAULTLENS — LIVE DEMO](https://faultlens.streamlit.app/)**

</p>

---

## ✨ Key Features

- **Interactive Machine Simulator** — Adjust machine operating parameters and explore different operating conditions.
- **Failure Prediction** — Estimate machine failure probability using a trained Random Forest classifier.
- **Adjustable Decision Threshold** — Modify the classification threshold to explore prediction outcomes.
- **Condition Visualisation** — Visualise machine operating parameters and their impact on predictions.
- **Model Explainability** — Explore feature contributions using SHAP-based explainability.
- **Anomaly Detection** — Identify unusual operating patterns using Isolation Forest.

## 🧠 Machine Learning Approach

FaultLens integrates multiple machine learning techniques:

| Component | Algorithm | Purpose |
|---|---|---|
| Failure Prediction | Random Forest | Estimate failure probability |
| Anomaly Detection | Isolation Forest | Identify unusual operating conditions |
| Model Explainability | SHAP | Interpret model predictions |

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Explainability | SHAP |
| Visualisation | Matplotlib, Plotly |
| Application Framework | Streamlit |
| Model Persistence | Joblib |

## 📊 Dataset

This project uses the **AI4I 2020 Predictive Maintenance Dataset**, a publicly available benchmark dataset for predictive maintenance research.

- **Source:** UCI Machine Learning Repository
- **Link:** [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

The dataset contains machine operating parameters and failure-related information used to develop and evaluate the predictive models.

## 🚀 Running Locally

### 1. Clone the repository

```bash
git clone https://github.com/tamanna-jr/FaultLens.git
cd FaultLens
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the application

```bash
streamlit run app.py
```

The application will be available locally at:

`http://localhost:8501`

## 📁 Project Structure

```text
FaultLens/
│
├── app.py
├── requirements.txt
├── README.md
│
├── assets/
│   └── faultlens_logo.png
│
├── data/
│   └── ai4i2020.csv
│
├── models/
│   ├── faultlens_random_forest.pkl
│   └── decision_threshold.txt
│
└── src/
    ├── train_model.py
    ├── tune_threshold.py
    ├── anomaly_detection.py
    ├── explain_model.py
    └── explore_data.py
```

## ⚠️ Important Disclaimer

FaultLens demonstrates predictive maintenance using a publicly available benchmark dataset. Its predictions represent statistical patterns learned from the dataset and should not be interpreted as physical machine diagnoses, guaranteed real-world forecasts, or replacements for professional equipment monitoring systems.

## 👩‍💻 Project

Developed as a machine learning and predictive maintenance project.

**Built with Python, Machine Learning, and Streamlit.**

---

<p align="center">

  **⚙️ FaultLens | Monitor. Analyze. Prevent.**

  [🌐 Live Application](https://faultlens.streamlit.app/) · [💻 GitHub Repository](https://github.com/tamanna-jr/FaultLens)

</p>
