
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# ==========================================
# 1. LOAD DATA
# ==========================================

df = pd.read_csv("data/ai4i2020.csv")

features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X = df[features]
y = df["Machine failure"]

# ==========================================
# 2. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== FAULTLENS ANOMALY DETECTION ==========")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================
# 3. SELECT NORMAL TRAINING RECORDS
# ==========================================

X_normal_train = X_train[y_train == 0]

print(
    "Normal training records:",
    len(X_normal_train)
)

# ==========================================
# 4. STANDARDISE FEATURES
# ==========================================

scaler = StandardScaler()

X_normal_scaled = scaler.fit_transform(
    X_normal_train
)

X_test_scaled = scaler.transform(X_test)

# ==========================================
# 5. TRAIN ISOLATION FOREST
# ==========================================

model = IsolationForest(
    n_estimators=200,
    contamination=0.034,
    random_state=42
)

model.fit(X_normal_scaled)

# ==========================================
# 6. DETECT ANOMALIES ON UNSEEN DATA
# ==========================================

raw_predictions = model.predict(X_test_scaled)

anomaly_predictions = np.where(
    raw_predictions == -1,
    1,
    0
)

anomaly_scores = -model.decision_function(
    X_test_scaled
)

results = X_test.copy()

results["Actual Failure"] = y_test.values
results["Anomaly"] = anomaly_predictions
results["Anomaly Score"] = anomaly_scores

# ==========================================
# 7. ANOMALY SUMMARY
# ==========================================

print("\n========== ANOMALY SUMMARY ==========")

print("\nAnomaly distribution:")
print(results["Anomaly"].value_counts())

comparison = pd.crosstab(
    results["Actual Failure"],
    results["Anomaly"],
    rownames=["Actual Failure"],
    colnames=["Detected Anomaly"]
)

print("\nFailure vs Anomaly comparison:")
print(comparison)

# ==========================================
# 8. COMPARISON METRICS
# ==========================================

precision = precision_score(
    y_test,
    anomaly_predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    anomaly_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    anomaly_predictions,
    zero_division=0
)

print("\nAnomaly vs failure-label comparison:")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-score:", round(f1, 4))

# ==========================================
# 9. VISUALISE UNSEEN TEST DATA
# ==========================================

plot_data = results.copy()

plot_data["Anomaly Label"] = (
    plot_data["Anomaly"].map({
        0: "Normal",
        1: "Anomaly"
    })
)

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=plot_data,
    x="Rotational speed [rpm]",
    y="Torque [Nm]",
    hue="Anomaly Label",
    alpha=0.65
)

plt.title("Isolation Forest - Unseen Test Data")
plt.xlabel("Rotational Speed (RPM)")
plt.ylabel("Torque (Nm)")

plt.tight_layout()
plt.savefig("assets/anomaly_detection_test.png")
plt.show()

# ==========================================
# 10. SAVE MODEL AND RESULTS
# ==========================================

joblib.dump(
    model,
    "models/isolation_forest.pkl"
)

joblib.dump(
    scaler,
    "models/anomaly_scaler.pkl"
)

results.to_csv(
    "models/anomaly_detection_results.csv",
    index=False
)

print("\nModel and scaler saved!")
print("Test results exported!")

print("\n========== ANOMALY EVALUATION COMPLETE ==========")
