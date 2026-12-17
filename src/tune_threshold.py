
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==========================================
# 1. LOAD DATA
# ==========================================

df = pd.read_csv("data/ai4i2020.csv")

features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X = df[features]
y = df["Machine failure"]

# ==========================================
# 2. CREATE TRAIN, VALIDATION AND TEST SETS
# ==========================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=2/3,
    random_state=42,
    stratify=y_temp
)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# ==========================================
# 3. LOAD RANDOM FOREST MODEL
# ==========================================

model = joblib.load("models/random_forest.pkl")

# IMPORTANT:
# The saved model was trained on the original
# 80% training split, not this new split.
#
# Therefore, retrain it on the new training set.

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

preprocessor = ColumnTransformer(
    transformers=[
        (
            "type_encoder",
            OneHotEncoder(handle_unknown="ignore"),
            ["Type"]
        )
    ],
    remainder="passthrough"
)

model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    )
])

model.fit(X_train, y_train)

# ==========================================
# 4. VALIDATION PROBABILITIES
# ==========================================

val_probabilities = model.predict_proba(X_val)[:, 1]

thresholds = np.arange(0.10, 0.81, 0.05)

results = []

for threshold in thresholds:

    predictions = (
        val_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    results.append({
        "Threshold": round(threshold, 2),
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    })

results_df = pd.DataFrame(results)

print("\n========== THRESHOLD COMPARISON ==========")
print(results_df.to_string(index=False))

# ==========================================
# 5. VISUALISE THRESHOLD EFFECT
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    results_df["Threshold"],
    results_df["Precision"],
    marker="o",
    label="Precision"
)

plt.plot(
    results_df["Threshold"],
    results_df["Recall"],
    marker="o",
    label="Recall"
)

plt.plot(
    results_df["Threshold"],
    results_df["F1-score"],
    marker="o",
    label="F1-score"
)

plt.xlabel("Prediction Threshold")
plt.ylabel("Score")
plt.title("Random Forest - Threshold Optimisation")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("assets/threshold_comparison.png")
plt.show()

# ==========================================
# 6. SELECT THRESHOLD USING VALIDATION DATA
# ==========================================

best_index = results_df["F1-score"].idxmax()

best_threshold = results_df.loc[
    best_index, "Threshold"
]

print("\nBest validation threshold:", best_threshold)

# ==========================================
# 7. EVALUATE ON UNTOUCHED TEST SET
# ==========================================

test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\n========== FINAL TEST EVALUATION ==========")

print(
    "Precision:",
    round(precision_score(y_test, test_predictions), 4)
)

print(
    "Recall:",
    round(recall_score(y_test, test_predictions), 4)
)

print(
    "F1-score:",
    round(f1_score(y_test, test_predictions), 4)
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

# ==========================================
# 8. SAVE MODEL AND THRESHOLD
# ==========================================

joblib.dump(model, "models/faultlens_random_forest.pkl")

with open("models/decision_threshold.txt", "w") as file:
    file.write(str(best_threshold))

print("\nOptimised model and threshold saved!")
