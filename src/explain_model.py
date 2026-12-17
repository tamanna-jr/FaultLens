
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib

from scipy import sparse

# ==========================================
# 1. LOAD DATA AND TRAINED MODEL
# ==========================================

df = pd.read_csv("data/ai4i2020.csv")

model = joblib.load(
    "models/faultlens_random_forest.pkl"
)

threshold_file = open(
    "models/decision_threshold.txt", "r"
)

threshold = float(threshold_file.read())
threshold_file.close()

features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X = df[features]

print("\n========== FAULTLENS SHAP EXPLAINABILITY ==========")

# ==========================================
# 2. SELECT A SAMPLE
# ==========================================

X_sample = X.sample(
    n=250,
    random_state=42
)

# ==========================================
# 3. EXTRACT PREPROCESSOR AND CLASSIFIER
# ==========================================

preprocessor = model.named_steps["preprocessor"]

classifier = model.named_steps["classifier"]

X_transformed = preprocessor.transform(X_sample)

if sparse.issparse(X_transformed):
    X_transformed = X_transformed.toarray()

feature_names = preprocessor.get_feature_names_out()

print("\nTransformed feature names:")
print(feature_names)

# ==========================================
# 4. CREATE SHAP EXPLAINER
# ==========================================

explainer = shap.TreeExplainer(classifier)

shap_explanation = explainer(X_transformed)

shap_values = shap_explanation.values
base_values = shap_explanation.base_values

print("\nSHAP values shape:", shap_values.shape)

# ==========================================
# 5. SELECT FAILURE CLASS EXPLANATIONS
# ==========================================

# Binary classification may return:
# (samples, features, classes)

if shap_values.ndim == 3:

    failure_values = shap_values[:, :, 1]

    if np.ndim(base_values) == 2:
        failure_base_values = base_values[:, 1]
    else:
        failure_base_values = base_values

else:

    failure_values = shap_values
    failure_base_values = base_values

failure_explanation = shap.Explanation(
    values=failure_values,
    base_values=failure_base_values,
    data=X_transformed,
    feature_names=feature_names
)

# ==========================================
# 6. GLOBAL FEATURE IMPORTANCE
# ==========================================

print("\nGenerating SHAP summary plot...")

shap.plots.beeswarm(
    failure_explanation,
    max_display=10,
    show=False
)

plt.title("FaultLens - SHAP Feature Impact")

plt.tight_layout()

plt.savefig(
    "assets/shap_summary.png",
    bbox_inches="tight"
)

plt.show()

# ==========================================
# 7. GLOBAL IMPORTANCE BAR CHART
# ==========================================

shap.plots.bar(
    failure_explanation,
    max_display=10,
    show=False
)

plt.title("FaultLens - Global Feature Importance")

plt.tight_layout()

plt.savefig(
    "assets/shap_importance.png",
    bbox_inches="tight"
)

plt.show()

# ==========================================
# 8. INDIVIDUAL MACHINE EXPLANATION
# ==========================================

sample_predictions = model.predict_proba(X_sample)[:, 1]

failure_indices = np.where(
    sample_predictions >= threshold
)[0]

if len(failure_indices) > 0:

    sample_index = int(failure_indices[0])

    print("\nExplaining a predicted failure record.")

else:

    sample_index = int(np.argmax(sample_predictions))

    print("\nNo failure prediction in sample.")
    print("Explaining the highest-risk record instead.")

print("\nSelected machine measurements:")
print(X_sample.iloc[sample_index])


actual_label = df.loc[
    X_sample.index[sample_index],
    "Machine failure"
]

print("\nActual failure label:", actual_label)

print("\nIndividual SHAP contributions:")

local_importance = pd.DataFrame({
    "Feature": feature_names,
    "SHAP Contribution": failure_values[sample_index]
})

local_importance["Absolute Contribution"] = (
    local_importance["SHAP Contribution"].abs()
)

local_importance = local_importance.sort_values(
    by="Absolute Contribution",
    ascending=False
)

print(
    local_importance[
        ["Feature", "SHAP Contribution"]
    ].to_string(index=False)
)

print(
    "\nPredicted failure probability:",
    round(sample_predictions[sample_index], 4)
)

print("Decision threshold:", threshold)

print(
    "Predicted class:",
    int(sample_predictions[sample_index] >= threshold)
)

local_explanation = shap.Explanation(
    values=failure_explanation.values[sample_index],
    base_values=failure_explanation.base_values[sample_index],
    data=X_transformed[sample_index],
    feature_names=feature_names
)

shap.plots.waterfall(
    local_explanation,
    max_display=10,
    show=False
)

plt.title("FaultLens - Individual Machine Explanation")

plt.tight_layout()

plt.savefig(
    "assets/shap_individual.png",
    bbox_inches="tight"
)

plt.show()

# ==========================================
# 9. SAVE GLOBAL IMPORTANCE DATA
# ==========================================

importance = pd.DataFrame({
    "Feature": feature_names,
    "Mean Absolute SHAP": np.abs(
        failure_values
    ).mean(axis=0)
})

importance = importance.sort_values(
    by="Mean Absolute SHAP",
    ascending=False
)

print("\n========== SHAP FEATURE IMPORTANCE ==========")
print(importance.to_string(index=False))

importance.to_csv(
    "models/shap_feature_importance.csv",
    index=False
)

print("\nSHAP analysis completed!")
print("Plots saved inside assets/")
