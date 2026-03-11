# Day 1: Baseline ML Model

import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
columns=data.feature_names
y = pd.Series(data.target)

print("Dataset shape:", X.shape)
print('target names', data.target_names)
print("/n target distribution:\n", y.value_counts())

for col in X.columns:
    print(col)
    
# 2. Train-validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# 3. Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# 4. Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# 5. Evaluate
y_pred = model.predict(X_val_scaled)

accuracy = accuracy_score(y_val, y_pred)
print("Validation Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_val, y_pred)) 

# Save baseline datasets
X_train.to_csv("baseline_train_features.csv", index=False)
X_val.to_csv("baseline_val_features.csv", index=False)

y_train.to_csv("baseline_train_labels.csv", index=False)
y_val.to_csv("baseline_val_labels.csv", index=False) 

#load baseline validation data
x_val= pd.read_csv("baseline_val_features.csv")
y_val=pd.read_csv("baseline_val_labels.csv").squeeze()

print("validation data shape:", X_val.shape)
print("Label distribution:", y_val.value_counts())

#create production data by introducing drift
x_prod=x_val.copy()

np.random.seed(42)

drift_features=[
    "mean radius",
    "mean texture",
    "mean area"
]

for features in drift_features:
    x_prod[features]=x_prod[features]*np.random.normal(
        loc=1.25,
        scale=0.05,
        size=len(x_prod)
        
    )
print("drift introduced in features", drift_features)

x_prod.to_csv("production_features.csv", index=False)
y_val.to_csv("production_labels.csv", index=False)

#load baseline validation data
x_base=pd.read_csv("baseline_val_features.csv")

#load simulated production data
x_prod=pd.read_csv("production_features.csv")

print("Baseline shape:", x_base.shape)
print("Production shape:", x_prod.shape)

#implement ks drift detection function
from scipy.stats import ks_2samp
def ks_drift_test(baseline_df, production_df, alpha=0.05):
    results = []
 
    for feature in baseline_df.columns:
        ks_stat, p_value = ks_2samp(
            baseline_df[feature],
            production_df[feature]
        )
 
        results.append({
            "feature": feature,
            "ks_statistic": ks_stat,
            "p_value": p_value,
            "drift_detected": p_value < alpha
        })
 
    return pd.DataFrame(results)

drift_df=ks_drift_test(x_base, x_prod)
#sort by most drifted features
drift_df_sorted=drift_df.sort_values(by="ks_statistic", ascending=False)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
print(drift_df_sorted.head(10))

#implement psi drift detection function
import numpy as np
import pandas as pd
 
def calculate_psi(expected, actual, bins=10):
    """
    expected: baseline feature values
    actual: production feature values
    bins: number of buckets
    """
 
    # Create bin edges from baseline distribution
    breakpoints = np.percentile(expected, np.linspace(0, 100, bins + 1))
    breakpoints = np.unique(breakpoints)
 
    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)
 
    expected_percents = expected_counts / len(expected)
    actual_percents = actual_counts / len(actual)
 
    # Avoid division by zero
    expected_percents = np.where(expected_percents == 0, 0.0001, expected_percents)
    actual_percents = np.where(actual_percents == 0, 0.0001, actual_percents)
 
    psi = np.sum(
        (actual_percents - expected_percents) *
        np.log(actual_percents / expected_percents)
    )
 
    return psi

psi_results = []
 
for feature in x_base.columns:
    psi_value = calculate_psi(
        x_base[feature].values,
        x_prod[feature].values
    )
 
    psi_results.append({
        "feature": feature,
        "psi": psi_value
    })
 
psi_df = pd.DataFrame(psi_results)
 
psi_df_sorted = psi_df.sort_values(by="psi", ascending=False)
 
print(psi_df_sorted.head(10))

#merge KS and PSI results
drift_report = drift_df.merge(psi_df, on="feature")
 
drift_report = drift_report.sort_values(
    by="psi",
    ascending=False
)
 
pd.set_option('display.max_columns', None)
print(drift_report.head(10))

#add drift severity classification  
def classify_drift(row):
    if row["psi"] > 0.25:
        return "Severe"
    elif row["psi"] > 0.1:
        return "Moderate"
    elif row["drift_detected"]:
        return "Mild (Statistical)"
    else:
        return "No Drift"
 
drift_report["drift_severity"] = drift_report.apply(
    classify_drift,
    axis=1
)
 
print(drift_report.head(10))

#build a simple monitoring summary
summary = {
    "total_features": len(drift_report),
    "severe_drift": (drift_report["drift_severity"] == "Severe").sum(),
    "moderate_drift": (drift_report["drift_severity"] == "Moderate").sum(),
    "mild_drift": (drift_report["drift_severity"] == "Mild (Statistical)").sum(),
    "no_drift": (drift_report["drift_severity"] == "No Drift").sum(),
}
 
print(summary)

import joblib
# Save the trained model
joblib.dump(model, "baseline_model.pkl")
joblib.dump(scaler, "baseline_scaler.pkl")
print("Baseline model saved as 'baseline_model.pkl'")
print("Model and scaler saved successfully.")















