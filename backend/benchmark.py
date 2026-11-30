
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
)

np.random.seed(42)

# ---------------------------------------
# 1. Generate realistic normal respondents
# ---------------------------------------

N = 1000

data = pd.DataFrame({
    "completion_time": np.random.normal(420, 120, N).clip(90, 1200),
    "straightline": np.random.binomial(1, 0.05, N),
    "duplicate": np.random.binomial(1, 0.02, N),
    "response_variance": np.random.normal(1.5, 0.6, N).clip(0, 4),
})

data["is_anomaly"] = 0

# ---------------------------------------
# 2. Inject controlled anomalies
# ---------------------------------------

anomaly_count = 120
indices = np.random.choice(N, anomaly_count, replace=False)

data.loc[indices, "is_anomaly"] = 1

# Fast completions
fast_indices = indices[:40]
data.loc[fast_indices, "completion_time"] = np.random.uniform(
    15, 60, len(fast_indices)
)

# Straight-line responses
straight_indices = indices[40:80]
data.loc[straight_indices, "straightline"] = 1
data.loc[straight_indices, "response_variance"] = 0

# Duplicate records
duplicate_indices = indices[80:100]
data.loc[duplicate_indices, "duplicate"] = 1

# Repetitive / low-variance responses
repeat_indices = indices[100:120]
data.loc[repeat_indices, "response_variance"] = np.random.uniform(
    0, 0.1, len(repeat_indices)
)

y_true = data["is_anomaly"]

# ---------------------------------------
# 3. Rule-based detection
# ---------------------------------------

rule_predictions = (
    (data["completion_time"] < 90)
    | (data["straightline"] == 1)
    | (data["duplicate"] == 1)
    | (data["response_variance"] < 0.15)
).astype(int)

# ---------------------------------------
# 4. Isolation Forest
# ---------------------------------------

features = [
    "completion_time",
    "straightline",
    "duplicate",
    "response_variance",
]

model = IsolationForest(
    n_estimators=200,
    contamination=0.12,
    random_state=42,
)

model.fit(data[features])

if_predictions = (model.predict(data[features]) == -1).astype(int)

# ---------------------------------------
# 5. Combined model
# ---------------------------------------

combined_predictions = (
    (rule_predictions == 1) | (if_predictions == 1)
).astype(int)

# ---------------------------------------
# 6. Evaluation
# ---------------------------------------

def evaluate(name, predictions):
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "model": name,
        "accuracy": round(accuracy_score(y_true, predictions), 4),
        "precision": round(precision_score(y_true, predictions, zero_division=0), 4),
        "recall": round(recall_score(y_true, predictions, zero_division=0), 4),
        "f1": round(f1_score(y_true, predictions, zero_division=0), 4),
        "false_positive_rate": round(fp / (fp + tn), 4),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
    }

results = pd.DataFrame([
    evaluate("Rule-Based", rule_predictions),
    evaluate("Isolation Forest", if_predictions),
    evaluate("Combined", combined_predictions),
])

# ---------------------------------------
# 7. Display & save
# ---------------------------------------

print("\nMIRADOR MODEL BENCHMARK")
print("=" * 70)

print(results.to_string(index=False))

results.to_json(
    "benchmark_results.json",
    orient="records",
    indent=2,
)

print("\nSaved benchmark_results.json")
