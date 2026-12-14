
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score

# Load subscriber features
df = pd.read_csv("outputs/subscriber_features.csv")

# Separate features and target
y = df["churned"].astype(int)
X = df.drop(columns=["churned"])

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Lazy baseline: predict that every subscriber does not churn
y_pred = [0] * len(y_test)

# Calculate baseline metrics
results = {
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "train_churners": int(y_train.sum()),
    "test_churners": int(y_test.sum()),
    "lazy_accuracy": float(accuracy_score(y_test, y_pred)),
    "lazy_recall": float(recall_score(y_test, y_pred, zero_division=0))
}


from sklearn.metrics import roc_auc_score

# Task 2A: Scan features for target leakage

# Load the subscriber data
df = pd.read_csv("outputs/subscriber_features.csv")

# Fill count columns with zero
df["tickets_90d"] = df["tickets_90d"].fillna(0)
df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

# Fill missing average resolution hours with the median
df["avg_resolution_hours"] = df["avg_resolution_hours"].fillna(
    df["avg_resolution_hours"].median()
)

# Nine numeric candidate features
numeric_features = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb"
]

# Add the two leakage candidates
df["cancellation_reason_flag"] = (
    df["cancellation_reason"].fillna("").astype(str).str.strip() != ""
).astype(int)

features_to_scan = numeric_features + [
    "retention_offer_declined",
    "cancellation_reason_flag"
]

y = df["churned"].astype(int)

results = []

for feature in features_to_scan:
    auc = roc_auc_score(y, df[feature])

    # Make AUC independent of prediction direction
    single_feature_auc = max(auc, 1 - auc)

    results.append({
        "feature": feature,
        "single_feature_auc": single_feature_auc,
        "flagged": single_feature_auc >= 0.90
    })

leakage_df = pd.DataFrame(results)

leakage_df.to_csv("outputs/leakage_scan.csv", index=False)

print("\nLeakage scan:")
print(leakage_df)


from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# Task 2B: Compare logistic regression with and without leakage

df = pd.read_csv("outputs/subscriber_features.csv")

# Fill missing ticket counts with zero
df["tickets_90d"] = df["tickets_90d"].fillna(0)
df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

# Define the nine clean numeric features
numeric_features = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb"
]

# Add categorical features and encode them before splitting
candidate_features = numeric_features + ["line", "contract"]

X = pd.get_dummies(
    df[candidate_features],
    columns=["line", "contract"],
    drop_first=True
).astype(float)

y = df["churned"].astype(int)

# Create the cancellation reason flag
X["cancellation_reason_flag"] = (
    df["cancellation_reason"].fillna("").astype(str).str.strip() != ""
).astype(float)
X["retention_offer_declined"] = df["retention_offer_declined"].astype(float)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Clean feature set: exclude both leakage candidates
clean_features = [
    col for col in X.columns
    if col not in [
        "retention_offer_declined",
        "cancellation_reason_flag"
    ]
]

# Feature set containing both leakage candidates
leak_features = list(X.columns)

results = []

# Train and evaluate both models
for variant, features in [
    ("clean", clean_features),
    ("with_leaks", leak_features)
]:

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train[features], y_train)

    probabilities = model.predict_proba(X_test[features])[:, 1]

    test_auc = roc_auc_score(y_test, probabilities)

    coefficients = np.abs(
        model.named_steps["model"].coef_[0]
    )

    largest_abs_coefficient = coefficients.max()

    other_coefficients = coefficients[
        coefficients != largest_abs_coefficient
    ]

    median_abs_other_coefficients = np.median(other_coefficients)

    results.append({
        "variant": variant,
        "test_auc": test_auc,
        "largest_abs_coefficient": largest_abs_coefficient,
        "median_abs_other_coefficients": median_abs_other_coefficients
    })

comparison_df = pd.DataFrame(results)

comparison_df.to_csv(
    "outputs/leakage_model_comparison.csv",
    index=False
)

print("\nLeakage model comparison:")
print(comparison_df)


import time

from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# Task 3: Compare 16 model configurations

df = pd.read_csv("outputs/subscriber_features.csv")

# Fill the two ticket-count columns with zero
df["tickets_90d"] = df["tickets_90d"].fillna(0)
df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

# Use only clean features
numeric_features = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb"
]

candidate_features = numeric_features + ["line", "contract"]

X = pd.get_dummies(
    df[candidate_features],
    columns=["line", "contract"],
    drop_first=True
).astype(float)

y = df["churned"].astype(int)

# Recreate the prescribed training/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Define all 16 models
models = {
    "lr": LogisticRegression(max_iter=1000, random_state=42),

    "knn_k3": KNeighborsClassifier(n_neighbors=3),
    "knn_k5": KNeighborsClassifier(n_neighbors=5),
    "knn_k7": KNeighborsClassifier(n_neighbors=7),
    "knn_k9": KNeighborsClassifier(n_neighbors=9),
    "knn_k11": KNeighborsClassifier(n_neighbors=11),
    "knn_k7_manhattan": KNeighborsClassifier(
        n_neighbors=7,
        metric="manhattan",
        p=1
    ),

    "dt_entropy": DecisionTreeClassifier(
        criterion="entropy",
        random_state=42
    ),
    "dt_gini": DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    ),
    "dt_entropy_d4": DecisionTreeClassifier(
        criterion="entropy",
        max_depth=4,
        random_state=42
    ),

    "rf_10": RandomForestClassifier(
        n_estimators=10,
        random_state=42
    ),
    "rf_20": RandomForestClassifier(
        n_estimators=20,
        random_state=42
    ),
    "rf_50": RandomForestClassifier(
        n_estimators=50,
        random_state=42
    ),
    "rf_100": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "gb_lr0.1": GradientBoostingClassifier(
        learning_rate=0.1,
        max_depth=3,
        n_estimators=100,
        random_state=42
    ),
    "gb_lr0.5": GradientBoostingClassifier(
        learning_rate=0.5,
        max_depth=3,
        n_estimators=100,
        random_state=42
    )
}

results = []

# Evaluate each model using five-fold cross-validation
for model_name, classifier in models.items():

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", classifier)
    ])

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring=["f1", "roc_auc", "accuracy"],
        return_train_score=True
    )

    auc_mean = scores["test_roc_auc"].mean()
    auc_std = scores["test_roc_auc"].std()

    results.append({
        "model": model_name,
        "cv_f1_mean": scores["test_f1"].mean(),
        "cv_f1_std": scores["test_f1"].std(),
        "cv_auc_mean": auc_mean,
        "cv_auc_std": auc_std,
        "cv_auc_low": auc_mean - 2 * auc_std,
        "cv_auc_high": auc_mean + 2 * auc_std,
        "cv_accuracy_mean": scores["test_accuracy"].mean(),
        "train_accuracy_mean": scores["train_accuracy"].mean(),
        "fit_seconds_mean": scores["fit_time"].mean()
    })

comparison_df = pd.DataFrame(results)

comparison_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print("\nModel comparison:")
print(comparison_df.to_string(index=False))


from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Task 4: Compare class imbalance strategies

df = pd.read_csv("outputs/subscriber_features.csv")

# Fill missing ticket counts with zero
df["tickets_90d"] = df["tickets_90d"].fillna(0)
df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

numeric_features = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb"
]

candidate_features = numeric_features + ["line", "contract"]

X = pd.get_dummies(
    df[candidate_features],
    columns=["line", "contract"],
    drop_first=True
).astype(float)

y = df["churned"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Fit imputation and scaling using training data only
imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

# Apply SMOTE to training data only
smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train_scaled,
    y_train
)

strategies = {
    "none": (
        X_train_scaled,
        y_train,
        LogisticRegression(max_iter=1000, random_state=42)
    ),
    "class_weight_balanced": (
        X_train_scaled,
        y_train,
        LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight="balanced"
        )
    ),
    "smote": (
        X_train_smote,
        y_train_smote,
        LogisticRegression(max_iter=1000, random_state=42)
    )
}

results = []

for strategy_name, (X_fit, y_fit, model) in strategies.items():

    model.fit(X_fit, y_fit)

    predictions = model.predict(X_test_scaled)
    probabilities = model.predict_proba(X_test_scaled)[:, 1]

    results.append({
        "strategy": strategy_name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "auc": roc_auc_score(y_test, probabilities)
    })

results_df = pd.DataFrame(results)

results_df.to_csv(
    "outputs/imbalance_comparison.csv",
    index=False
)


# Rebuild the split and baseline report, then add SMOTE counts

split_results = {
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "train_churners": int(y_train.sum()),
    "test_churners": int(y_test.sum()),
    "lazy_accuracy": float(accuracy_score(y_test, [0] * len(y_test))),
    "lazy_recall": float(recall_score(y_test, [0] * len(y_test), zero_division=0)),
    "smote_train_rows": int(len(y_train_smote)),
    "smote_train_churners": int(y_train_smote.sum())
}

with open("outputs/split_and_baseline.json", "w") as f:
    json.dump(split_results, f, indent=4)

print("\nImbalance comparison:")
print(results_df.to_string(index=False))

print("\nUpdated split and baseline results:")
print(json.dumps(split_results, indent=4))


# Part D Task 5: Choose the threshold by money

from sklearn.metrics import f1_score, confusion_matrix

df = pd.read_csv("outputs/subscriber_features.csv")

# Fill missing ticket counts
df["tickets_90d"] = df["tickets_90d"].fillna(0)
df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

numeric_features = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb"
]

candidate_features = numeric_features + ["line", "contract"]

X = pd.get_dummies(
    df[candidate_features],
    columns=["line", "contract"],
    drop_first=True
).astype(float)

print("\nTask 5 feature columns:")
print(X.columns.tolist())
print("\nTask 5 feature count:", X.shape[1])
print("\nTarget counts:")
print(y.value_counts())

y = df["churned"].astype(int)

# Use the same train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Plain logistic regression
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, random_state=42))
])

model.fit(X_train, y_train)

# Predict churn probabilities
probabilities = model.predict_proba(X_test)[:, 1]

results = []

thresholds = np.round(np.arange(0.10, 0.701, 0.05), 2)

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    net_value = (
            tp * 0.35 * 4800
            - (tp + fp) * 500
    )

    f1 = f1_score(y_test, predictions, zero_division=0)

    results.append({
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1),
        "net_value_inr": float(net_value)
    })

threshold_df = pd.DataFrame(results)

# Save the required eight columns
threshold_df[
    [
        "threshold",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1",
        "net_value_inr"
    ]
].to_csv("outputs/threshold_table.csv", index=False)

# Find the best thresholds
best_value_row = threshold_df.loc[
    threshold_df["net_value_inr"].idxmax()
]

best_f1_row = threshold_df.loc[
    threshold_df["f1"].idxmax()
]

# Save the chosen threshold summary
chosen_threshold_results = {
    "threshold": float(best_value_row["threshold"]),
    "net_value_inr": float(best_value_row["net_value_inr"]),
    "f1_optimal_threshold": float(best_f1_row["threshold"]),
    "net_value_at_f1_optimal_inr": float(best_f1_row["net_value_inr"])
}

with open("outputs/chosen_threshold.json", "w") as f:
    json.dump(chosen_threshold_results, f, indent=4)

print("\nThreshold table:")
print(threshold_df.to_string(index=False))

print("\nChosen threshold:")
print(json.dumps(chosen_threshold_results, indent=4))

threshold_df = pd.DataFrame(results)

# Save the required five columns
threshold_df[
    ["threshold", "tp", "fp", "fn", "net_value_inr"]
].to_csv("outputs/threshold_table.csv", index=False)

# Find the best thresholds
best_value_row = threshold_df.loc[
    threshold_df["net_value_inr"].idxmax()
]

best_f1_row = threshold_df.loc[
    threshold_df["f1"].idxmax()
]

print("\nThreshold table:")
print(threshold_df.to_string(index=False))

print("\nMaximum net-value threshold:")
print(best_value_row.to_string())

print("\nMaximum F1 threshold:")
print(best_f1_row.to_string())

# Save results
os.makedirs("outputs", exist_ok=True)

with open("outputs/threshold_table.json", "w") as f:
    json.dump(results, f, indent=4)

print("Split and baseline results:")
print(json.dumps(results, indent=4))


# Part D Task 6: Export logistic regression coefficients

coefficient_values = model.named_steps["model"].coef_[0]

coefficients_df = pd.DataFrame({
    "feature": X.columns,
    "coefficient": coefficient_values
})

coefficients_df.to_csv(
    "outputs/lr_coefficients.csv",
    index=False
)

print("\nLogistic regression coefficients:")
print(coefficients_df.to_string(index=False))


# Part D Task 6: Generate five-fold out-of-fold churn scores

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

# Use five stratified folds
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Create a fresh logistic regression pipeline
oof_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, random_state=42))
])

# Generate out-of-fold churn probabilities for every subscriber
oof_probabilities = cross_val_predict(
    oof_model,
    X,
    y,
    cv=cv,
    method="predict_proba"
)[:, 1]

# Calculate overall out-of-fold ROC AUC
off_roc_auc = roc_auc_score(y, oof_probabilities)

print("\nOut-of-fold ROC AUC:", off_roc_auc)
print("Number of churn scores:", len(oof_probabilities))


# Part D Task 6: Save churn scores and risk bands

# Use the maximum net-value threshold from Task 5
chosen_threshold = float(best_value_row["threshold"])

# Create risk bands
risk_bands = np.where(
    oof_probabilities >= chosen_threshold,
    "High",
    np.where(
        oof_probabilities >= chosen_threshold / 2,
        "Medium",
        "Low"
    )
)

# Create the churn scores table
churn_scores = pd.DataFrame({
    "subscriber_id": df["subscriber_id"],
    "churn_probability": np.round(oof_probabilities, 4),
    "risk_band": risk_bands
})

# Save churn scores
churn_scores.to_csv(
    "outputs/churn_scores.csv",
    index=False
)

# Calculate the number of subscribers in each risk band
rows_per_band = churn_scores["risk_band"].value_counts().to_dict()

# Calculate the actual churn rate in each risk band
churn_rate_per_band = (
    churn_scores.assign(churned=y.values)
    .groupby("risk_band")["churned"]
    .mean()
    .to_dict()
)

# Prepare the summary
churn_summary = {
    "oof_roc_auc": float(off_roc_auc),
    "threshold": chosen_threshold,
    "rows_per_band": {
        band: int(rows_per_band.get(band, 0))
        for band in ["Low", "Medium", "High"]
    },
    "churn_rate_per_band": {
        band: float(churn_rate_per_band.get(band, 0))
        for band in ["Low", "Medium", "High"]
    }
}

# Save summary
with open("outputs/churn_scores_summary.json", "w") as f:
    json.dump(churn_summary, f, indent=4)

print("\nChurn scores summary:")
print(json.dumps(churn_summary, indent=4))

print("\nChurn scores preview:")
print(churn_scores.head(10).to_string(index=False))
