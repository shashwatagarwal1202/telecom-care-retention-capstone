import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
CLEAN_DIR = BASE_DIR / "data" / "clean"

# Read the required files
extractions = pd.read_csv(OUTPUT_DIR / "extraction_results.csv")
tickets = pd.read_csv(CLEAN_DIR / "tickets.csv")
churn_scores = pd.read_csv(OUTPUT_DIR / "churn_scores.csv")
features = pd.read_csv(OUTPUT_DIR / "subscriber_features.csv")

# Keep only accepted extractions
accepted = extractions[extractions["accepted"] == True].copy()

# Attach ticket and subscriber information
queue_data = accepted[
    ["ticket_id", "issue_type", "urgency"]
].merge(
    tickets[["ticket_id", "subscriber_id", "created_at"]],
    on="ticket_id",
    how="inner",
    validate="one_to_one"
)

queue_data = queue_data.merge(
    churn_scores[
        ["subscriber_id", "churn_probability", "risk_band"]
    ],
    on="subscriber_id",
    how="inner",
    validate="many_to_one"
)

# Set the required ordering
urgency_order = {
    "urgent": 0,
    "normal": 1,
    "low": 2
}

risk_order = {
    "High": 0,
    "Medium": 1,
    "Low": 2
}

queue_data["urgency_order"] = queue_data["urgency"].map(urgency_order)
queue_data["risk_order"] = queue_data["risk_band"].map(risk_order)
queue_data["created_at"] = pd.to_datetime(queue_data["created_at"])

# Queue 1: urgency only
urgency_queue = queue_data.sort_values(
    ["urgency_order", "created_at", "ticket_id"]
).head(25).copy()

# Queue 2: urgency followed by churn risk
risk_queue = queue_data.sort_values(
    ["urgency_order", "risk_order", "created_at", "ticket_id"]
).head(25).copy()

# Read the churn labels
churn_labels = features[["subscriber_id", "churned"]].drop_duplicates(
    subset="subscriber_id"
)

# Calculate the base churn rate
base_churn_rate = churn_labels["churned"].mean()


def queue_metrics(queue):
    distinct_subscribers = queue[
        ["subscriber_id"]
    ].drop_duplicates()

    labelled = distinct_subscribers.merge(
        churn_labels,
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )

    return len(labelled), labelled["churned"].mean()


# Evaluate both queues
urgency_subscribers, urgency_churn_rate = queue_metrics(urgency_queue)
risk_subscribers, risk_churn_rate = queue_metrics(risk_queue)

risk_aware_lift = risk_churn_rate / base_churn_rate

urgency_only_low_band_tickets = int(
    (urgency_queue["risk_band"] == "Low").sum()
)

# Save the risk-aware queue
queue_columns = [
    "ticket_id",
    "subscriber_id",
    "urgency",
    "issue_type",
    "risk_band",
    "churn_probability"
]

risk_queue[queue_columns].to_csv(
    OUTPUT_DIR / "priority_queue.csv",
    index=False
)

# Save evaluation results
evaluation = {
    "base_churn_rate": float(base_churn_rate),
    "urgency_only_distinct_subscribers": int(urgency_subscribers),
    "urgency_only_churn_rate": float(urgency_churn_rate),
    "risk_aware_distinct_subscribers": int(risk_subscribers),
    "risk_aware_churn_rate": float(risk_churn_rate),
    "risk_aware_lift": float(risk_aware_lift),
    "urgency_only_low_band_tickets": urgency_only_low_band_tickets
}

with open(OUTPUT_DIR / "queue_evaluation.json", "w", encoding="utf-8") as file:
    json.dump(evaluation, file, indent=4)