import json
import os

import pandas as pd
import yaml

from src.logger.logger import logger

with open("params.yaml") as f:
    params = yaml.safe_load(f)["check_drift"]

# Baseline = numbers saved from the training split (build_features.py)
with open("reports/baseline_stats.json") as f:
    baseline = json.load(f)

# New data = the cleaned data from make_dataset.py
df = pd.read_csv("data/interim/cleaned_data.csv", low_memory=False)

# Check 1: change in the average fare, as a fraction of the baseline average
new_fare_mean = float(df["Fare_amount"].mean())
fare_change = abs(new_fare_mean - baseline["fare_mean"]) / baseline["fare_mean"]

# Check 2: change in the average trip distance
new_distance_mean = float(df["Trip_distance"].mean())
distance_change = abs(new_distance_mean - baseline["distance_mean"]) / baseline["distance_mean"]

# Drift is a WARNING, not an error. The pipeline keeps running so you can read the report first.
drift_detected = bool(
    fare_change > params["MAX_FARE_MEAN_CHANGE"]
    or distance_change > params["MAX_DISTANCE_MEAN_CHANGE"]
)

report = {
    "new_fare_mean": new_fare_mean,
    "baseline_fare_mean": baseline["fare_mean"],
    "fare_mean_change": float(fare_change),
    "new_distance_mean": new_distance_mean,
    "baseline_distance_mean": baseline["distance_mean"],
    "distance_mean_change": float(distance_change),
    "drift_detected": drift_detected,
}
os.makedirs("reports", exist_ok=True)
with open("reports/drift_report.json", "w") as f:
    json.dump(report, f, indent=4)

print(report)
logger.info(
    f"Drift check: drift_detected={drift_detected} "
    f"fare_change={fare_change:.3f} distance_change={distance_change:.3f}"
)
