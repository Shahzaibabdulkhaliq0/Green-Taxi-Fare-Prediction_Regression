import json
import os

import pandas as pd
import yaml

from src.logger.logger import logger

with open("params.yaml") as f:
    params = yaml.safe_load(f)["validate_data"]

df = pd.read_csv("data/interim/cleaned_data.csv", low_memory=False)

# Stop early if a required column is missing, the checks below need these columns
missing = [col for col in params["REQUIRED_COLUMNS"] if col not in df.columns]
assert not missing, f"Missing columns: {missing}"

# Each check is True (passed) or False (failed)
checks = {
    "min_rows": bool(len(df) >= params["MIN_ROWS"]),
    "fare_in_range": bool(df["Fare_amount"].between(params["MIN_FARE"], params["MAX_FARE"]).all()),
    "distance_in_range": bool(df["Trip_distance"].between(params["MIN_DISTANCE"], params["MAX_DISTANCE"]).all()),
    "passengers_in_range": bool(df["Passenger_count"].between(params["MIN_PASSENGERS"], params["MAX_PASSENGERS"]).all()),
    "latitude_in_range": bool(
        df["Pickup_latitude"].between(params["MIN_LATITUDE"], params["MAX_LATITUDE"]).all()
        and df["Dropoff_latitude"].between(params["MIN_LATITUDE"], params["MAX_LATITUDE"]).all()
    ),
    "longitude_in_range": bool(
        df["Pickup_longitude"].between(params["MIN_LONGITUDE"], params["MAX_LONGITUDE"]).all()
        and df["Dropoff_longitude"].between(params["MIN_LONGITUDE"], params["MAX_LONGITUDE"]).all()
    ),
    "null_share_ok": bool(df[params["REQUIRED_COLUMNS"]].isnull().mean().max() <= params["MAX_NULL_SHARE"]),
}
all_passed = all(checks.values())

# Save the report first, so you can read it even when a check fails
report = {"checks": checks, "all_passed": all_passed}
os.makedirs("reports", exist_ok=True)
with open("reports/data_validation.json", "w") as f:
    json.dump(report, f, indent=4)

print(report)
logger.info(f"Data validation: {report}")

# assert stops the pipeline (dvc repro, retrain.yml) when any check fails
assert all_passed, f"Data validation FAILED: {checks}"
print("Data validation passed")
