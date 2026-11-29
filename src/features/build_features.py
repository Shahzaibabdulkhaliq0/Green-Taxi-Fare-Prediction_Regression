import json
import os

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.logger.logger import logger

with open("params.yaml") as f:
    params = yaml.safe_load(f)["build_features"]

target = params["TARGET"]
datetime_column = params["DATETIME_COLUMN"]

df = pd.read_csv("data/interim/cleaned_data.csv", low_memory=False)

# pickup_datetime is text (like 02/10/2015 08:46:15 AM), a model cannot learn from text.
# errors="coerce" turns any unreadable date into NaT (missing) instead of stopping with an error.
df[datetime_column] = pd.to_datetime(df[datetime_column], format=params["DATETIME_FORMAT"], errors="coerce")

# Remove rows whose date could not be read
df = df.dropna(subset=[datetime_column])

# pickup_hour: the hour of the day (0 to 23). pickup_weekday: 0 = Monday ... 6 = Sunday.
df["pickup_hour"] = df[datetime_column].dt.hour
df["pickup_weekday"] = df[datetime_column].dt.day_of_week

# Same 50,000-row random sample as the notebook (keeps training fast)
sample_size = min(params["SAMPLE_SIZE"], len(df))
df = df.sample(n=sample_size, random_state=params["SAMPLE_RANDOM_STATE"])

# We choose the columns we KEEP (instead of listing the ones to drop),
# so no unwanted column, especially the target, can slip into the inputs by mistake.
data = df[params["FEATURES"] + [target]]

train_df, test_df = train_test_split(
    data,
    test_size=params["TEST_SIZE"],
    random_state=params["RANDOM_STATE"],
)

os.makedirs("data/processed", exist_ok=True)
train_df.to_csv("data/processed/train.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

# Drift baseline comes from the TRAIN split only (no leakage from test data)
baseline = {
    "fare_mean": float(train_df[target].mean()),
    "distance_mean": float(train_df["Trip_distance"].mean()),
}
os.makedirs("reports", exist_ok=True)
with open("reports/baseline_stats.json", "w") as f:
    json.dump(baseline, f, indent=4)

# The API needs the same date rule to build pickup_hour and pickup_weekday for a new trip
os.makedirs("models", exist_ok=True)
with open("models/feature_config.json", "w") as f:
    json.dump({"features": params["FEATURES"], "datetime_format": params["DATETIME_FORMAT"]}, f, indent=4)

logger.info(f"Train: {train_df.shape}, Test: {test_df.shape}, baseline={baseline}")
