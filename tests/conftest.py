# This file runs BEFORE the tests. It builds a small fake model and feature config,
# so the API tests do not need S3, DagsHub or the real trained model.
import os
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = [
    "vendorid", "rate_code", "Pickup_longitude", "Pickup_latitude", "Dropoff_longitude",
    "Dropoff_latitude", "Passenger_count", "Trip_distance", "Trip_type", "pickup_hour", "pickup_weekday",
]
numerical_columns = [
    "Pickup_longitude", "Pickup_latitude", "Dropoff_longitude", "Dropoff_latitude",
    "Passenger_count", "Trip_distance", "pickup_hour", "pickup_weekday",
]
categorical_columns = ["vendorid", "rate_code", "Trip_type"]

# Make 400 fake trips with the same columns the real model is trained on
rng = np.random.default_rng(42)
rows = 400
fake = pd.DataFrame({
    "vendorid": rng.integers(1, 3, rows),
    "rate_code": rng.integers(1, 7, rows),
    "Pickup_longitude": rng.uniform(-74.0, -73.8, rows),
    "Pickup_latitude": rng.uniform(40.6, 40.9, rows),
    "Dropoff_longitude": rng.uniform(-74.0, -73.8, rows),
    "Dropoff_latitude": rng.uniform(40.6, 40.9, rows),
    "Passenger_count": rng.integers(1, 7, rows),
    "Trip_distance": rng.uniform(0.1, 20, rows),
    "Trip_type": rng.integers(1, 3, rows),
    "pickup_hour": rng.integers(0, 24, rows),
    "pickup_weekday": rng.integers(0, 7, rows),
})[FEATURES]
fake_fares = 2.5 + 2.5 * fake["Trip_distance"] + rng.normal(0, 1, rows)

# Same preprocessing as train_model.py
preprocessor = ColumnTransformer(transformers=[
    ("Numerical Pipeline", Pipeline(steps=[
        ("Imputer", SimpleImputer(strategy="median")),
        ("Scaler", StandardScaler()),
    ]), numerical_columns),
    ("Categorical Pipeline", Pipeline(steps=[
        ("Imputer", SimpleImputer(strategy="most_frequent")),
        ("Encoder", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)),
    ]), categorical_columns),
])
pipeline = Pipeline(steps=[
    ("Preprocessor", preprocessor),
    ("Model", Ridge()),
])
pipeline.fit(fake, fake_fares)

# Save the fake model and feature config into a temporary folder
test_dir = Path(tempfile.mkdtemp())
model_file = test_dir / "best_model.joblib"
config_file = test_dir / "feature_config.json"
joblib.dump(pipeline, model_file)
with open(config_file, "w") as file:
    json.dump({"features": FEATURES, "datetime_format": "%m/%d/%Y %I:%M:%S %p"}, file)

# api/main.py reads these paths when it is imported, so set them first
os.environ["MODEL_PATH"] = str(model_file)
os.environ["CONFIG_PATH"] = str(config_file)
