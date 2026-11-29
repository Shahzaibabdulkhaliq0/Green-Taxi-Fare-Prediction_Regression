import os
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning"
import json
from datetime import datetime
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

# prometheus_client: counts predictions and measures how long they take, for Prometheus/Grafana
from prometheus_client import Counter, Histogram, make_asgi_app
from src.logger.logger import logger

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Use the env variables if they are set (tests and Docker), otherwise the default files
MODEL_PATH = Path(os.environ.get("MODEL_PATH", PROJECT_ROOT / "models" / "best_model.joblib"))
CONFIG_PATH = Path(os.environ.get("CONFIG_PATH", PROJECT_ROOT / "models" / "feature_config.json"))

# Load the model and the feature rule ONCE when the server starts, not on every request
model = joblib.load(MODEL_PATH)
with open(CONFIG_PATH) as file:
    feature_config = json.load(file)

logger.info(f"Model loaded from {MODEL_PATH}, config={feature_config}")

# Metrics: how many predictions, and how long each prediction takes
PREDICTIONS_TOTAL = Counter("predictions_total", "Total predictions")
PREDICT_LATENCY = Histogram("predict_latency_seconds", "Time taken by one /predict request")

app = FastAPI(title="Green Taxi fare prediction API")

# Expose the metrics at /metrics (Prometheus scrapes this URL)
app.mount("/metrics", make_asgi_app())


# The input the client must send: one taxi trip. The ranges are the same as the cleaning rules.
class Trip(BaseModel):
    pickup_datetime: str
    vendorid: int = Field(ge=1, le=2)
    rate_code: int = Field(ge=1, le=6)
    Pickup_longitude: float = Field(ge=-74.3, le=-73.6)
    Pickup_latitude: float = Field(ge=40.4, le=41.0)
    Dropoff_longitude: float = Field(ge=-74.3, le=-73.6)
    Dropoff_latitude: float = Field(ge=40.4, le=41.0)
    Passenger_count: int = Field(ge=1, le=6)
    Trip_distance: float = Field(ge=0.1, le=50)
    Trip_type: int = Field(ge=1, le=2)

    # The pickup time must be readable with the training date format, otherwise 422
    @field_validator("pickup_datetime")
    @classmethod
    def check_pickup_datetime(cls, value):
        datetime.strptime(value, feature_config["datetime_format"])
        return value


# Front end page: returns only api/index.html (not the other files in this folder)
@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).resolve().parent / "index.html")


# Health check: the server is up and tells which model file it loaded.
# Kubernetes and the CI smoke test use this URL.
@app.get("/health")
def health():
    return {"status": "ok", "model_file": MODEL_PATH.name}


# Prediction: build the same pickup_hour and pickup_weekday as training, then predict the fare
@app.post("/predict")
def predict(trip: Trip):
    # Measure how long this request takes
    with PREDICT_LATENCY.time():
        row = trip.model_dump()

        # Same rule as build_features.py: hour of day and weekday (0 = Monday) from the pickup time
        pickup = datetime.strptime(row.pop("pickup_datetime"), feature_config["datetime_format"])
        row["pickup_hour"] = pickup.hour
        row["pickup_weekday"] = pickup.weekday()

        # The model expects a table with the training column order, not a dictionary
        trip_df = pd.DataFrame([row])[feature_config["features"]]

        fare = float(model.predict(trip_df)[0])

    PREDICTIONS_TOTAL.inc()

    logger.info(f"Prediction: fare={fare:.2f}")

    return {"predicted_fare": round(fare, 2)}
