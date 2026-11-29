# Model quality gate: the Production model must meet the thresholds in params.yaml
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import pytest
import yaml
from dotenv import load_dotenv
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

# The project folder is one folder above this file
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load .env so the token is found on your machine too
load_dotenv(PROJECT_ROOT / ".env", override=True)

# Read the settings from params.yaml
with open(PROJECT_ROOT / "params.yaml") as file:
    params = yaml.safe_load(file)
gate = params["quality_gate"]
model_name = params["evaluate_model"]["REGISTERED_MODEL_NAME"]
target = params["evaluate_model"]["TARGET"]


# Skip locally when there is no token. In CI (CI=true is set by GitHub) never skip:
# a skipped quality gate must not look like a passed one.
@pytest.mark.skipif(
    not os.getenv("DAGSHUB_TOKEN") and not os.getenv("CI"),
    reason="DAGSHUB_TOKEN not set (local run)",
)
def test_production_model_meets_thresholds():
    os.environ["MLFLOW_TRACKING_USERNAME"] = os.environ["DAGSHUB_USERNAME"]
    os.environ["MLFLOW_TRACKING_PASSWORD"] = os.environ["DAGSHUB_TOKEN"]
    mlflow.set_tracking_uri(params["mlflow"]["TRACKING_URI"])

    # Test data made by build_features.py (run dvc pull first in CI)
    test = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test.csv")
    X_test = test.drop(columns=[target])
    y_test = test[target]

    model = mlflow.sklearn.load_model(f"models:/{model_name}/Production")
    y_pred = model.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))
    print(f"Production RMSE: {rmse:.4f}, R2: {r2:.4f}")

    assert rmse <= gate["MAX_TEST_RMSE"], f"RMSE {rmse:.4f} is above {gate['MAX_TEST_RMSE']}"
    assert r2 >= gate["MIN_TEST_R2"], f"R2 {r2:.4f} is below {gate['MIN_TEST_R2']}"
