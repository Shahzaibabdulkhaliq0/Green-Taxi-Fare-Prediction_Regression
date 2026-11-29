# Silence the "unknown categories" warning in this script AND in the sklearn worker processes.
# This must be set BEFORE sklearn is imported.
import os
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning"

import json
import sys

# MLflow prints emoji run links; Windows consoles (cp1252) cannot encode them.
sys.stdout.reconfigure(errors="replace")

import joblib
import matplotlib
# "Agg" saves plots as files without opening windows
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.logger.logger import logger

with open("params.yaml") as f:
    params = yaml.safe_load(f)
eval_params = params["evaluate_model"]
mlflow_params = params["mlflow"]

# MLflow + DagsHub setup: username plus an access token used as the password.
# override=True prevents a stale token exported in the shell from winning over .env
load_dotenv(".env", override=True)
dagshub_token = os.environ.get("DAGSHUB_TOKEN")
assert dagshub_token, "DAGSHUB_TOKEN environment variable is not set"
os.environ["MLFLOW_TRACKING_USERNAME"] = os.environ["DAGSHUB_USERNAME"]
os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token
mlflow.set_tracking_uri(mlflow_params["TRACKING_URI"])
mlflow.set_experiment(mlflow_params["EXPERIMENT_NAME"])

os.makedirs("reports/figures", exist_ok=True)

# Load the TEST data. It is used only here, never for model selection.
test = pd.read_csv("data/processed/test.csv")
X_test = test.drop(columns=[eval_params["TARGET"]])
y_test = test[eval_params["TARGET"]]

# Load the final tuned pipeline
model = joblib.load("models/best_model.joblib")

# Predict on the untouched test set
y_pred = model.predict(X_test)

metrics = {
    "test_mae": float(mean_absolute_error(y_test, y_pred)),
    "test_rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
    "test_r2": float(r2_score(y_test, y_pred)),
}

print(metrics)
logger.info(f"Test metrics: {metrics}")

# First 10 real trips next to the predictions
comparison = pd.DataFrame({"Actual": y_test.values[:10], "Predicted": y_pred[:10]})
print(comparison)

with open("reports/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# Plot 1: actual vs predicted fare (points on the red line = perfect predictions)
# Plot 2: residuals (actual - predicted), they should be spread around 0
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].scatter(y_test, y_pred, s=5, alpha=0.4)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red")
axes[0].set_xlabel("Actual fare")
axes[0].set_ylabel("Predicted fare")
axes[1].scatter(y_pred, y_test - y_pred, s=5, alpha=0.4)
axes[1].axhline(0, color="red")
axes[1].set_xlabel("Predicted fare")
axes[1].set_ylabel("Residual")
plt.savefig("reports/figures/actual_vs_predicted.png", bbox_inches="tight")
plt.close()

# Log metrics and the plot to the SAME MLflow run that tuned the model
with open("reports/run_info.json") as f:
    run_info = json.load(f)

with mlflow.start_run(run_id=run_info["run_id"]):
    mlflow.log_metrics(metrics)
    mlflow.log_artifact("reports/figures/actual_vs_predicted.png")

# Model registry: register the model and move it to Staging
model_name = eval_params["REGISTERED_MODEL_NAME"]
version = mlflow.register_model(run_info["model_uri"], model_name)
MlflowClient().transition_model_version_stage(
    name=model_name,
    version=version.version,
    stage="Staging",
)

print(f"{model_name} v{version.version} registered in Staging")
logger.info(f"{model_name} v{version.version} registered in Staging")
