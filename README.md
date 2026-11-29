# Green Taxi Fare Prediction (Regression, MLOps)

Predicts the fare (USD) of an NYC Green Taxi trip from pickup time, coordinates, distance, passengers, vendor, rate code and trip type.
Same structure as the Airbnb and Telco Churn MLOps projects: DVC pipeline + S3, MLflow on DagsHub, Model Registry (Staging -> Production), FastAPI, Docker, GitHub Actions, Kubernetes.

## Pipeline (`dvc.yaml`)
1. `make_dataset` - download CSV from S3 (`greentaxi-s3-bucket`, us-east-1), clean it -> `data/interim/cleaned_data.csv`
2. `validate_data` - checks on the cleaned data (stops on failure)
3. `build_features` - `pickup_hour`, `pickup_weekday`, 50,000-row sample, 80/20 split
4. `train_model` - Ridge vs Random Forest vs XGBoost by 5-fold CV RMSE (train data only)
5. `tune_model` - GridSearchCV on the winner only, logs to MLflow
6. `evaluate_model` - test MAE / RMSE / R2, registers the model in **Staging**
7. `check_drift` - warning-only drift report

Quality gate (`params.yaml`): test RMSE <= 3.0 and test R2 >= 0.85. A model is promoted to Production only if it passes the gate and has a strictly lower train CV RMSE than the current Production model.

## Setup
```bash
pip install -r requirements-dev.txt   # API + tests
pip install -r requirements.txt       # full pipeline
```
Create `.env` (never commit it):
```
DAGSHUB_USERNAME=your_username
DAGSHUB_TOKEN=your_token
```
Also configure AWS credentials (`aws configure`) for S3.

## Run
```bash
dvc repro                          # whole pipeline
python scripts/promote_model.py    # Staging -> Production (with gate)
python scripts/export_production_model.py   # models/best_model.joblib for Docker
dvc push
uvicorn api.main:app --reload      # http://127.0.0.1:8000
pytest
```
Commit `dvc.lock` and `reports/metrics.json` after the first `dvc repro`.

## API
`POST /predict`
```json
{"pickup_datetime": "06/15/2015 08:30:00 AM", "vendorid": 2, "rate_code": 1,
 "Pickup_longitude": -73.95, "Pickup_latitude": 40.75, "Dropoff_longitude": -73.98,
 "Dropoff_latitude": 40.76, "Passenger_count": 1, "Trip_distance": 2.5, "Trip_type": 1}
```
Returns `{"predicted_fare": 8.1}`. Other routes: `/`, `/health`, `/metrics`.

## CI/CD
`.github/workflows/ci.yml` (test, quality gate, build, smoke test, ECR push `greentaxi-ecr-api`) and `retrain.yml` (manual retrain).
GitHub secrets needed: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `DAGSHUB_USERNAME`, `DAGSHUB_TOKEN`.
