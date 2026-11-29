# API tests: run with "pytest" from the project folder
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

# One valid trip, same format the frontend sends
valid_trip = {
    "pickup_datetime": "06/15/2015 08:30:00 AM",
    "vendorid": 2,
    "rate_code": 1,
    "Pickup_longitude": -73.95,
    "Pickup_latitude": 40.75,
    "Dropoff_longitude": -73.98,
    "Dropoff_latitude": 40.76,
    "Passenger_count": 1,
    "Trip_distance": 2.5,
    "Trip_type": 1,
}


# The server is up and reports the model file
def test_health_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# The home page is the HTML frontend
def test_home_page_is_html():
    response = client.get("/")
    assert response.status_code == 200
    assert "Fare" in response.text


# A valid trip gets a positive fare
def test_predict_returns_valid_answer():
    response = client.post("/predict", json=valid_trip)
    assert response.status_code == 200
    assert response.json()["predicted_fare"] > 0


# A longer trip costs more than a short one (the fake model learned fare from distance)
def test_longer_trip_costs_more():
    short = client.post("/predict", json=dict(valid_trip, Trip_distance=1.0)).json()["predicted_fare"]
    long = client.post("/predict", json=dict(valid_trip, Trip_distance=15.0)).json()["predicted_fare"]
    assert long > short


# A pickup time in the wrong format is rejected
def test_bad_datetime_rejected():
    response = client.post("/predict", json=dict(valid_trip, pickup_datetime="2015-06-15 08:30"))
    assert response.status_code == 422


# Distance 0 is outside the cleaning range
def test_zero_distance_rejected():
    response = client.post("/predict", json=dict(valid_trip, Trip_distance=0))
    assert response.status_code == 422


# Coordinates outside NYC (for example 0, 0) are rejected
def test_coordinates_outside_nyc_rejected():
    response = client.post("/predict", json=dict(valid_trip, Pickup_latitude=0.0, Pickup_longitude=0.0))
    assert response.status_code == 422


# Passengers must be 1 to 6
def test_passenger_count_rejected():
    response = client.post("/predict", json=dict(valid_trip, Passenger_count=9))
    assert response.status_code == 422


# A missing column is rejected
def test_missing_column_rejected():
    bad_trip = {key: value for key, value in valid_trip.items() if key != "Trip_type"}
    response = client.post("/predict", json=bad_trip)
    assert response.status_code == 422


# Metrics endpoint: Prometheus can read it and it contains our custom counter
def test_metrics_endpoint():
    client.post("/predict", json=valid_trip)
    response = client.get("/metrics/")
    assert response.status_code == 200
    assert "predictions_total" in response.text
