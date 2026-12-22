from contextlib import contextmanager
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from app import main
from app.ab import assign_group


CAR = {
    "brand": "Maruti",
    "year": 2007,
    "km_driven": 70000,
    "fuel": "Petrol",
    "transmission": "Manual",
}


class FakeModel:
    def predict(self, X):
        return [100000.0]


class FakeCursor:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def execute(self, query, params=None):
        self.params = params

    def fetchone(self):
        return {
            "valid": bool(
                self.params
                and self.params[0] == "Maruti"
            )
        }

    def fetchall(self):
        return [CAR]


class FakeConnection:
    def cursor(self):
        return FakeCursor()


@contextmanager
def fake_connection():
    yield FakeConnection()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        main, "get_connection", fake_connection
    )

    monkeypatch.setattr(
        main,
        "active_experiment",
        lambda: {
            "experiment_id": "test_ab",
            "mode": "ab",
            "salt": "test_ab",
            "model_version": "test-v1",
        },
    )

    monkeypatch.setattr(
        main,
        "get_artifact",
        lambda path=None: {
            "version": "test-v1",
            "features": list(CAR.keys()),
            "models": {
                "A": FakeModel(),
                "B": FakeModel(),
            },
        },
    )

    monkeypatch.setattr(
        main,
        "log_prediction",
        lambda *args: uuid4(),
    )

    monkeypatch.setenv("AB_COOKIE_SECURE", "false")

    with TestClient(main.app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_catalog(client):
    response = client.get("/catalog")

    assert response.status_code == 200
    assert len(response.json()["combinations"]) > 0


def test_predict(client):
    response = client.post("/predict", json=CAR)

    assert response.status_code == 200
    assert response.json()["price"] == 100000.0
    assert response.json()["model_group"] in ["A", "B"]


def test_invalid_mileage(client):
    invalid_car = {**CAR, "km_driven": -100}

    response = client.post("/predict", json=invalid_car)

    assert response.status_code == 422


def test_unknown_brand(client):
    invalid_car = {**CAR, "brand": "Unknown"}

    response = client.post("/predict", json=invalid_car)

    assert response.status_code == 422


def test_stable_ab_group(client):
    first = client.post("/predict", json=CAR)
    second = client.post("/predict", json=CAR)

    assert first.status_code == 200
    assert second.status_code == 200

    assert (
        first.json()["model_group"]
        == second.json()["model_group"]
    )


def test_ab_distribution():
    groups = [
        assign_group(UUID(int=i), "test_ab")
        for i in range(1000)
    ]

    share_a = groups.count("A") / len(groups)

    assert 0.45 <= share_a <= 0.55


def test_invalid_feedback(client):
    response = client.post(
        "/feedback",
        json={
            "prediction_id": str(uuid4()),
            "actual_price": -5000,
        },
    )

    assert response.status_code == 422