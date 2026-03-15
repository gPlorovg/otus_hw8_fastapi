import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient
from main import app, ml_models


def get_auth_headers(client: TestClient, username="admin", password="admin_pass"):
    response = client.post("/token", data={"username": username, "password": password})
    token = response.json().get("access_token")
    return {"Authorization": f"Bearer {token}"}


class MockMLModel:
    def __init__(self):
        self._ready = True

    def predict(self, messages: list[dict]) -> tuple[str, int]:
        if not self._ready:
            raise RuntimeError("Model is not fully loaded")
        return (
            "Привет, я заглушка, потому что загружать реальную ML-модель в юнит-тестах долго!",
            15,
        )


@pytest.fixture(autouse=True)
def mock_ml_model_load():
    with patch("main.MLModel.load", return_value=None):
        yield


def test_health_check_and_predict():
    with TestClient(app) as client:
        ml_models["model"] = MockMLModel()

        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["model_loaded"] is True

        response = client.post(
            "/predict",
            json={"messages": [{"role": "user", "content": "Привет!"}]},
            headers=get_auth_headers(client),
        )
        assert response.status_code == 200
        assert "prediction" in response.json()


def test_predict_unauthorized():
    with TestClient(app) as client:
        response = client.post(
            "/predict", json={"messages": [{"role": "user", "content": "Привет"}]}
        )
        assert response.status_code == 401


def test_predict_validation_error():
    with TestClient(app) as client:
        response = client.post(
            "/predict", json={"messages": []}, headers=get_auth_headers(client)
        )
        assert response.status_code == 422


def test_predict_wrong_password():
    with TestClient(app) as client:
        response = client.post(
            "/token", data={"username": "admin", "password": "wrongpassword"}
        )
        assert response.status_code == 401

        response = client.post(
            "/predict",
            json={"messages": [{"role": "user", "content": "Привет"}]},
            headers={"Authorization": "Bearer invalidtoken"},
        )
        assert response.status_code == 401


def test_predict_invalid_message_schema():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={"messages": [{"missing_role": "user", "content": "Привет"}]},
            headers=get_auth_headers(client),
        )
        assert response.status_code == 422


def test_predict_model_not_ready():
    with TestClient(app) as client:
        not_ready_model = MockMLModel()
        not_ready_model._ready = False
        ml_models["model"] = not_ready_model

        response = client.post(
            "/predict",
            json={"messages": [{"role": "user", "content": "Привет"}]},
            headers=get_auth_headers(client),
        )
        assert response.status_code == 503
        assert "Model is not fully loaded" in response.json()["message"]


def test_register_and_login():
    with TestClient(app) as client:
        new_user = {"username": "newuser", "password": "newpassword", "role": "pro"}

        response = client.post("/register", json=new_user)
        assert response.status_code == 200
        assert response.json()["message"] == "User created successfully"

        headers = get_auth_headers(client, username="newuser", password="newpassword")
        assert "Authorization" in headers
        assert "Bearer" in headers["Authorization"]

        ml_models["model"] = MockMLModel()
        response = client.post(
            "/predict",
            json={"messages": [{"role": "user", "content": "Тест"}]},
            headers=headers,
        )
        assert response.status_code == 200
