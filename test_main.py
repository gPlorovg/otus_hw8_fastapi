import base64
import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient
from main import app, ml_models


def get_auth_headers():
    auth_str = base64.b64encode(b"admin:password").decode("ascii")
    return {"Authorization": f"Basic {auth_str}"}


class MockMLModel:
    def __init__(self):
        self._ready = True

    def predict(self, messages: list[dict]) -> str:
        if not self._ready:
            raise RuntimeError("Model is not fully loaded")
        return "Привет, я заглушка, потому что загружать реальную ML-модель в юнит-тестах долго!"


# Эта фикстура автоматически применяется ко всем тестам и заглушает метод .load()
# Таким образом, lifespan event FastAPI не упадет с ошибкой "Файлы не найдены"
@pytest.fixture(autouse=True)
def mock_ml_model_load():
    with patch("main.MLModel.load", return_value=None):
        yield


def test_health_check_and_predict():
    with TestClient(app) as client:
        # Подменяем пустую модель, созданную в lifespan, на наш мок
        ml_models["model"] = MockMLModel()

        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["model_loaded"] is True

        response = client.post(
            "/predict",
            json={"messages": [{"role": "user", "content": "Привет!"}]},
            headers=get_auth_headers(),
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
            "/predict", json={"messages": []}, headers=get_auth_headers()
        )
        assert response.status_code == 422


def test_predict_wrong_password():
    with TestClient(app) as client:
        auth_str = base64.b64encode(b"admin:wrongpassword").decode("ascii")
        headers = {"Authorization": f"Basic {auth_str}"}

        response = client.post(
            "/predict",
            json={"messages": [{"role": "user", "content": "Привет"}]},
            headers=headers,
        )
        assert response.status_code == 401


def test_predict_invalid_message_schema():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={"messages": [{"missing_role": "user", "content": "Привет"}]},
            headers=get_auth_headers(),
        )
        assert response.status_code == 422


def test_predict_model_not_ready():
    with TestClient(app) as client:
        # Создаем мок модели, но делаем его "не готовым"
        not_ready_model = MockMLModel()
        not_ready_model._ready = False
        ml_models["model"] = not_ready_model

        response = client.post(
            "/predict",
            json={"messages": [{"role": "user", "content": "Привет"}]},
            headers=get_auth_headers(),
        )
        # Наш кастомный обработчик в main.py перехватывает RuntimeError и возвращает 503
        assert response.status_code == 503
        assert "Model is not fully loaded" in response.json()["message"]
