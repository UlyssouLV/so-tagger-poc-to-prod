"""API tests with a fake model: fast and independent of the trained artefacts."""
import pytest
from fastapi.testclient import TestClient

from so_tagger import api, registry


class FakeTagger:
    labels = ["python", "java"]

    def predict(self, titles, top_n=3):
        return [[("python", 0.9), ("java", 0.1)][:top_n] for _ in titles]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(registry, "get_model", lambda name: FakeTagger())
    return TestClient(api.app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert set(response.json()["models"]) == {"ml", "dl"}


def test_predict(client):
    response = client.post("/predict", json={"titles": ["How to use pandas?"], "top_n": 1})
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "ml"
    assert body["predictions"][0]["tags"] == [{"tag": "python", "score": 0.9}]


def test_predict_rejects_empty_title(client):
    assert client.post("/predict", json={"titles": ["   "]}).status_code == 422


def test_predict_rejects_unknown_model(client):
    assert client.post("/predict", json={"titles": ["x"], "model": "gpt"}).status_code == 422


def test_missing_model_returns_503(monkeypatch):
    def missing(name):
        raise FileNotFoundError("not trained")

    monkeypatch.setattr(registry, "get_model", missing)
    response = TestClient(api.app).post("/predict", json={"titles": ["x"]})
    assert response.status_code == 503
