from fastapi.testclient import TestClient

from app import main
from app.models import Prediction


class FakeModel:
    def __init__(self, label):
        self.label = label

    def predict(self, texts):
        return [Prediction(self.label, 0.9, 0.9) if t.strip() else None for t in texts]


def client_with_fakes():
    registry = main.ModelRegistry()
    registry.lexicon = FakeModel("Positive")
    registry.transformer = FakeModel("Neutral")
    registry.status = {"lexicon": "ready", "tfidf": "ready", "transformer": "ready"}
    registry._ready.set()
    main.registry = registry
    return TestClient(main.app)


def test_predict_devuelve_un_resultado_por_texto_en_orden():
    client = client_with_fakes()
    r = client.post("/predict", json={"texts": ["bueno", "", "malo"]})
    assert r.status_code == 200
    results = r.json()["results"]
    assert len(results) == 3
    assert results[0]["lexicon"]["label"] == "Positive"
    assert results[0]["transformer"]["label"] == "Neutral"
    assert results[1] == {"lexicon": None, "transformer": None}


def test_tfidf_con_una_sola_clase_responde_422():
    client = client_with_fakes()
    r = client.post("/tfidf/train-predict", json={"texts": ["x"] * 20, "labels": [True] * 20})
    assert r.status_code == 422


def test_health():
    client = client_with_fakes()
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert set(body["models"]) == {"lexicon", "tfidf", "transformer"}
