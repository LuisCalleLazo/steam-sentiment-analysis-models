"""Servicio HTTP con los tres modelos del cuaderno ScriptModelos/ComentariosSteam.ipynb.

La API .NET (steam-sentiment-analysis-api) lo llama durante la sincronización de reseñas:
  GET  /health               estado de cada modelo (ready | loading | error)
  GET  /models               descripción de los modelos
  POST /predict              léxico + Transformer para un lote de textos
  POST /tfidf/train-predict  entrena TF-IDF + regresión logística y predice todos los textos
"""

from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .models import LexiconModel, TrainingDataError, TransformerModel, train_predict_tfidf
from .preprocessing import ensure_nltk

logger = logging.getLogger("steam-models")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

MAX_BATCH = int(os.getenv("MAX_BATCH", "500"))
MAX_TRAINING = int(os.getenv("MAX_TRAINING", "100000"))
# Tiempo que /predict espera a que terminen de cargar los modelos (la primera vez el
# Transformer se descarga de Hugging Face, ~435 MB).
LOAD_WAIT_SECONDS = float(os.getenv("LOAD_WAIT_SECONDS", "300"))


class ModelRegistry:
    """Carga los modelos en segundo plano para que el servicio responda desde el inicio."""

    def __init__(self) -> None:
        self.status = {"lexicon": "loading", "tfidf": "loading", "transformer": "loading"}
        self.errors: dict[str, str] = {}
        self.lexicon: LexiconModel | None = None
        self.transformer: TransformerModel | None = None
        self._ready = threading.Event()

    def load(self) -> None:
        for name, loader in (
            ("tfidf", self._load_tfidf),
            ("lexicon", self._load_lexicon),
            ("transformer", self._load_transformer),
        ):
            try:
                loader()
                self.status[name] = "ready"
                logger.info("Modelo %s listo", name)
            except Exception as exc:  # noqa: BLE001 - se informa en /health
                self.status[name] = "error"
                self.errors[name] = str(exc)
                logger.exception("No se pudo cargar el modelo %s", name)
        self._ready.set()

    def _load_tfidf(self) -> None:
        ensure_nltk()  # punkt, punkt_tab y stopwords del cuaderno

    def _load_lexicon(self) -> None:
        self.lexicon = LexiconModel()

    def _load_transformer(self) -> None:
        self.transformer = TransformerModel()

    def wait(self, timeout: float) -> bool:
        return self._ready.wait(timeout)


registry = ModelRegistry()


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=registry.load, name="model-loader", daemon=True).start()
    yield


app = FastAPI(
    title="Steam Sentiment Analysis — modelos",
    description="Léxico, TF-IDF + regresión logística y Transformer (cuaderno ComentariosSteam.ipynb).",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    texts: list[str] = Field(..., max_length=MAX_BATCH)


class TrainRequest(BaseModel):
    texts: list[str] = Field(..., max_length=MAX_TRAINING)
    labels: list[bool] = Field(..., max_length=MAX_TRAINING)
    test_size: float = Field(0.2, gt=0, lt=1)
    random_state: int = 42
    max_features: int = Field(1000, ge=10, le=100_000)


@app.get("/health")
def health() -> dict:
    status = "ok" if all(v == "ready" for v in registry.status.values()) else "degraded"
    return {"status": status, "models": registry.status, "errors": registry.errors}


@app.get("/models")
def models() -> list[dict]:
    return [
        {"key": "lexicon", "level": 1, "name": "Léxico", "library": "sentiment-analysis-spanish",
         "output": "Positive / Negative (score > 0,5)"},
        {"key": "tfidf", "level": 2, "name": "TF-IDF + Regresión logística", "library": "scikit-learn",
         "output": "Positive / Negative (entrenado con la recomendación de Steam)"},
        {"key": "transformer", "level": 3, "name": "Transformer RoBERTuito", "library": "pysentimiento",
         "output": "Positive / Neutral / Negative"},
    ]


@app.post("/predict")
def predict(request: PredictRequest) -> dict:
    if not registry.wait(LOAD_WAIT_SECONDS):
        raise HTTPException(503, "Los modelos todavía se están cargando.")

    unavailable = [n for n in ("lexicon", "transformer") if registry.status[n] != "ready"]
    if len(unavailable) == 2:
        raise HTTPException(503, f"Modelos no disponibles: {registry.errors}")

    lexicon = registry.lexicon.predict(request.texts) if registry.lexicon else [None] * len(request.texts)
    transformer = (registry.transformer.predict(request.texts) if registry.transformer
                   else [None] * len(request.texts))

    return {
        "results": [
            {"lexicon": lex.to_dict() if lex else None, "transformer": tr.to_dict() if tr else None}
            for lex, tr in zip(lexicon, transformer)
        ]
    }


@app.post("/tfidf/train-predict")
def tfidf_train_predict(request: TrainRequest) -> dict:
    if not registry.wait(LOAD_WAIT_SECONDS) or registry.status["tfidf"] != "ready":
        raise HTTPException(503, f"TF-IDF no disponible: {registry.errors.get('tfidf', 'cargando')}")
    try:
        return train_predict_tfidf(
            request.texts, request.labels, request.test_size, request.random_state, request.max_features
        )
    except TrainingDataError as exc:
        raise HTTPException(422, str(exc)) from exc
