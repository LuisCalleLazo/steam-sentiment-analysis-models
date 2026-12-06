"""Los tres modelos del cuaderno ScriptModelos/ComentariosSteam.ipynb.

Nivel 1 · Léxico ............ sentiment-analysis-spanish (score 0–1, positivo si > 0,5)
Nivel 2 · TF-IDF + LR ....... scikit-learn, entrenado con la recomendación de Steam (80/20)
Nivel 3 · Transformer ....... pysentimiento (RoBERTuito), POS / NEU / NEG

Las etiquetas se devuelven como Positive / Neutral / Negative, las mismas que usa la API .NET.
"""

from __future__ import annotations

import threading
import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from .preprocessing import limpiar_texto

POSITIVE, NEUTRAL, NEGATIVE = "Positive", "Neutral", "Negative"


@dataclass
class Prediction:
    label: str
    positive_score: float
    confidence: float
    neutral: float | None = None
    negative: float | None = None

    def to_dict(self) -> dict:
        data = {
            "label": self.label,
            "positive_score": round(float(self.positive_score), 4),
            "confidence": round(float(self.confidence), 4),
        }
        if self.neutral is not None:
            data["neutral"] = round(float(self.neutral), 4)
        if self.negative is not None:
            data["negative"] = round(float(self.negative), 4)
        return data


# ── Nivel 1: léxico ──────────────────────────────────────────────────────────
class LexiconModel:
    """sentiment-analysis-spanish: vectorizador de n-gramas + Naive Bayes preentrenados."""

    THRESHOLD = 0.5

    def __init__(self) -> None:
        # El modelo se guardó con una versión antigua de scikit-learn; carga y funciona, pero
        # scikit-learn avisa del cambio de versión.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from sentiment_analysis_spanish import sentiment_analysis

            self._analyzer = sentiment_analysis.SentimentAnalysisSpanish()
        self._lock = threading.Lock()

    def predict(self, texts: list[str]) -> list[Prediction | None]:
        results: list[Prediction | None] = []
        with self._lock, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for text in texts:
                if not text or not text.strip():
                    results.append(None)
                    continue
                score = float(self._analyzer.sentiment(str(text)))
                positive = score > self.THRESHOLD  # mismo umbral que el cuaderno
                results.append(Prediction(
                    label=POSITIVE if positive else NEGATIVE,
                    positive_score=score,
                    confidence=score if positive else 1 - score,
                ))
        return results


# ── Nivel 2: TF-IDF + regresión logística ───────────────────────────────────
class TrainingDataError(ValueError):
    """Los datos no permiten entrenar (muy pocas reseñas o una sola clase)."""


def train_predict_tfidf(
    texts: list[str],
    labels: list[bool],
    test_size: float = 0.2,
    random_state: int = 42,
    max_features: int = 1000,
) -> dict:
    """Entrena como el cuaderno y predice todas las reseñas.

    Devuelve la exactitud y el classification_report sobre el 20 % de prueba, los índices de
    ese conjunto (para que la API compare los tres modelos sobre las mismas reseñas) y la
    predicción de cada texto con el modelo entrenado.
    """
    if len(texts) != len(labels):
        raise TrainingDataError("texts y labels deben tener la misma longitud.")
    if len(texts) < 10:
        raise TrainingDataError("Se necesitan al menos 10 reseñas para entrenar.")

    y = np.array(labels, dtype=bool)
    if y.all() or (~y).all():
        raise TrainingDataError("Todas las reseñas tienen la misma recomendación: no hay dos clases.")

    texto_limpio = [limpiar_texto(t) for t in texts]
    indices = np.arange(len(texts))

    # 1. Separar entrenamiento y prueba (mismos parámetros que el cuaderno)
    X_train, X_test, y_train, y_test, _, idx_test = train_test_split(
        texto_limpio, y, indices, test_size=test_size, random_state=random_state
    )
    if len(set(y_train)) < 2:
        raise TrainingDataError("El conjunto de entrenamiento quedó con una sola clase.")

    # 2. Vectorización TF-IDF
    vectorizador = TfidfVectorizer(max_features=max_features)
    X_train_tfidf = vectorizador.fit_transform(X_train)
    X_test_tfidf = vectorizador.transform(X_test)

    # 3. Entrenar el modelo
    modelo_ml = LogisticRegression()
    modelo_ml.fit(X_train_tfidf, y_train)

    # 4. Evaluar rendimiento
    predicciones_test = modelo_ml.predict(X_test_tfidf)
    report = classification_report(y_test, predicciones_test, output_dict=True, zero_division=0)
    rows = []
    for key, name in (("False", NEGATIVE), ("True", POSITIVE)):
        if key in report:
            r = report[key]
            rows.append({
                "label": name,
                "precision": round(r["precision"], 4),
                "recall": round(r["recall"], 4),
                "f1": round(r["f1-score"], 4),
                "support": int(r["support"]),
            })

    # 5. Predicción de todas las reseñas
    positive_column = list(modelo_ml.classes_).index(True)
    probabilities = modelo_ml.predict_proba(vectorizador.transform(texto_limpio))[:, positive_column]
    predictions = [
        Prediction(
            label=POSITIVE if p >= 0.5 else NEGATIVE,
            positive_score=p,
            confidence=p if p >= 0.5 else 1 - p,
        ).to_dict()
        for p in probabilities
    ]

    return {
        "accuracy": round(float(accuracy_score(y_test, predicciones_test)), 4),
        "report": rows,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "test_indices": [int(i) for i in idx_test],
        "predictions": predictions,
    }


# ── Nivel 3: Transformer (pysentimiento / RoBERTuito) ───────────────────────
class TransformerModel:
    """pysentimiento create_analyzer(task="sentiment", lang="es")."""

    _MAP = {"POS": POSITIVE, "NEU": NEUTRAL, "NEG": NEGATIVE}

    def __init__(self) -> None:
        from pysentimiento import create_analyzer

        self._analyzer = create_analyzer(task="sentiment", lang="es")
        self._lock = threading.Lock()

    def predict(self, texts: list[str]) -> list[Prediction | None]:
        valid = [(i, t) for i, t in enumerate(texts) if t and t.strip()]
        results: list[Prediction | None] = [None] * len(texts)
        if not valid:
            return results

        with self._lock:
            outputs = self._analyzer.predict([t for _, t in valid])
        if not isinstance(outputs, list):
            outputs = [outputs]

        for (i, _), out in zip(valid, outputs):
            probas = out.probas
            label = self._MAP[out.output]
            results[i] = Prediction(
                label=label,
                positive_score=probas.get("POS", 0.0),
                confidence=probas.get(out.output, 0.0),
                neutral=probas.get("NEU", 0.0),
                negative=probas.get("NEG", 0.0),
            )
        return results
