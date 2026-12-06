import os

import pytest

from app.models import LexiconModel, TrainingDataError, train_predict_tfidf
from app.preprocessing import limpiar_texto

POSITIVOS = [
    "juegazo muy divertido lo recomiendo", "excelente juego me encanta", "muy bueno para jugar con amigos",
    "gran historia y graficos increibles", "lo mejor que jugue este año", "divertidisimo y adictivo",
    "obra maestra recomendado", "me encanta la exploracion", "muy entretenido y bonito", "vale la pena",
] * 3
NEGATIVOS = [
    "aburrido y lleno de bugs", "pesimo no lo recomiendo", "una basura de juego", "crashea todo el tiempo",
    "muy malo y caro", "horrible optimizacion", "perdida de dinero", "injugable y repetitivo",
    "decepcionante y lento", "no funciona nada",
] * 3


def test_limpiar_texto_igual_que_el_cuaderno():
    assert limpiar_texto("¡El JUEGO es 10/10, muy bueno!") == "juego bueno"
    assert limpiar_texto(None) == ""


def test_tfidf_entrena_con_particion_80_20_y_predice_todo():
    textos = POSITIVOS + NEGATIVOS
    etiquetas = [True] * len(POSITIVOS) + [False] * len(NEGATIVOS)

    r = train_predict_tfidf(textos, etiquetas)

    assert r["train_size"] == 48 and r["test_size"] == 12
    assert len(r["test_indices"]) == 12 and len(set(r["test_indices"])) == 12
    assert len(r["predictions"]) == len(textos)
    assert {row["label"] for row in r["report"]} == {"Positive", "Negative"}
    assert 0 <= r["accuracy"] <= 1
    assert r["predictions"][0]["label"] == "Positive"
    assert r["predictions"][-1]["label"] == "Negative"


def test_tfidf_misma_particion_con_la_misma_semilla():
    textos = POSITIVOS + NEGATIVOS
    etiquetas = [True] * len(POSITIVOS) + [False] * len(NEGATIVOS)
    assert train_predict_tfidf(textos, etiquetas)["test_indices"] == train_predict_tfidf(textos, etiquetas)["test_indices"]


@pytest.mark.parametrize("etiquetas", [[True] * 20, [False] * 20])
def test_tfidf_rechaza_una_sola_clase(etiquetas):
    with pytest.raises(TrainingDataError):
        train_predict_tfidf(["texto"] * 20, etiquetas)


def test_tfidf_rechaza_pocas_resenas():
    with pytest.raises(TrainingDataError):
        train_predict_tfidf(["a", "b"], [True, False])


@pytest.fixture(scope="module")
def lexicon():
    return LexiconModel()


def test_lexicon_usa_umbral_05(lexicon):
    pos, vacio = lexicon.predict(["juegazo, muy divertido", "   "])
    assert pos.label == "Positive" and pos.positive_score > 0.5
    assert vacio is None


@pytest.mark.skipif(not os.getenv("RUN_TRANSFORMER_TESTS"), reason="descarga ~435 MB; definir RUN_TRANSFORMER_TESTS=1")
def test_transformer_tres_clases():
    from app.models import TransformerModel

    model = TransformerModel()
    neg, vacio = model.predict(["El juego es muy aburrido", ""])
    assert neg.label == "Negative"
    assert neg.neutral is not None and neg.negative is not None
    assert vacio is None
