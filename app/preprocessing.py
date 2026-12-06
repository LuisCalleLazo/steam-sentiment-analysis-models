"""Limpieza de texto del cuaderno ScriptModelos/ComentariosSteam.ipynb (celda "pre procesando").

Se usa solo para el modelo TF-IDF, igual que en el cuaderno: el léxico y el Transformer reciben
el texto original.
"""

import re
import threading

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

_NLTK_RESOURCES = {
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "stopwords": "corpora/stopwords",
}
_lock = threading.Lock()
_stop_words: set[str] | None = None


def ensure_nltk() -> None:
    """Descarga los recursos de NLTK que usa el cuaderno si aún no están instalados."""
    for name, path in _NLTK_RESOURCES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


def _spanish_stop_words() -> set[str]:
    global _stop_words
    with _lock:
        if _stop_words is None:
            ensure_nltk()
            _stop_words = set(stopwords.words("spanish"))
        return _stop_words


def limpiar_texto(texto) -> str:
    """Idéntica a la función del cuaderno."""
    if not isinstance(texto, str):
        return ""

    # Garantiza que los recursos de NLTK (tokenizador y stopwords) estén descargados.
    stop_words = _spanish_stop_words()

    # 1. Convertir todo a minúsculas
    texto = texto.lower()

    # 2. Eliminar caracteres especiales, números y puntuación (deja solo letras)
    texto = re.sub(r"[^a-záéíóúñü\s]", "", texto)

    # 3. Tokenización: dividir el texto en palabras sueltas
    tokens = word_tokenize(texto)

    # 4. Eliminar las stop words
    tokens_limpios = [palabra for palabra in tokens if palabra not in stop_words]

    # 5. Volver a unir las palabras en una sola cadena de texto
    return " ".join(tokens_limpios)
