# Steam Sentiment Analysis — Servicio de modelos

Servicio HTTP en Python (FastAPI) que ejecuta los **tres modelos del cuaderno
`ScriptModelos/ComentariosSteam.ipynb`** (carpeta del proyecto) sobre las reseñas
de Steam. La API .NET ([`steam-sentiment-analysis-api`](https://github.com/TarkusVI1/steam-sentiment-analysis-api)) lo llama
mientras sincroniza las reseñas, guarda los resultados en MongoDB y el dashboard
([`steam-sentiment-analysis-wpa`](https://github.com/TarkusVI1/steam-sentiment-analysis-wpa)) los compara en la pestaña
**«Modelos de análisis»**.

Se mantiene en Python porque los tres modelos son librerías de Python; el código reproduce el del
cuaderno (misma limpieza de texto, mismo umbral, mismos parámetros de TF-IDF y la misma partición).

## Los tres modelos

| Nivel | Modelo | Librería | Entrada | Salida |
|-------|--------|----------|---------|--------|
| 1 | Basado en léxico | `sentiment-analysis-spanish` | texto original | probabilidad de positividad 0–1; **positivo si > 0,5** |
| 2 | TF-IDF + regresión logística | `scikit-learn` + `nltk` | texto limpio | positivo / negativo |
| 3 | Transformer RoBERTuito | `pysentimiento` | texto original | positivo / neutral / negativo con sus probabilidades |

* **Nivel 1.** Aunque el cuaderno lo llama «basado en léxico», internamente la librería usa un
  vectorizador de n-gramas y un clasificador Naive Bayes ya entrenados (2019). No se entrena con las
  reseñas del juego. Carga con la versión actual de scikit-learn (avisa del cambio de versión, se
  silencia).
* **Nivel 2.** Igual que el cuaderno: `limpiar_texto` (minúsculas, solo letras, `word_tokenize`,
  sin stopwords en español de NLTK), `train_test_split(test_size=0.2, random_state=42)`,
  `TfidfVectorizer(max_features=1000)` y `LogisticRegression()`, con la recomendación de Steam
  (`voted_up`) como etiqueta. Se entrena con las reseñas de **cada juego** y luego predice todas.
  Devuelve el `classification_report` del 20 % de prueba y los índices de ese conjunto.
* **Nivel 3.** `create_analyzer(task="sentiment", lang="es")`. La primera vez descarga el modelo
  `pysentimiento/robertuito-sentiment-analysis` de Hugging Face (~435 MB) y lo guarda en caché.

## Estructura

```
steam-sentiment-analysis-models/
├── app/
│   ├── main.py            # FastAPI: /health, /models, /predict, /tfidf/train-predict
│   ├── models.py          # los tres modelos
│   └── preprocessing.py   # limpiar_texto del cuaderno
├── tests/                 # pytest
├── requirements.txt
├── requirements-dev.txt
└── Dockerfile
```

## Requisitos e instalación

* Python 3.10 – 3.13.
* ~2 GB libres (PyTorch, Transformers y el modelo RoBERTuito).

```powershell
cd steam-sentiment-analysis-models
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# PyTorch solo CPU (mucho más ligero que la versión con CUDA)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
```

## Ejecución

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Los modelos se cargan en segundo plano al arrancar (léxico ~15 s, Transformer ~30 s; la primera vez
además descarga los recursos de NLTK y el modelo de Hugging Face). Mientras tanto `/health` responde
`"loading"` y `/predict` espera a que terminen. Documentación interactiva: `http://127.0.0.1:8000/docs`.

Variables de entorno opcionales: `MAX_BATCH` (textos por `/predict`, 500), `MAX_TRAINING`
(textos por entrenamiento, 100.000) y `LOAD_WAIT_SECONDS` (espera máxima de carga, 300). Con Docker
Compose se leen del archivo `.env` (plantilla en `.env.example`); ejecutándolo sin Docker se toman de
las variables de entorno normales.

El servicio **no se conecta a MongoDB**: la API le envía los textos y guarda los resultados. La
conexión a MongoDB solo se configura en la API.

## Endpoints

| Método | Ruta | Descripción |
|--------|------|-------------|
| GET | `/health` | Estado de cada modelo: `ready`, `loading` o `error`. |
| GET | `/models` | Descripción de los tres modelos. |
| POST | `/predict` | `{"texts": [...]}` → léxico y Transformer de cada texto, en el mismo orden. Un texto vacío devuelve `null`. |
| POST | `/tfidf/train-predict` | `{"texts": [...], "labels": [true, ...]}` → exactitud, `classification_report`, tamaños de entrenamiento/prueba, `test_indices` y la predicción de cada texto. Responde `422` si hay menos de 10 textos o una sola clase. |

Las etiquetas se devuelven como `Positive`, `Neutral` y `Negative`.

## Pruebas

```powershell
pytest
# Incluye la prueba del Transformer (descarga el modelo la primera vez):
$env:RUN_TRANSFORMER_TESTS = "1"; pytest
```

## Docker

```powershell
docker build -t steam-sentiment-models .
docker run -d -p 8000:8000 steam-sentiment-models
```

La imagen ya incluye los recursos de NLTK y el modelo RoBERTuito, así que no necesita internet al
arrancar.

Para el servidor (red `steam-sentiment` junto a la API, GitHub Actions, `docker-compose.yml` y cómo
conectar la API) ver **[DESPLIEGUE.md](DESPLIEGUE.md)**.

## Integración con la API

La API .NET lo usa con la sección `ModelService` de su `appsettings.json` (`BaseUrl`, por defecto
`http://localhost:8000`). Si el servicio no responde, la API sigue funcionando: las reseñas se guardan
igual y los resultados de los modelos se completan en la siguiente sincronización. Ver el README de
la API para el flujo completo y cómo se comparan los modelos.
