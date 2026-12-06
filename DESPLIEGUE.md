# Despliegue con Docker del servicio de modelos

Instrucciones para levantar `steam-sentiment-models` en el mismo servidor que la API
(`steam-api`). Sigue el mismo esquema que ya usa la API: imagen en GitHub Container Registry,
despliegue por SSH y red Docker `steam-sentiment`.

```
                  red Docker "steam-sentiment"
 ┌──────────────────────────────────────────────────────────┐
 │  steam-api (puerto 5002 → 8080)  ──HTTP──►  steam-models  │
 │                                              (8000)       │
 └──────────────────────────────────────────────────────────┘
```

La API llama al servicio por `http://steam-models:8000`. El servicio **no** necesita MongoDB ni
salir a internet (los modelos ya vienen dentro de la imagen).

## Requisitos del servidor

* Docker (el mismo del servidor donde corre `steam-api`).
* **RAM:** unos 2–3 GB libres para este contenedor (el Transformer ocupa ~1,5 GB al cargarse).
* **Disco:** unos 4 GB para la imagen (PyTorch CPU + modelo RoBERTuito).

## Opción A · Automático con GitHub Actions (recomendada)

El archivo `.github/workflows/ci-cd.yml` hace en cada push a `main`: pruebas → construye la imagen →
la sube a `ghcr.io/tarkusvi1/steam-sentiment-analysis-models` → la despliega por SSH.

1. En GitHub, en este repositorio: **Settings → Secrets and variables → Actions → New repository
   secret**, crea los mismos tres secretos que ya tiene el repositorio de la API:

   | Secreto | Valor |
   |---------|-------|
   | `SSH_HOST` | IP o dominio del servidor |
   | `SSH_USER` | usuario SSH |
   | `SSH_KEY` | clave privada SSH |

   (`GITHUB_TOKEN` lo pone GitHub automáticamente.)
2. Haz un push a `main`, o ejecuta el workflow a mano en **Actions → CI/CD Pipeline - Steam
   Sentiment Models → Run workflow**. La primera construcción tarda unos 10–15 minutos.
3. Sigue con [Conectar la API](#conectar-la-api).

## Opción B · A mano en el servidor

```bash
git clone https://github.com/TarkusVI1/steam-sentiment-analysis-models.git
cd steam-sentiment-analysis-models

docker network create steam-sentiment || true   # la red de la API (si ya existe, no pasa nada)
docker compose up -d --build                     # construye y levanta 'steam-models'
```

Sin Docker Compose:

```bash
docker build -t steam-sentiment-models .
docker run -d -p 127.0.0.1:8000:8000 --network steam-sentiment \
  --name steam-models --restart unless-stopped steam-sentiment-models
```

## Conectar la API

La API ya trae el código para usar los modelos (sección `ModelService` de su `appsettings.json`),
pero por defecto busca el servicio en `http://localhost:8000`, que dentro de su contenedor no existe.
Hay que indicarle la dirección dentro de la red Docker.

**Ya está hecho en el despliegue automático:** el `docker run` del paso 4 de
`.github/workflows/ci-cd.yml` en **steam-sentiment-analysis-api** incluye la variable (desde el commit
`a50d0f4`):

```bash
docker run -d -p 5002:8080 \
  -e "MongoDbSettings__ConnectionString=$CONNECTION_STRING" \
  -e "ModelService__BaseUrl=http://steam-models:8000" \
  --network steam-sentiment \
  --add-host=host.docker.internal:host-gateway \
  --name steam-api \
  --restart unless-stopped \
  $IMAGE:latest
```

Si la API se levanta a mano (fuera de ese workflow), hay que añadir la misma opción
`-e "ModelService__BaseUrl=http://steam-models:8000"`.

> La imagen de la API tiene que estar construida con el código que incluye los modelos
> (`Services/Models/`, `Controllers/ModelsController.cs`). Si no, la API funciona igual pero no
> llama al servicio.

## Comprobar que funciona

```bash
# 1. El contenedor queda "healthy" cuando los tres modelos terminaron de cargar (~1 minuto)
docker ps --filter name=steam-models

# 2. Estado de los modelos desde el servidor
curl http://127.0.0.1:8000/health
# {"status":"ok","models":{"lexicon":"ready","tfidf":"ready","transformer":"ready"},"errors":{}}

# 3. La API ve el servicio
curl http://127.0.0.1:5002/api/models/status
# {"available":true, ...}

# Registros
docker logs -f steam-models
```

En la página, la pestaña **«Modelos de análisis»** debe decir «Servicio de modelos disponible».
Las reseñas que ya estaban guardadas se analizan con los tres modelos la próxima vez que se pulse
**«Actualizar reseñas»** (o **«Analizar pendientes»** en esa pestaña).

## Si algo falla

| Síntoma | Causa probable | Solución |
|---------|----------------|----------|
| La página dice «Servicio de modelos no disponible» | El contenedor `steam-models` no está corriendo, la API se levantó sin `ModelService__BaseUrl`, o los contenedores no están en la misma red | Revisa [Conectar la API](#conectar-la-api) y `docker network inspect steam-sentiment` (deben aparecer `steam-api` y `steam-models`) |
| `/health` dice `"loading"` | Los modelos se están cargando | Espera ~1 minuto |
| El contenedor se reinicia solo | Falta memoria | `docker logs steam-models`; el servidor necesita 2–3 GB libres |
| El workflow falla en `deploy` | Faltan los secretos SSH en este repositorio | Crea `SSH_HOST`, `SSH_USER` y `SSH_KEY` (Opción A, paso 1) |

Si el servicio está caído, la API y la página siguen funcionando: solo se pausa el análisis con los
tres modelos y se completa cuando el servicio vuelve.
