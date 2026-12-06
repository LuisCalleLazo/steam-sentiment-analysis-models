FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/models/huggingface \
    NLTK_DATA=/models/nltk

# PyTorch solo CPU (mucho más ligero que la versión con CUDA)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Descarga los recursos de NLTK y el modelo RoBERTuito en la imagen para no depender de
# internet al arrancar.
RUN python -c "import nltk; [nltk.download(r, download_dir='/models/nltk') for r in ('punkt','punkt_tab','stopwords')]" \
 && python -c "from pysentimiento import create_analyzer; create_analyzer(task='sentiment', lang='es')"

COPY app ./app
EXPOSE 8000

# "healthy" cuando los tres modelos terminaron de cargar (tarda ~1 minuto al arrancar).
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import json,urllib.request,sys; d=json.load(urllib.request.urlopen('http://127.0.0.1:8000/health')); sys.exit(0 if d['status']=='ok' else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
