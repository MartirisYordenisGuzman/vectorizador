# Versión web (Hugging Face Spaces u otro servicio con Docker).
#   docker build -t vectorizador . && docker run -p 7860:7860 vectorizador
FROM python:3.12-slim

# Real-ESRGAN usa Vulkan: sin gráfica, lavapipe (Mesa) la emula en la CPU
RUN apt-get update \
 && apt-get install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# Hugging Face ejecuta el contenedor con el usuario 1000
RUN useradd -m -u 1000 app
WORKDIR /app
RUN chown app:app /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=app:app server.py fitting.py ai.py index.html LICENSE THIRD_PARTY_NOTICES.md ./
USER app

# sólo el modelo Ligero, descargado de la versión oficial y verificado con SHA-256
ENV VECTORIZADOR_AI_MODELS=light
RUN python -c "import ai; ai._install('light'); assert ai.installed('light'), ai._job"

ENV HOST=0.0.0.0 \
    PORT=7860 \
    VECTORIZADOR_WEB=1 \
    MAX_JOBS=2 \
    PYTHONUNBUFFERED=1
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/health')"
CMD ["python", "server.py"]
