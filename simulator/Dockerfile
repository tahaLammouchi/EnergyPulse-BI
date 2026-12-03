
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    TZ=Europe/Paris

WORKDIR /app

# Installer les dépendances Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code source
COPY simulator ./simulator

# Copier les modèles entraînés
COPY models ./models

# Démarrer le Consumer RabbitMQ
CMD ["python", "-m", "simulator.consumer"]
