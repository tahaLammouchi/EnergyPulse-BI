"""Configuration du simulateur (variables d'environnement, valeurs par défaut = docker-compose)."""
import os

DB = dict(
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", "5432")),
    dbname=os.getenv("DB_NAME", "energypulse_dw"),
    user=os.getenv("DB_USER", "energypulse"),
    password=os.getenv("DB_PASSWORD", "energypulse"),
)

RABBIT = dict(
    host=os.getenv("RABBIT_HOST", "localhost"),
    port=int(os.getenv("RABBIT_PORT", "5672")),
    user=os.getenv("RABBIT_USER", "energypulse"),
    password=os.getenv("RABBIT_PASSWORD", "energypulse"),
)

# Topologie RabbitMQ (doit rester identique à rabbitmq/definitions.json)
QUEUE = "energypulse.meteo"
DLX = "energypulse.dlx"
DLQ = "energypulse.meteo.dlq"
DLQ_ROUTING_KEY = "meteo.dead"

LOCALISATION_ID = int(os.getenv("LOCALISATION_ID", "1"))     # Sceaux
SOURCE_ID_SIMULATED = 2                                      # dim_source_conso : SIMULATED
SOURCE_METEO_REALTIME = 2                                    # dim_source_meteo : REALTIME

MODEL_PATH = os.getenv("MODEL_PATH", "models/consumption_model.joblib")
