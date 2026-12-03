"""
Consumer RabbitMQ : météo -> consommation simulée -> PostgreSQL.

Garanties :
  * ack MANUEL, envoyé seulement APRÈS le COMMIT PostgreSQL  -> aucun message perdu
  * écriture idempotente (ON CONFLICT DO NOTHING + test d'existence) -> pas de doublon si redélivrance
  * prefetch = 1 et un seul consumer                         -> ordre chronologique conservé
  * message invalide ou erreur persistante                   -> dead-letter queue (jamais bloquant)
  * panne PostgreSQL / RabbitMQ                              -> reconnexion automatique, message remis en file
  * au démarrage, tous les messages restés dans la queue sont consommés (queue durable + messages persistants)
"""
import json
import logging
import signal
import time

import pandas as pd
import pika
import psycopg2

from . import db
from .config import (DLQ, DLQ_ROUTING_KEY, DLX, LOCALISATION_ID, MODEL_PATH, QUEUE, RABBIT)
from .generator import ConsumptionGenerator, PhysicsError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("pika").setLevel(logging.WARNING)
log = logging.getLogger("consumer")


class InvalidEvent(ValueError):
    pass


def parse_event(body: bytes) -> dict:
    try:
        e = json.loads(body)
        ts = pd.Timestamp(e["date_heure"])
        if ts.tzinfo is not None:
            ts = ts.tz_localize(None)
        ts = ts.floor("h")
        temp, rh = float(e["temperature"]), float(e["relative_humidity"])
    except Exception as exc:                                   # JSON, clé manquante, type, date
        raise InvalidEvent(f"message illisible : {exc}") from exc
    if not (-60 <= temp <= 60 and 0 <= rh <= 100):
        raise InvalidEvent(f"valeurs météo hors plage : T={temp} RH={rh}")
    if int(e.get("localisation_id", LOCALISATION_ID)) != LOCALISATION_ID:
        raise InvalidEvent("localisation inconnue")
    return {"ts": ts, "temp": temp, "rh": rh, "event_id": e.get("event_id", str(ts))}


class Worker:
    def __init__(self):
        self.gen = ConsumptionGenerator(MODEL_PATH)
        self.conn = None
        self.stop = False

    # ---------------- traitement d'un événement (1 transaction) ----------------
    def process(self, ev: dict) -> str:
        if self.conn is None or self.conn.closed:
            self.conn = db.connect()
        cur = self.conn.cursor()
        try:
            if db.conso_exists(cur, ev["ts"]):                      # déjà traité -> doublon ignoré
                self.conn.commit()
                return "duplicate"
            t24, prev = db.load_context(cur, ev["ts"], ev["temp"])
            row = self.gen.generate(ev["ts"], ev["temp"], ev["rh"], t24, prev)
            db.store(cur, ev["ts"], ev["temp"], ev["rh"], row)
            self.conn.commit()
            return f"stored P={row['global_active_power']:.3f}kW V={row['voltage']:.1f}V"
        except Exception:
            self.conn.rollback()
            raise

    # ---------------- callback RabbitMQ ----------------
    def on_message(self, ch, method, props, body):
        tag = method.delivery_tag
        try:
            ev = parse_event(body)
        except InvalidEvent as exc:
            log.error("REJET -> DLQ : %s | %r", exc, body[:200])
            ch.basic_nack(tag, requeue=False)
            return
        try:
            status = self.process(ev)
            ch.basic_ack(tag)                                       # ack APRÈS commit
            log.info("%s  %s", ev["ts"], status)
        except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
            log.warning("PostgreSQL indisponible (%s) -> message remis en file, nouvel essai dans 10 s", exc)
            self.conn = None
            time.sleep(10)
            ch.basic_nack(tag, requeue=True)
        except PhysicsError as exc:
            log.error("INCOHÉRENCE PHYSIQUE %s : %s -> DLQ", ev["ts"], exc)
            ch.basic_nack(tag, requeue=False)
        except Exception as exc:
            if method.redelivered:
                log.exception("Échec définitif %s -> DLQ", ev["ts"])
                ch.basic_nack(tag, requeue=False)
            else:
                log.warning("Erreur %s (%s) -> 1 nouvel essai", ev["ts"], exc)
                ch.basic_nack(tag, requeue=True)

    # ---------------- boucle principale avec reconnexion ----------------
    def run(self):
        signal.signal(signal.SIGTERM, self._shutdown)
        signal.signal(signal.SIGINT, self._shutdown)
        creds = pika.PlainCredentials(RABBIT["user"], RABBIT["password"])
        params = pika.ConnectionParameters(RABBIT["host"], RABBIT["port"], credentials=creds,
                                           heartbeat=60, blocked_connection_timeout=300)
        while not self.stop:
            try:
                self.connection = pika.BlockingConnection(params)
                ch = self.connection.channel()
                self.channel = ch
                declare_topology(ch)
                ch.basic_qos(prefetch_count=1)
                backlog = ch.queue_declare(QUEUE, passive=True).method.message_count
                log.info("Connecté à RabbitMQ — %d message(s) en attente dans '%s'", backlog, QUEUE)
                ch.basic_consume(QUEUE, on_message_callback=self.on_message, auto_ack=False)
                ch.start_consuming()
            except (pika.exceptions.AMQPConnectionError, pika.exceptions.AMQPChannelError,
                    pika.exceptions.StreamLostError) as exc:
                if self.stop:
                    break
                log.warning("RabbitMQ indisponible (%s) -> reconnexion dans 5 s", exc)
                time.sleep(5)
        log.info("Arrêt propre.")

    def _shutdown(self, *_):
        log.info("Signal d'arrêt reçu : fin du message en cours puis arrêt")
        self.stop = True
        try:
            self.connection.add_callback_threadsafe(self.channel.stop_consuming)
        except Exception:
            pass


def declare_topology(ch):
    """Déclaration idempotente (identique à rabbitmq/definitions.json)."""
    ch.exchange_declare(DLX, exchange_type="direct", durable=True)
    ch.queue_declare(DLQ, durable=True)
    ch.queue_bind(DLQ, DLX, routing_key=DLQ_ROUTING_KEY)
    ch.queue_declare(QUEUE, durable=True, arguments={
        "x-dead-letter-exchange": DLX, "x-dead-letter-routing-key": DLQ_ROUTING_KEY})


if __name__ == "__main__":
    import os
    # Le modèle est produit par "python -m simulator.train_model" : on l'attend sans planter en boucle.
    while not os.path.exists(MODEL_PATH):
        log.warning("Modèle introuvable (%s). Lancez : docker compose run --rm simulator python -m simulator.train_model "
                    "— nouvel essai dans 30 s", MODEL_PATH)
        time.sleep(30)
    Worker().run()
