"""Accès au Data Warehouse : contexte (lignes précédentes) et écriture atomique et idempotente."""
import pandas as pd
import psycopg2

from .calendar_utils import dim_temps_row
from .config import DB, LOCALISATION_ID, SOURCE_ID_SIMULATED, SOURCE_METEO_REALTIME
from .generator import PrevState


def connect():
    conn = psycopg2.connect(connect_timeout=10, **DB)
    conn.autocommit = False
    return conn


def _temp_24h(series: list, ts: pd.Timestamp, temp_now=None) -> float:
    """Moyenne de température sur les 24 h se terminant à ts (incluse). series = [(ts, temp), ...]."""
    lo = ts - pd.Timedelta(hours=24)
    vals = [t for (d, t) in series if lo < d < ts and t is not None]
    if temp_now is not None:
        vals.append(temp_now)
    elif any(d == ts for d, _ in series):
        vals.append(next(t for d, t in series if d == ts))
    return float(sum(vals) / len(vals)) if vals else float("nan")


def load_context(cur, ts: pd.Timestamp, temp: float):
    """Retourne (temp_24h pour l'événement, PrevState ou None)."""
    cur.execute("""
        SELECT t.date_heure, m.temperature
        FROM fact_meteo m JOIN dim_temps t USING (temps_id)
        WHERE m.localisation_id = %s AND t.date_heure < %s AND t.date_heure >= %s
        ORDER BY t.date_heure
    """, (LOCALISATION_ID, ts, ts - pd.Timedelta(hours=49)))
    series = [(pd.Timestamp(d), None if x is None else float(x)) for d, x in cur.fetchall()]
    t24 = _temp_24h(series, ts, temp_now=temp)

    cur.execute("""
        SELECT t.date_heure, c.global_active_power, c.voltage, m.temperature, m.relative_humidity
        FROM fact_conso c
        JOIN dim_temps t  ON t.temps_id = c.temps_id
        JOIN fact_meteo m ON m.temps_id = c.temps_id AND m.localisation_id = c.localisation_id
        WHERE c.localisation_id = %s AND t.date_heure < %s
        ORDER BY t.date_heure DESC LIMIT 1
    """, (LOCALISATION_ID, ts))
    r = cur.fetchone()
    if r is None:
        return t24, None
    pts = pd.Timestamp(r[0])
    return t24, PrevState(ts=pts, p=float(r[1]), v=float(r[2]), temp=float(r[3]), rh=float(r[4]),
                          temp_24h=_temp_24h(series, pts))


def conso_exists(cur, ts) -> bool:
    cur.execute("""SELECT 1 FROM fact_conso c JOIN dim_temps t USING (temps_id)
                   WHERE t.date_heure = %s AND c.localisation_id = %s""", (ts, LOCALISATION_ID))
    return cur.fetchone() is not None


def store(cur, ts: pd.Timestamp, temp: float, rh: float, conso: dict) -> dict:
    """Écrit dim_temps + fact_meteo + fact_conso (dans la transaction courante). Idempotent."""
    d = dim_temps_row(ts)
    cur.execute("""
        INSERT INTO dim_temps (date_heure, date, heure, jour, jour_semaine, semaine,
                               mois, nom_mois, trimestre, annee, est_weekend)
        VALUES (%(date_heure)s, %(date)s, %(heure)s, %(jour)s, %(jour_semaine)s, %(semaine)s,
                %(mois)s, %(nom_mois)s, %(trimestre)s, %(annee)s, %(est_weekend)s)
        ON CONFLICT (date_heure) DO NOTHING
    """, d)
    cur.execute("SELECT temps_id FROM dim_temps WHERE date_heure = %s", (d["date_heure"],))
    temps_id = cur.fetchone()[0]

    cur.execute("""
        INSERT INTO fact_meteo (temps_id, localisation_id, source_meteo_id, temperature, relative_humidity)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT ON CONSTRAINT uq_fact_meteo DO NOTHING
    """, (temps_id, LOCALISATION_ID, SOURCE_METEO_REALTIME, temp, rh))
    meteo_inserted = cur.rowcount

    cur.execute("""
        INSERT INTO fact_conso (temps_id, localisation_id, source_id,
            global_active_power, global_reactive_power, voltage, global_intensity,
            sub_metering_1, sub_metering_2, sub_metering_3, energy_kwh)
        VALUES (%(temps_id)s, %(loc)s, %(src)s, %(global_active_power)s, %(global_reactive_power)s,
                %(voltage)s, %(global_intensity)s, %(sub_metering_1)s, %(sub_metering_2)s,
                %(sub_metering_3)s, %(energy_kwh)s)
        ON CONFLICT ON CONSTRAINT uq_fact_conso DO NOTHING
    """, {**conso, "temps_id": temps_id, "loc": LOCALISATION_ID, "src": SOURCE_ID_SIMULATED})
    return {"temps_id": temps_id, "meteo_inserted": meteo_inserted, "conso_inserted": cur.rowcount}
