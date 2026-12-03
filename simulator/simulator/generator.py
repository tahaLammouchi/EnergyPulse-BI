"""
Générateur d'un événement de consommation à partir d'un événement météo.

Chaîne de génération (chaque étape respecte une contrainte physique) :
  1. P  (kW, puissance active moyenne horaire) = exp( GBM(heure, calendrier, météo) + bruit AR(1) )
  2. V  (V)  = a + b*P + bruit AR(1)                      -> la tension baisse quand la charge monte
  3. Q  (kVAR) = exp(a + b*log P + e), plafonné à 0.75*P  -> facteur de puissance >= 0.8
  4. S  (kVA)  = sqrt(P² + Q²)   et   I (A) = S*1000 / V  -> triangle des puissances, donc P <= V*I/1000
  5. sous-compteurs 1/2/3 : moyenne GBM + bruit Gamma, somme bornée par l'énergie active (P*1000/60 Wh/min)
  6. energy_kwh = P * 1 h                                 -> comme dans l'historique (energy_kwh = P)

Le tirage aléatoire est initialisé par l'horodatage : rejouer le même message redonne la même ligne.
"""
import math
from dataclasses import dataclass
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from .features import make_features


@dataclass
class PrevState:
    """Dernière ligne de consommation connue (lue dans le DW) + son contexte météo."""
    ts: pd.Timestamp
    p: float
    v: float
    temp: float
    rh: float
    temp_24h: float


class PhysicsError(ValueError):
    pass


class ConsumptionGenerator:
    def __init__(self, model_path: str):
        self.m = joblib.load(model_path)

    # ------------------------------------------------------------------
    def _mu(self, ts, temp, rh, temp_24h) -> float:
        X = make_features(ts, temp, rh, temp_24h)
        return float(self.m["gbm_p"].predict(X)[0])

    def generate(self, ts: pd.Timestamp, temp: float, rh: float, temp_24h: float,
                 prev: Optional[PrevState]) -> dict:
        m = self.m
        rng = np.random.default_rng(int(ts.value // 10**9))     # reproductible par horodatage
        hour = ts.hour

        # --- 1. puissance active : modèle + bruit AR(1) ---
        mu = self._mu(ts, temp, rh, temp_24h)
        eps_prev = 0.0
        if prev is not None:
            gap = max(1, int(round((ts - prev.ts).total_seconds() / 3600)))
            mu_prev = self._mu(prev.ts, prev.temp, prev.rh, prev.temp_24h)
            eps_prev = (math.log(max(prev.p, m["p_min"])) - mu_prev) * (m["phi"] ** gap)
        eps = m["phi"] * eps_prev + m["sigma_by_hour"][hour] * rng.standard_normal()
        p = float(np.clip(math.exp(mu + eps), m["p_min"], m["p_max"]))

        # --- 2. tension ---
        vm = m["volt"]
        u_prev = 0.0
        if prev is not None:
            u_prev = (prev.v - (vm["a"] + vm["b"] * prev.p)) * (vm["phi"] ** gap)
        u = vm["phi"] * u_prev + vm["sigma"] * rng.standard_normal()
        v = float(np.clip(vm["a"] + vm["b"] * p + u, vm["vmin"], vm["vmax"]))

        # --- 3. puissance réactive (facteur de puissance >= 0.8) ---
        qm = m["q"]
        q = math.exp(qm["a"] + qm["b"] * math.log(p) + qm["sigma"] * rng.standard_normal())
        q = float(min(q, qm["max_ratio"] * p))

        # --- 4. triangle des puissances -> intensité ---
        s_kva = math.hypot(p, q)
        i = s_kva * 1000.0 / v

        # --- 5. sous-compteurs (Wh/min moyens) bornés par l'énergie active disponible ---
        cap = p * 1000.0 / 60.0
        X = make_features(ts, temp, rh, temp_24h)
        X["logp"] = math.log(p)
        subs = []
        for mdl, shape in zip(m["gbm_s"], m["s_shapes"]):
            mean = max(float(mdl.predict(X)[0]), 1e-3)
            subs.append(float(rng.gamma(shape, mean / shape)))
        total = sum(subs)
        limit = 0.95 * cap
        if total > limit:
            subs = [s * limit / total for s in subs]

        row = dict(
            global_active_power=round(p, 6), global_reactive_power=round(q, 6),
            voltage=round(v, 6), global_intensity=round(i, 6),
            sub_metering_1=round(subs[0], 6), sub_metering_2=round(subs[1], 6),
            sub_metering_3=round(subs[2], 6), energy_kwh=round(p, 6),
        )
        check_physics(row)
        return row


def check_physics(r: dict, tol: float = 1e-3):
    """Contrôles de cohérence physique : lève PhysicsError si une contrainte est violée."""
    p, q, v, i = r["global_active_power"], r["global_reactive_power"], r["voltage"], r["global_intensity"]
    s_kva = v * i / 1000.0
    errors = []
    if not p > 0: errors.append("P <= 0")
    if q < 0: errors.append("Q < 0")
    if not 220 <= v <= 255: errors.append(f"tension hors plage ({v})")
    if s_kva + tol < p: errors.append("S < P (facteur de puissance > 1)")
    if abs(s_kva**2 - p**2 - q**2) > 1e-3 * max(1.0, s_kva**2): errors.append("S² != P² + Q²")
    if p / s_kva < 0.79: errors.append("facteur de puissance < 0.8")
    subs = r["sub_metering_1"] + r["sub_metering_2"] + r["sub_metering_3"]
    if min(r["sub_metering_1"], r["sub_metering_2"], r["sub_metering_3"]) < 0: errors.append("sous-compteur < 0")
    if subs > p * 1000.0 / 60.0 + tol: errors.append("sous-compteurs > énergie active")
    if abs(r["energy_kwh"] - p) > tol: errors.append("energy_kwh != P * 1h")
    if errors:
        raise PhysicsError("; ".join(errors))
