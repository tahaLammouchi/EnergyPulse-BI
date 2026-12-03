"""
Entraînement du modèle de consommation à partir du Data Warehouse (historique REAL + SIMULATED).

    python -m simulator.train_model

Ce qui est appris :
  1. gbm_p     : log(puissance active) = f(heure, jour, mois, météo, T moyenne 24 h ...)   [GBM]
  2. phi/sigma : bruit AR(1) sur les résidus (autocorrélation horaire réelle), écart-type par heure
  3. voltage   : V = a + b*P + u(AR1)   (chute de tension quand la charge monte)
  4. q         : log(Q) = a + b*log(P) + e  (puissance réactive liée à la puissance active)
  5. gbm_s     : sous-compteurs 1/2/3 (mean) + bruit Gamma, bornés par la puissance active
"""
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sqlalchemy import create_engine

from .config import DB, MODEL_PATH
from .features import FEATURES, make_features

HOLDOUT_DAYS = 365          # période de validation (hors apprentissage)
RECENT_YEARS = 3            # fenêtre pour calibrer bruit / tension / réactif (régime le plus récent)
P_MIN, P_MAX = 0.08, 6.5    # bornes physiques de puissance active (kW) observées dans l'historique

SQL = """
SELECT t.date_heure, c.source_id,
       c.global_active_power AS p, c.global_reactive_power AS q, c.voltage AS v,
       c.sub_metering_1 AS s1, c.sub_metering_2 AS s2, c.sub_metering_3 AS s3,
       m.temperature AS temp, m.relative_humidity AS rh
FROM fact_conso c
JOIN dim_temps  t ON t.temps_id = c.temps_id
JOIN fact_meteo m ON m.temps_id = c.temps_id AND m.localisation_id = c.localisation_id
WHERE c.localisation_id = 1
ORDER BY t.date_heure
"""


def load_dw() -> pd.DataFrame:
    url = (f"postgresql+psycopg2://{DB['user']}:{DB['password']}@{DB['host']}:{DB['port']}/{DB['dbname']}")
    df = pd.read_sql(SQL, create_engine(url), parse_dates=["date_heure"])
    df = df.sort_values("date_heure").reset_index(drop=True)
    df["temp_24h"] = df["temp"].rolling(24, min_periods=1).mean()     # même définition qu'au runtime
    return df


def hgb(**kw):
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                         min_samples_leaf=60, l2_regularization=1.0, random_state=42, **kw)


def fit_p(df):
    X = make_features(df.date_heure, df.temp, df.rh, df.temp_24h)
    return hgb().fit(X, np.log(df.p.clip(lower=P_MIN)))


def r2(y, yh):
    return 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)


def main():
    df = load_dw()
    print(f"DW chargé : {len(df)} lignes, {df.date_heure.min()} -> {df.date_heure.max()}")

    cut = df.date_heure.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    train, hold = df[df.date_heure <= cut], df[df.date_heure > cut].copy()

    # ---- 1. modèle de puissance (validation hors échantillon) ----
    m_val = fit_p(train)
    Xh = make_features(hold.date_heure, hold.temp, hold.rh, hold.temp_24h)
    hold["mu"] = m_val.predict(Xh)
    hold["eps"] = np.log(hold.p.clip(lower=P_MIN)) - hold["mu"]
    base = hold.groupby(hold.date_heure.dt.hour).p.transform("mean")      # référence naïve : profil horaire
    print(f"[puissance] R2(log) holdout = {r2(np.log(hold.p), hold.mu):.3f} | "
          f"MAE kW modèle = {np.abs(hold.p - np.exp(hold.mu)).mean():.3f} "
          f"vs profil horaire = {np.abs(hold.p - base).mean():.3f}")

    # ---- 2. bruit AR(1) sur les résidus ----
    e = hold["eps"].to_numpy()
    phi = float(np.clip(np.corrcoef(e[1:], e[:-1])[0, 1], 0.0, 0.97))
    innov = e[1:] - phi * e[:-1]
    h = hold.date_heure.dt.hour.to_numpy()[1:]
    sig = np.array([innov[h == k].std() for k in range(24)])
    sig = pd.Series(np.r_[sig, sig, sig]).rolling(3, center=True).mean().to_numpy()[24:48]   # lissage circulaire
    print(f"[bruit] phi={phi:.3f} | sigma(h) min/max = {sig.min():.3f}/{sig.max():.3f}")

    # ---- modèle final : refit sur tout l'historique ----
    gbm_p = fit_p(df)
    df["mu"] = gbm_p.predict(make_features(df.date_heure, df.temp, df.rh, df.temp_24h))
    rec = df[df.date_heure > df.date_heure.max() - pd.Timedelta(days=365 * RECENT_YEARS)].copy()

    # ---- 3. tension : V = a + b*P + u ----
    b, a = np.polyfit(rec.p, rec.v, 1)
    u = (rec.v - (a + b * rec.p)).to_numpy()
    phi_v = float(np.clip(np.corrcoef(u[1:], u[:-1])[0, 1], 0.0, 0.97))
    sig_v = float((u[1:] - phi_v * u[:-1]).std())
    print(f"[tension] V = {a:.2f} {b:+.2f}*P | phi_v={phi_v:.2f} sigma_v={sig_v:.2f}")

    # ---- 4. réactif : log Q = a + b log P + e ----
    ok = (rec.q > 0) & (rec.p > 0)
    bq, aq = np.polyfit(np.log(rec.p[ok]), np.log(rec.q[ok]), 1)
    sig_q = float((np.log(rec.q[ok]) - (aq + bq * np.log(rec.p[ok]))).std())
    print(f"[reactif] log Q = {aq:.2f} + {bq:.2f} log P | sigma={sig_q:.2f}")

    # ---- 5. sous-compteurs : moyenne par GBM (feature supplémentaire = log P) + bruit Gamma ----
    def sub_X(d):
        X = make_features(d.date_heure, d.temp, d.rh, d.temp_24h)
        X["logp"] = np.log(d.p.clip(lower=P_MIN)).to_numpy()
        return X

    gbm_s, shapes = [], []
    Xs, Xr = sub_X(df), sub_X(rec)
    for k in (1, 2, 3):
        mdl = hgb().fit(Xs, df[f"s{k}"])
        pred = np.clip(mdl.predict(Xr), 1e-3, None)
        ratio = rec[f"s{k}"].to_numpy() / pred
        shape = float(np.clip(1.0 / max(ratio.var(), 1e-6), 0.4, 60.0))
        gbm_s.append(mdl); shapes.append(shape)
        print(f"[sub_metering_{k}] shape gamma = {shape:.2f}")

    bundle = dict(
        gbm_p=gbm_p, gbm_s=gbm_s, s_shapes=shapes, phi=phi, sigma_by_hour=sig,
        volt=dict(a=float(a), b=float(b), phi=phi_v, sigma=sig_v, vmin=225.0, vmax=252.0),
        q=dict(a=float(aq), b=float(bq), sigma=sig_q, max_ratio=0.75),
        p_min=P_MIN, p_max=P_MAX, features=FEATURES,
        trained_at=datetime.now().isoformat(timespec="seconds"),
        trained_on=[str(df.date_heure.min()), str(df.date_heure.max())],
    )
    os.makedirs(os.path.dirname(MODEL_PATH) or ".", exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    print(f"Modèle enregistré -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
