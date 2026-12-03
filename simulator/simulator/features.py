"""
Features partagées entre l'entraînement et la génération temps réel
(un seul code = pas de décalage train/serve).
"""
import numpy as np
import pandas as pd

FEATURES = ["hour", "dow", "month", "is_weekend", "temp", "rh",
            "temp_24h", "hdd", "cdd", "doy_sin", "doy_cos"]
HDD_BASE = 15.0   # degrés-jours de chauffage : max(0, 15 - T)
CDD_BASE = 22.0   # degrés-jours de climatisation : max(0, T - 22)


def make_features(ts, temp, rh, temp_24h) -> pd.DataFrame:
    """ts, temp, rh, temp_24h : scalaires ou séquences de même longueur."""
    ts = pd.DatetimeIndex(np.atleast_1d(ts))
    temp = np.atleast_1d(np.asarray(temp, dtype=float))
    rh = np.atleast_1d(np.asarray(rh, dtype=float))
    t24 = np.atleast_1d(np.asarray(temp_24h, dtype=float))
    doy = ts.dayofyear.to_numpy()
    return pd.DataFrame({
        "hour": ts.hour.to_numpy(),
        "dow": ts.dayofweek.to_numpy(),
        "month": ts.month.to_numpy(),
        "is_weekend": (ts.dayofweek.to_numpy() >= 5).astype(int),
        "temp": temp,
        "rh": rh,
        "temp_24h": t24,
        "hdd": np.maximum(0.0, HDD_BASE - temp),
        "cdd": np.maximum(0.0, temp - CDD_BASE),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25),
    })[FEATURES]
