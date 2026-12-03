"""Construction d'une ligne dim_temps (mêmes conventions que load_data.py : noms FR, semaine ISO)."""
import pandas as pd

JOURS = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]
MOIS = ["Janvier", "Février", "Mars", "Avril", "Mai", "Juin", "Juillet",
        "Août", "Septembre", "Octobre", "Novembre", "Décembre"]


def dim_temps_row(ts: pd.Timestamp) -> dict:
    return {
        "date_heure": ts.to_pydatetime(),
        "date": ts.date(),
        "heure": ts.hour,
        "jour": ts.day,
        "jour_semaine": JOURS[ts.dayofweek],
        "semaine": int(ts.isocalendar().week),
        "mois": ts.month,
        "nom_mois": MOIS[ts.month - 1],
        "trimestre": (ts.month - 1) // 3 + 1,
        "annee": ts.year,
        "est_weekend": ts.dayofweek >= 5,
    }
