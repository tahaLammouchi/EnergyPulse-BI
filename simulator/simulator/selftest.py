"""
Auto-test hors ligne du générateur (sans RabbitMQ ni écriture en base) :
génère 1 an d'événements à partir de la météo de l'an dernier et vérifie les contraintes physiques
+ la cohérence statistique avec l'historique.

    python -m simulator.selftest
"""
import numpy as np
import pandas as pd

from .config import MODEL_PATH
from .db import _temp_24h
from .generator import ConsumptionGenerator, PrevState, check_physics
from .train_model import load_dw


def main():
    df = load_dw()
    gen = ConsumptionGenerator(MODEL_PATH)
    last = df[df.date_heure > df.date_heure.max() - pd.Timedelta(days=365)].reset_index(drop=True)
    prev, rows = None, []
    for r in last.itertuples():
        out = gen.generate(r.date_heure, r.temp, r.rh, r.temp_24h, prev)   # lève PhysicsError si violation
        check_physics(out)
        rows.append(out)
        prev = PrevState(r.date_heure, out["global_active_power"], out["voltage"], r.temp, r.rh, r.temp_24h)
    sim = pd.DataFrame(rows)
    ref = last
    print(f"{len(sim)} événements générés — aucune violation physique\n")
    cmp = pd.DataFrame({
        "réel moy": [ref.p.mean(), ref.q.mean(), ref.v.mean(), ref.s3.mean()],
        "simulé moy": [sim.global_active_power.mean(), sim.global_reactive_power.mean(),
                       sim.voltage.mean(), sim.sub_metering_3.mean()],
        "réel std": [ref.p.std(), ref.q.std(), ref.v.std(), ref.s3.std()],
        "simulé std": [sim.global_active_power.std(), sim.global_reactive_power.std(),
                       sim.voltage.std(), sim.sub_metering_3.std()],
    }, index=["P (kW)", "Q (kVAR)", "V (V)", "sub3"]).round(3)
    print(cmp, "\n")
    c = lambda a, b: np.corrcoef(a, b)[0, 1]
    print(f"corr(P, T)    réel {c(ref.p, ref.temp):+.2f} | simulé {c(sim.global_active_power, ref.temp):+.2f}")
    print(f"corr(P, V)    réel {c(ref.p, ref.v):+.2f} | simulé {c(sim.global_active_power, sim.voltage):+.2f}")
    print(f"autocorr P(1) réel {ref.p.autocorr(1):.2f} | simulé {sim.global_active_power.autocorr(1):.2f}")
    hr = pd.DataFrame({"réel": ref.groupby(ref.date_heure.dt.hour).p.mean().values,
                       "simulé": sim.groupby(ref.date_heure.dt.hour.values).global_active_power.mean().values})
    print(f"profil horaire : écart moyen absolu = {np.abs(hr['réel'] - hr['simulé']).mean():.3f} kW")


if __name__ == "__main__":
    main()
