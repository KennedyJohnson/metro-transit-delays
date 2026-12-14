"""Synthetic ablation for the per-stop late/early history and the route-hour shrinkage prior (dev tool, not run by
pytest).

    python tests/ablation.py

No production data is touched: this generates departures with the structure the changes are meant to capture (a
per-route rush-hour profile, stops that are noisier than others at the same average delay) and trains the same
three LightGBM models with the same settings as model/train.py, once per variant. The numbers show whether the
changes extract that structure; they cannot show the real-world gain, which needs the daily retrain to confirm.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "model")]
import features as F  # noqa: E402
import train  # noqa: E402

OLD = ["hour", "dow", "holiday", "progress", "stop_idx", "start_hour", "rd_mean", "rd_late", "rd_early",
       "trip_mean", "trip_late", "trip_early", "trip_n", "stop_mean", "recent7", *F.WX]
STOP = ["stop_late", "stop_early"]
VARIANTS = [("before (route history)", OLD, False), ("+ route×hour trip prior", OLD, True),
            ("+ stop late/early rates", OLD + STOP, True)]


def world(days=40, routes=16, stops=8, every=30, seed=0) -> pd.DataFrame:
    """Departures with the structure the new features aim at, under noise big enough that the model cannot just
    read the answer off one cell: each route has its own base delay and rush-hour profile, each stop its own
    offset and day-to-day spread (a noisy stop is late and early more often at the same average)."""
    rng = np.random.default_rng(seed)
    r = np.arange(routes)
    base = rng.normal(1.2, 1.0, routes)
    rush = rng.uniform(0.0, 1.5, routes)
    stop_eff = rng.normal(0, 0.6, (routes, 2, stops))
    stop_scale = rng.choice([2.0, 3.2], size=(routes, 2, stops))
    trip_eff = rng.normal(0, 0.6, (routes, 2, 80))
    hours = np.arange(24)
    profile = np.exp(-((hours - 8) / 1.6) ** 2) + 0.9 * np.exp(-((hours - 17) / 2.0) ** 2)
    days = pd.date_range("2026-10-01", periods=days)
    rows = []
    for day in days:
        dow = 0.3 if day.dayofweek == 4 else -0.3 if day.dayofweek == 0 else 0.0
        for i in r:
            for d in (0, 1):
                for m in range(300, 1380, every):
                    h = m // 60
                    for k in range(stops):
                        sched = (m + 4 * k) * 60
                        mu = (base[i] + rush[i] * profile[h] + trip_eff[i, d, m // every] + stop_eff[i, d, k] + dow
                              + 0.4 * k)
                        delay = mu + rng.normal(0, stop_scale[i, d, k]) + 6 * (rng.random() < 0.05)
                        rows.append(dict(date=day, rd=f"R{i}|{d}", trip_key=f"R{i}|{d}|{m}",
                                         stop_key=f"R{i}|{d}|S{k}", sched_s=sched, stop_idx=k, n_stops=stops,
                                         trip_start_s=m * 60, delay_min=delay))
    df = pd.DataFrame(rows)
    df["delay_min"] = df.delay_min.clip(-4, 40)
    df["late"] = (df.delay_min >= 5).astype(int)
    df["early"] = (df.delay_min <= -1).astype(int)
    return df


def main():
    df = world()
    split = np.sort(df.date.unique())[-10]
    tr, te = df[df.date < split], df[df.date >= split]
    rec = F.recent7(tr)
    print(f"{len(tr):,} training departures over {tr.date.nunique()} days, {len(te):,} on {te.date.nunique()} test days")
    print(f"late {te.late.mean():.3f}, early {te.early.mean():.3f}\n")
    Xtr = {True: F.oof_stats_features(tr, rec, None), False: F.oof_stats_features(tr, rec, None, hour_prior=False)}
    Xte = {True: F.build(te, F.stats(tr), rec, None), False: F.build(te, F.stats(tr, hour_prior=False), rec, None)}
    head = f"{'variant':28s} {'MAE':>6s} {'late AUC':>8s} {'late Brier':>10s} {'early AUC':>9s} {'early Brier':>11s}"
    print(head, "\n" + "-" * len(head))
    for name, cols, prior in VARIANTS:
        x, xt = Xtr[prior], Xte[prior]
        preds = {k: train.fit(x[cols], tr.loc[x.index, col], p).predict(xt[cols])
                 for k, (col, p, _) in train.TARGETS.items()}
        mae = np.mean(np.abs(preds["median"] - te.delay_min.to_numpy()))
        row = [f"{name:28s}", f"{mae:6.3f}"]
        for k in ("late", "early"):
            y = (te.late if k == "late" else te.early).to_numpy()
            row += [f"{roc_auc_score(y, preds[k]):8.4f}", f"{brier_score_loss(y, preds[k]):10.4f}"]
        print(" ".join(row))


if __name__ == "__main__":
    main()
