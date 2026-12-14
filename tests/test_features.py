"""History shrinkage: trips borrow from their route at the same hour, stops get their own late/early rates, and
the published tables stay readable while an older export is still being served."""
import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "model")]
import features as F  # noqa: E402


def frame(rows) -> pd.DataFrame:
    """Minimal observations frame: the columns build()/stats() read, no loader involved."""
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df.date)
    df["late"] = (df.delay_min >= 5).astype(int)
    df["early"] = (df.delay_min <= -1).astype(int)
    return df


def base(delay=0.0, trip="t5", start=300, stop="S0", day="2026-01-05", n=1):
    return [dict(date=day, rd="R|0", trip_key=trip, stop_key=f"R|0|{stop}", sched_s=start * 60,
                 stop_idx=1, n_stops=10, trip_start_s=start * 60, delay_min=delay) for _ in range(n)]


@pytest.fixture
def df():
    # 200 quiet midday observations, 40 late trips starting at 08:00, and one 08:00 trip with only 2 sightings
    rows = base(n=200) + base(delay=6.0, trip="t8", start=480, n=40) + base(delay=10.0, trip="t8_thin", start=480, n=2)
    return frame(rows)


def test_thin_trip_borrows_from_its_hour(df):
    """A trip seen twice at 08:00 should land near what every other 08:00 trip does, not near the route's average."""
    hour = F.stats(df)["trip"].loc["t8_thin", "delay_min"]
    route = F.stats(df, hour_prior=False)["trip"].loc["t8_thin", "delay_min"]
    assert hour > route + 1.5
    assert hour < 10.0


def test_stop_late_and_early_rates(df):
    st = F.stats(df)
    assert st["stop"].columns.tolist() == list(F.TARGETS)
    # S0 is the only stop: its rates are the route's, smoothed
    assert st["stop"].late["R|0|S0"] == pytest.approx(st["rd"].late["R|0"], abs=0.02)
    assert st["stop"].early["R|0|S0"] == pytest.approx(st["rd"].early["R|0"], abs=0.02)
    # and the late rate tracks the 08:00 group, which is what the models need from it
    assert st["stop"].late["R|0|S0"] > 0.1


def test_build_falls_back_when_tables_are_old_format(df):
    """docs/data from before the stop rates: stop rows carry only a delay mean, so late/early have to fall back
    to the route instead of turning into NaN, keeping a still-published older model scoring."""
    st = F.stats(df)
    old = {"global": st["global"], "rd": st["rd"],
           "trip": st["trip"].iloc[0:0].reindex(columns=["delay_min", "late", "early", "n"]),
           "stop": st["stop"][["delay_min"]].assign(late=np.nan, early=np.nan)}
    X = F.build(df, old, F.recent7(df), None)
    assert X["trip_mean"].to_numpy() == pytest.approx(X["rd_mean"].to_numpy())
    assert X["stop_late"].to_numpy() == pytest.approx(X["rd_late"].to_numpy())
    assert not X[["trip_mean", "stop_mean", "stop_late", "stop_early"]].isna().any().any()
