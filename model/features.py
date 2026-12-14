"""Observations -> per-departure features. docs/app.js `featureRow()` mirrors `build()` exactly; keep them in sync.

Every feature is known before the day of travel: when the bus is scheduled at the stop, where the stop falls in
the trip, how late this route/direction, this scheduled trip and this stop have run historically (each shrunk
toward its own wider group), how often this stop runs 5+ min late or leaves early, how late the route ran over
the past week, and the weather forecast for that hour.
"""
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

import validate  # same directory: raw-file and observation schema checks

TZ = ZoneInfo("America/Chicago")


def today() -> date:
    """Today's service date in Minneapolis, not the machine's: CI runners are on UTC, which is already
    tomorrow for six hours of every evening here."""
    return datetime.now(TZ).date()
K = 20  # smoothing strength: a trip/stop needs ~20 observations before its own history outweighs its wider group
LATE, EARLY = 300, -60  # 5+ min late; left 1+ min early
MAX_AHEAD_MIN = 10  # an observation is the bus nearing its next stop, not a forecast far ahead
WX = ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m"]
FEATURES = ["hour", "dow", "holiday", "progress", "stop_idx", "start_hour", "rd_mean", "rd_late", "rd_early",
            "trip_mean", "trip_late", "trip_early", "trip_n",
            "stop_mean", "stop_late", "stop_early", "recent7", *WX]
TARGETS = ("delay_min", "late", "early")  # the three things history is summarised for


def daytype(dates: pd.Series) -> pd.Series:
    return pd.Series(np.select([dates.dt.dayofweek < 5, dates.dt.dayofweek == 5], ["wk", "sat"], "sun"), index=dates.index)


RAW_DTYPES = {"route_id": str, "trip_id": str, "stop_id": str, "start_date": str}
RAW_PATTERNS = ("*.csv", "*.csv.gz", "*.parquet")


def read_raw(path: Path) -> pd.DataFrame:
    """One day's raw snapshots, from a live .csv, an older .csv.gz or a compacted .parquet, with CSV dtypes."""
    if path.suffix != ".parquet":
        df = pd.read_csv(path, dtype=RAW_DTYPES)
    else:
        df = pd.read_parquet(path)
        for c in df.columns:
            if c in RAW_DTYPES or c == "source":
                df[c] = df[c].astype("str")  # compacted as categories
            elif c == "ts":
                df[c] = df[c].astype("int64")
            else:
                df[c] = df[c].astype("float64")  # compacted as nullable Int32
    validate.check_raw(df, path)
    return df


def usable(df: pd.DataFrame) -> pd.DataFrame:
    """The raw rows the model can use: real sightings, one per trip and stop (the last, closest to arrival).
    Applying it again to its own output changes nothing, so compacted days (collector/trim.py) are lossless."""
    df = df[(df.source != "canceled") & df.delay_s.notna() & df.sched_s.notna()].copy()
    date = pd.to_datetime(df.start_date, format="%Y%m%d", errors="coerce")
    df, date = df[date.notna()], date[date.notna()]
    # Keep only real sightings. A trip that hasn't left its first stop is reported with delay 0 until it starts,
    # so drop those placeholders, and anything whose predicted arrival is more than MAX_AHEAD_MIN away.
    midnight = ((date + pd.Timedelta(hours=12)).dt.tz_localize(TZ) - pd.Timedelta(hours=12)
                - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)  # unit-safe epoch seconds
    ahead_min = (midnight + df.sched_s + df.delay_s - df.ts) / 60
    not_started = (df.stop_idx == 0) & (df.delay_s == 0) & (midnight + df.sched_s > df.ts)
    df = df[(ahead_min <= MAX_AHEAD_MIN) & ~not_started]
    # a trip seen at the same stop in several polls: keep the last snapshot (closest to arrival)
    return df.sort_values("ts", kind="stable").drop_duplicates(["start_date", "trip_id", "stop_sequence"], keep="last")


def raw_files(raw_dir: Path) -> list[Path]:
    return sorted(f for pat in RAW_PATTERNS for f in raw_dir.glob(pat))


def load_obs(raw_dir: Path) -> pd.DataFrame:
    files = raw_files(raw_dir)
    if not files:
        return pd.DataFrame()
    # filter each day as it's read so years of snapshots never sit in memory at once; trips past midnight can
    # appear in two days' files, so dedupe once more across days
    df = pd.concat([usable(read_raw(f)) for f in files], ignore_index=True)
    df = df.sort_values("ts", kind="stable").drop_duplicates(["start_date", "trip_id", "stop_sequence"], keep="last").copy()
    df["date"] = pd.to_datetime(df.start_date, format="%Y%m%d")
    df["direction_id"] = df.direction_id.fillna(0).astype(int)
    df["rd"] = df.route_id + "|" + df.direction_id.astype(str)
    df["dt"] = daytype(df.date)
    df["trip_key"] = df.rd + "|" + df.dt + "|" + (df.trip_start_s // 60).astype(int).astype(str)
    df["stop_key"] = df.rd + "|" + df.stop_id
    df["delay_min"] = df.delay_s / 60
    df["late"] = (df.delay_s >= LATE).astype(int)
    df["early"] = (df.delay_s <= EARLY).astype(int)
    # the ID and key columns repeat a few thousand values millions of times; categories cut memory ~5x
    for c in ["route_id", "trip_id", "stop_id", "start_date", "source", "rd", "dt", "trip_key", "stop_key"]:
        df[c] = df[c].astype("category")
    df = df.reset_index(drop=True)
    validate.check_observations(df)
    return df


def _smooth(g, prior):
    return (g["sum"] + K * prior) / (g["n"] + K)


def start_hour(trip_start_s: pd.Series) -> pd.Series:
    """Hour a trip leaves its first stop, 0-23. Trips scheduled past midnight keep counting up in GTFS
    (25:10), so wrap: they run in the same hour as yesterday's 01:10 trip."""
    return (trip_start_s // 3600).astype(int) % 24


def stats(df: pd.DataFrame, hour_prior: bool = True) -> dict:
    """Smoothed historical means and rates, each shrunk toward the group right above it: route/direction toward
    the whole system, trips toward their route at the same hour (a thin trip borrows from its neighbours leaving
    at the same time before falling back to the route), stops toward the route. hour_prior=False shrinks trips
    straight to the route, for measuring what the closer prior is worth.

    Shrinkage is the additive (sum + K*prior) / (n + K) form; see Efron & Morris (1975) on Stein estimation.
    """
    out = {"global": {t: float(df[t].mean()) for t in TARGETS}}
    rd = {}
    for t in TARGETS:
        rd[t] = _smooth(df.groupby("rd")[t].agg(sum="sum", n="size"), out["global"][t])
    out["rd"] = pd.DataFrame(rd)
    tg = df.groupby("trip_key")
    if hour_prior:
        hg = df.groupby(["rd", start_hour(df.trip_start_s).rename("hour")])
        hour = pd.DataFrame({t: _smooth(hg[t].agg(sum="sum", n="size"),
                                        out["rd"][t].reindex(hg.rd.first()).to_numpy()) for t in TARGETS})
        prior = hour.reindex(pd.MultiIndex.from_arrays(
            [tg.rd.first().to_numpy(), start_hour(tg.trip_start_s.first()).to_numpy()], names=["rd", "hour"]))
    else:
        prior = out["rd"].reindex(tg.rd.first())
    trip = {}
    for t in TARGETS:
        g = tg[t].agg(sum="sum", n="size")
        trip[t] = _smooth(g, prior[t].to_numpy())
    trip["n"] = tg.size()
    out["trip"] = pd.DataFrame(trip)
    sg = df.groupby("stop_key")
    rd_of_stop = sg.rd.first()
    out["stop"] = pd.DataFrame({t: _smooth(sg[t].agg(sum="sum", n="size"),
                                          out["rd"][t].reindex(rd_of_stop).to_numpy()) for t in TARGETS})
    return out


def recent7(df: pd.DataFrame) -> pd.Series:
    """Mean lateness of each route/direction over the 7 days *before* each date: index (rd, date)."""
    daily = df.groupby(["date", "rd"]).delay_min.agg(["sum", "size"]).unstack("rd")
    days = pd.date_range(daily.index.min(), daily.index.max() + pd.Timedelta(days=1))
    daily = daily.reindex(days).fillna(0)
    roll = daily.rolling(7, min_periods=1).sum().shift(1)
    mean = (roll["sum"] / roll["size"].replace(0, np.nan)).stack().rename("recent7")
    mean.index = mean.index.set_names(["date", "rd"])
    return mean.swaplevel().sort_index()


def holidays(start, end) -> pd.DatetimeIndex:
    return USFederalHolidayCalendar().holidays(start, end)


def build(rows: pd.DataFrame, st: dict, rec: pd.Series, weather: pd.DataFrame | None) -> pd.DataFrame:
    """rows need: date, rd, trip_key, stop_key, sched_s, stop_idx, n_stops, trip_start_s."""
    X = pd.DataFrame(index=rows.index)
    X["hour"] = (rows.sched_s / 3600) % 24
    X["dow"] = rows.date.dt.dayofweek
    X["holiday"] = rows.date.isin(holidays(rows.date.min(), rows.date.max())).astype(int)
    X["progress"] = rows.stop_idx / np.maximum(rows.n_stops - 1, 1)
    X["stop_idx"] = rows.stop_idx
    X["start_hour"] = rows.trip_start_s / 3600
    rd = st["rd"].reindex(rows.rd)
    X["rd_mean"], X["rd_late"], X["rd_early"] = (rd[t].to_numpy() for t in TARGETS)
    g = st["global"]
    for c, t in [("rd_mean", "delay_min"), ("rd_late", "late"), ("rd_early", "early")]:
        X[c] = X[c].fillna(g[t])
    tr = st["trip"].reindex(rows.trip_key)
    for c, t, fb in [("trip_mean", "delay_min", "rd_mean"), ("trip_late", "late", "rd_late"),
                     ("trip_early", "early", "rd_early")]:
        X[c] = np.where(np.isnan(tr[t].to_numpy()), X[fb], tr[t].to_numpy())
    X["trip_n"] = np.log1p(tr["n"].fillna(0).to_numpy())
    sp = st["stop"].reindex(rows.stop_key)
    for c, t, fb in [("stop_mean", "delay_min", "rd_mean"), ("stop_late", "late", "rd_late"),
                     ("stop_early", "early", "rd_early")]:
        X[c] = np.where(np.isnan(sp[t].to_numpy()), X[fb], sp[t].to_numpy())
    X["recent7"] = rec.reindex(pd.MultiIndex.from_arrays([rows.rd, rows.date])).to_numpy()
    if weather is not None and len(weather):
        when = rows.date + pd.to_timedelta((rows.sched_s // 3600).astype(int), unit="h")
        w = weather.set_index("time").reindex(when)
        for c in WX:
            X[c] = w[c].to_numpy()
    else:
        for c in WX:
            X[c] = np.nan
    return X[FEATURES].astype(float)


def oof_stats_features(df: pd.DataFrame, rec, weather, folds=5, seed=0, rows=None,
                       hour_prior: bool = True) -> pd.DataFrame:
    """Training features with out-of-fold history stats (folds are whole days, so a trip's own outcome that day
    never feeds its own features). rows: build features for only these index labels (a training sample), while
    the history stats still come from all of df."""
    days = df.date.unique()
    fold_of_day = dict(zip(days, np.random.default_rng(seed).integers(0, folds, len(days))))
    fold = df.date.map(fold_of_day).to_numpy()
    target = df if rows is None else df.loc[rows]
    tfold = target.date.map(fold_of_day).to_numpy()
    parts = []
    for k in range(folds):
        m = tfold == k
        if m.any():
            parts.append(build(target[m], stats(df[fold != k], hour_prior), rec, weather))
    return pd.concat(parts).loc[target.index]
