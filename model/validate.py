"""Schema checks for raw snapshots and for the exported site data.

Fail before a broken input reaches training, and before a half-written or old-format export is published.
Every failure names the file and field, so a Grep for it in the runbook says what to do.

    python model/validate.py [docs/data]     # check a committed export (CI runs this)
"""
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "model")]
from common.checks import SchemaError, columns, require  # noqa: E402

TZ = __import__("zoneinfo").ZoneInfo("America/Chicago")

RAW_COLUMNS = ["ts", "route_id", "direction_id", "trip_id", "start_date", "stop_sequence", "stop_id", "delay_s",
               "source", "sched_s", "stop_idx", "n_stops", "trip_start_s"]
FEED_COLUMNS = ["route_id", "trip_id", "stop_id", "stop_sequence"]  # present in every feed-derived row
OBS_COLUMNS = [*RAW_COLUMNS, "date", "rd", "dt", "trip_key", "stop_key", "delay_min", "late", "early"]
FIRST_DAY = pd.Timestamp("2015-01-01")  # no plausible Twin Cities snapshot is older


def check_raw(df: pd.DataFrame, source: str) -> None:
    """One raw snapshot file, as read by features.read_raw()."""
    columns(df, RAW_COLUMNS, str(source))
    require(len(df) > 0, f"{source}: no rows (truncated download, or the collector wrote an empty day)")
    for c in ["ts", "delay_s", "sched_s", "stop_idx", "n_stops", "trip_start_s"]:
        require(pd.api.types.is_numeric_dtype(df[c]) or df[c].isna().all(),
                f"{source}: column {c!r} is not numeric (feed schema changed?)")
    require(df.route_id.notna().any(), f"{source}: every route_id is empty")
    require(df.trip_id.notna().any(), f"{source}: every trip_id is empty")
    ts = pd.to_numeric(df.ts, errors="coerce").dropna()
    now = int(datetime.now(TZ).timestamp())
    require(len(ts) > 0, f"{source}: ts is not numeric")
    require(ts.min() >= FIRST_DAY.timestamp() and ts.max() <= now + 2 * 86400,
            f"{source}: ts out of range ({int(ts.min())}..{int(ts.max())}); check the feed's clock, not the code")
    sd = df.start_date.dropna().astype(str)
    require(sd.empty or sd.str.fullmatch(r"\d{8}").all(),
            f"{source}: start_date must be YYYYMMDD (got {sd.iloc[0]!r}); the feed changed its format")
    if len(sd):
        days = pd.to_datetime(sd, format="%Y%m%d", errors="coerce")
        tomorrow = pd.Timestamp.now(TZ).normalize().tz_localize(None) + pd.Timedelta(days=2)
        require(days.notna().all() and days.min() >= FIRST_DAY and days.max() <= tomorrow,
                f"{source}: start_date out of range ({sd.min()}..{sd.max()})")


def check_feed(df: pd.DataFrame) -> None:
    """A poll's rows, before they are appended to the day's CSV."""
    columns(df, FEED_COLUMNS, "feed")
    require(len(df) > 0, "feed: no usable trip updates")
    live = df[df.source != "canceled"] if "source" in df.columns else df
    require(len(live) > 0, "feed: every trip update was a cancellation; check the feed, not the code")
    for c in ("route_id", "trip_id", "stop_id"):
        share = live[c].notna().mean()
        require(share >= 0.9, f"feed: only {share:.0%} of trip updates have a {c!r} (TripUpdates schema changed?)")


def check_observations(df: pd.DataFrame) -> None:
    """The training frame from features.load_obs()."""
    columns(df, OBS_COLUMNS, "observations")
    require(len(df) > 0, "observations: no usable rows; the raw snapshots are empty or every row was filtered")
    require(df.date.min() >= FIRST_DAY, f"observations: date {df.date.min():%Y-%m-%d} is before {FIRST_DAY:%Y-%m-%d}")
    require(df.date.max() <= pd.Timestamp.now(TZ).normalize().tz_localize(None) + pd.Timedelta(days=1),
            f"observations: date {df.date.max():%Y-%m-%d} is in the future")
    for c in ("delay_min", "sched_s", "stop_idx", "n_stops", "trip_start_s"):
        require(df[c].notna().any(), f"observations: column {c!r} is entirely empty")
    require(pd.api.types.is_numeric_dtype(df.delay_min), "observations: delay_min is not numeric")
    require(abs(float(df.delay_min.mean())) < 180, "observations: mean delay is implausible; delay units changed?")


# ---------- exported site data ----------
def _json(path: Path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        raise SchemaError(f"{path}: missing") from None
    except json.JSONDecodeError as e:
        raise SchemaError(f"{path}: not valid JSON ({e}); write was truncated") from None


def _finite(v, where: str) -> None:
    require(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v),
            f"{where}: expected a finite number, got {v!r}")


def _rate(v, where: str) -> None:
    _finite(v, where)
    require(0 <= v <= 1, f"{where}: {v!r} is not a probability in [0,1]")


def _iso_date(s, where: str) -> None:
    try:
        datetime.strptime(str(s), "%Y-%m-%d")
    except ValueError:
        raise SchemaError(f"{where}: expected a YYYY-MM-DD date, got {s!r}") from None


def check_model(path: Path, kind: str, features: list[str]) -> int:
    m = _json(path)
    where = str(path)
    require(set(m) >= {"kind", "features", "trees"}, f"{where}: expected keys kind/features/trees, got {sorted(m)}")
    require(m["kind"] == kind, f"{where}: kind is {m['kind']!r}, expected {kind!r}")
    require(list(m["features"]) == list(features),
            f"{where}: features differ from meta.json; export and site code are out of sync")
    require(1 <= len(m["trees"]) <= 5000, f"{where}: {len(m['trees'])} trees is implausible")
    if "calibration" in m:
        cal = m["calibration"]
        require(m["kind"] == "binary", f"{where}: calibration is only for binary models")
        require(isinstance(cal, dict) and set(cal) == {"slope", "intercept"},
                f"{where}: calibration must have slope/intercept, got {cal!r}")
        _finite(cal["slope"], f"{where}: calibration slope")
        _finite(cal["intercept"], f"{where}: calibration intercept")
        require(cal["slope"] > 0, f"{where}: calibration slope must be positive")
    for ti, tree in enumerate(m["trees"]):
        require(len(tree) >= 1, f"{where}: tree {ti} has no nodes")
        for ni, node in enumerate(tree):
            require(len(node) == 7, f"{where}: tree {ti} node {ni} has {len(node)} fields, expected 7")
            require(all(v is not None and math.isfinite(v) for v in node[1:2] + node[6:7]),
                    f"{where}: tree {ti} node {ni} has a non-finite threshold/leaf")
            _finite(node[6], f"{where}: tree {ti} node {ni} value")
    # the site's evaluator port: feature rows must produce finite numbers, probabilities included
    import trees  # noqa: E402  (same directory, only needed here)
    model = trees.TreeModel(m)
    rng = np.random.default_rng(0)
    probes = np.vstack([np.zeros((1, len(features))), np.ones((1, len(features))), rng.normal(0, 3, (6, len(features)))])
    if kind == "binary":
        p = model.predict(probes)
        require(bool(np.isfinite(p).all()) and p.min() >= 0 and p.max() <= 1,
                f"{where}: predictions outside [0,1] (min {p.min():.3g}, max {p.max():.3g})")
    else:
        require(bool(np.isfinite(model.predict(probes)).all()), f"{where}: predictions are not finite")
    return len(m["trees"])


def check_route(path: Path, entry: dict) -> int:
    where = str(path)
    body = _json(path)
    require(set(body) >= {"id", "svc", "dirs"}, f"{where}: expected keys id/svc/dirs, got {sorted(body)}")
    require(str(body["id"]) == str(entry["id"]), f"{where}: id {body['id']!r} does not match routes.json {entry['id']!r}")
    require(isinstance(body["svc"], list) and body["svc"], f"{where}: service list is empty")
    require(isinstance(body["dirs"], dict) and body["dirs"], f"{where}: no directions")
    for d, dir_body in body["dirs"].items():
        dw = f"{where}: direction {d}"
        require(set(dir_body) >= {"name", "stops", "trips"}, f"{dw}: expected keys name/stops/trips")
        stops = dir_body["stops"]
        require(isinstance(stops, list) and stops, f"{dw}: no stops")
        for i, s in enumerate(stops):
            require(isinstance(s, list) and len(s) in (3, 5), f"{dw}: stop {i} has {len(s)} fields, expected 3 or 5")
            for j in range(2, len(s)):
                if s[j] is not None:
                    _finite(s[j], f"{dw}: stop {i} value {s[j - 2]}")
                    if j in (3, 4):
                        _rate(s[j], f"{dw}: stop {i} value")
        for t in dir_body["trips"]:
            require(set(t) >= {"id", "s", "start", "t"}, f"{dw}: trip {t.get('id')!r} is missing id/s/start/t")
            require(isinstance(t["t"], list) and len(t["t"]) == len(stops),
                    f"{dw}: trip {t['id']!r} has {len(t.get('t') or [])} times for {len(stops)} stops")
            require(0 <= int(t["s"]) < len(body["svc"]), f"{dw}: trip {t['id']!r} points at unknown service {t['s']}")
            for k, v in (t.get("h") or {}).items():
                require(k in ("wk", "sat", "sun") and isinstance(v, list) and len(v) >= 4,
                        f"{dw}: trip {t['id']!r} history {k!r} has the wrong shape")
                for j, x in enumerate(v):
                    if x is not None:
                        _finite(x, f"{dw}: trip {t['id']!r} history {k}[{j}]")
                        if j in (1, 2):
                            _rate(x, f"{dw}: trip {t['id']!r} history {k}[{j}]")
    return len(body["dirs"])


def check_meta(path: Path, allow_stale: bool = False) -> dict:
    """meta.json: freshness fields, and the model's feature list when predictions are published."""
    meta = _json(path)
    require(set(meta) >= {"updated", "days_collected", "observations", "min_days", "model"},
            f"{path}: expected keys updated/days_collected/observations/min_days/model, got {sorted(meta)}")
    require(isinstance(meta["model"], bool), f"{path}: 'model' must be true/false")
    require(0 <= meta["days_collected"] <= 3650, f"{path}: days_collected {meta['days_collected']!r}")
    require(0 <= meta["observations"], f"{path}: negative observations")
    try:
        datetime.fromisoformat(meta["updated"])
    except (TypeError, ValueError):
        raise SchemaError(f"{path}: updated is not an ISO timestamp ({meta['updated']!r})") from None
    if not allow_stale:
        require("stale_since" not in meta, f"{path}: export is flagged stale; not publishing")
    if meta["model"]:
        features = meta.get("features")
        require(isinstance(features, list) and len(features) >= 10,
                f"{path}: model is true but 'features' is missing")
        require(set(meta) >= {"trained_through", "global"}, f"{path}: missing trained_through/global")
        _iso_date(meta["trained_through"], f"{path}: trained_through")
        require(set(meta["global"]) >= {"delay_min", "late", "early"}, f"{path}: global history keys changed")
        for k, v in meta["global"].items():
            _finite(v, f"{path}: global {k}")
    return meta


def check_outputs(out: Path) -> str:
    """Everything docs/app.js reads. Raises SchemaError naming the first file/field that is wrong."""
    out = Path(out)
    require(out.is_dir(), f"{out}: export directory is missing")
    meta = check_meta(out / "meta.json")
    features = meta.get("features")
    if meta["model"]:
        for k, kind in (("median", "regression"), ("late", "binary"), ("early", "binary")):
            n = check_model(out / f"model_{k}.json", kind, features)
            require(n >= 20, f"{out / f'model_{k}.json'}: only {n} trees")

    routes = _json(out / "routes.json")
    require(isinstance(routes, dict) and isinstance(routes.get("routes"), list) and routes["routes"],
            f"{out / 'routes.json'}: expected a non-empty 'routes' list")
    dirs = trips = 0
    for r in routes["routes"]:
        require(set(r) >= {"id", "file", "short", "long", "dirs"}, f"{out / 'routes.json'}: route entry {r} is incomplete")
        require(r["dirs"], f"{out / 'routes.json'}: route {r['id']} has no directions")
        body = out / "routes" / f"{r['file']}.json"
        dirs += check_route(body, r)
        trips += sum(len(d["trips"]) for d in _json(body)["dirs"].values())
        for d in r["dirs"]:
            for k in ("mean", "late", "early"):
                if d.get(k) is not None:
                    _finite(d[k], f"{out / 'routes.json'}: route {r['id']} direction {d['id']} {k}")
            if d.get("late") is not None:
                _rate(d["late"], f"{out / 'routes.json'}: route {r['id']} direction {d['id']} late")
            if d.get("early") is not None:
                _rate(d["early"], f"{out / 'routes.json'}: route {r['id']} direction {d['id']} early")

    cal = _json(out / "calendar.json")
    require(isinstance(cal.get("services"), dict) and cal["services"], f"{out / 'calendar.json'}: no services")
    for day, svcs in cal["services"].items():
        _iso_date(day, f"{out / 'calendar.json'}: service date")
        require(isinstance(svcs, list), f"{out / 'calendar.json'}: services for {day} are not a list")
    require(isinstance(cal.get("holidays"), list), f"{out / 'calendar.json'}: holidays is not a list")

    # Accuracy tables are published alongside the model; a schedule-only export (still collecting) has none.
    if meta["model"]:
        metrics = _json(out / "metrics.json")
        for k in ("n", "mae", "late_auc", "test_days"):
            require(k in metrics, f"{out / 'metrics.json'}: missing {k!r}")
        require(metrics["n"] > 0 and math.isfinite(metrics["mae"]) and metrics["mae"] > 0,
                f"{out / 'metrics.json'}: implausible n/mae")
        _rate(metrics["late_auc"], f"{out / 'metrics.json'}: late_auc")
        require(isinstance(metrics["test_days"], list) and len(metrics["test_days"]) == 2,
                f"{out / 'metrics.json'}: test_days must be [start, end]")
        for d in metrics["test_days"]:
            _iso_date(d, f"{out / 'metrics.json'}: test_days")

    live_path = out / "live.json"
    if live_path.exists():
        live = _json(live_path)
        require(isinstance(live, list), f"{live_path}: expected a list")
        for x in live:
            _iso_date(x.get("date"), f"{live_path}: date")
            require(x.get("n", 0) > 0, f"{live_path}: {x.get('date')} has no observations")
            _finite(x.get("mae"), f"{live_path}: {x['date']} mae")
            _rate(x.get("late_share"), f"{live_path}: {x['date']} late_share")
    return f"ok: {len(routes['routes'])} routes, {dirs} directions, {trips} trips"


def main(argv=None):
    out = Path((argv or sys.argv[1:] or [str(ROOT / "docs" / "data")])[0])
    try:
        print(check_outputs(out))
    except SchemaError as e:
        raise SystemExit(f"FAIL: {e}") from None


if __name__ == "__main__":
    main()
