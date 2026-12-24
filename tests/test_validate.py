"""Schema checks: the committed export must pass, and each kind of corruption must fail with a clear message."""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "model")]
import train  # noqa: E402
import validate  # noqa: E402
from common import gtfs  # noqa: E402

EXPORT = ROOT / "docs" / "data"


def copy_export(tmp_path) -> Path:
    out = tmp_path / "data"
    shutil.copytree(EXPORT, out)
    return out


def test_committed_export_passes():
    assert validate.check_outputs(EXPORT).startswith("ok: ")


def test_missing_meta_key_fails(tmp_path):
    out = copy_export(tmp_path)
    meta = json.loads((out / "meta.json").read_text())
    del meta["min_days"]
    (out / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(validate.SchemaError, match="min_days"):
        validate.check_outputs(out)


def test_truncated_model_fails(tmp_path):
    out = copy_export(tmp_path)
    text = (out / "model_median.json").read_text()
    (out / "model_median.json").write_text(text[: len(text) // 2])
    with pytest.raises(validate.SchemaError, match="not valid JSON"):
        validate.check_outputs(out)


def test_model_with_old_feature_list_fails(tmp_path):
    out = copy_export(tmp_path)
    model = json.loads((out / "model_median.json").read_text())
    model["features"] = model["features"][:-1]  # a feature renamed or dropped since the export
    (out / "model_median.json").write_text(json.dumps(model))
    with pytest.raises(validate.SchemaError, match="features differ"):
        validate.check_outputs(out)


def test_model_with_non_finite_node_fails(tmp_path):
    out = copy_export(tmp_path)
    model = json.loads((out / "model_late.json").read_text())
    leaf = next(n for n in model["trees"][0] if n[0] == -1)
    leaf[6] = None  # a truncated or old-format export leaves holes
    (out / "model_late.json").write_text(json.dumps(model))
    with pytest.raises(validate.SchemaError, match="non-finite"):
        validate.check_outputs(out)


def test_bad_calibration_rejected(tmp_path):
    out = copy_export(tmp_path)
    model = json.loads((out / "model_late.json").read_text())
    model["calibration"] = {"slope": 0.0, "intercept": 0.0}
    (out / "model_late.json").write_text(json.dumps(model))
    with pytest.raises(validate.SchemaError, match="calibration slope"):
        validate.check_outputs(out)


def test_probability_outside_unit_interval_is_rejected():
    with pytest.raises(validate.SchemaError, match=r"not a probability"):
        validate._rate(1.2, "live.json: late_share")


def test_route_with_mismatched_trip_times_fails(tmp_path):
    out = copy_export(tmp_path)
    entry = json.loads((out / "routes.json").read_text())["routes"][0]
    body = json.loads((out / "routes" / f"{entry['file']}.json").read_text())
    d = next(iter(body["dirs"].values()))
    d["trips"][0]["t"] = d["trips"][0]["t"][:-2]
    (out / "routes" / f"{entry['file']}.json").write_text(json.dumps(body))
    with pytest.raises(validate.SchemaError, match="times for"):
        validate.check_outputs(out)


def test_meta_flagged_stale_is_not_published(tmp_path):
    out = copy_export(tmp_path)
    meta = json.loads((out / "meta.json").read_text())
    meta["stale_since"] = "2026-01-01T00:00:00+00:00"
    (out / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(validate.SchemaError, match="flagged stale"):
        validate.check_outputs(out)


def test_publish_leaves_the_last_good_export_untouched(tmp_path, monkeypatch):
    out = tmp_path / "data"
    out.mkdir()
    good = json.loads((EXPORT / "meta.json").read_text())
    (out / "meta.json").write_text(json.dumps(good))
    monkeypatch.setattr(train, "OUT", out)
    train.write("meta.json", {"updated": "not-a-date"})
    with pytest.raises(validate.SchemaError):
        train.publish()
    assert json.loads((out / "meta.json").read_text()) == good  # the live export was not replaced
    assert (tmp_path / "data.new" / "meta.json").exists()  # staged output is kept for inspection


def raw_frame(**over):
    row = dict(ts=1_760_000_000, route_id="21", direction_id=0, trip_id="t1", start_date="20261005",
               stop_sequence=3, stop_id="S2", delay_s=120, source="feed", sched_s=30_000,
               stop_idx=2, n_stops=10, trip_start_s=28_800)
    row.update(over)
    return pd.DataFrame([row])


def test_raw_missing_column_names_the_field():
    with pytest.raises(validate.SchemaError, match="sched_s"):
        validate.check_raw(raw_frame().drop(columns="sched_s"), "2026-10-05.csv")


def test_raw_empty_day_fails():
    with pytest.raises(validate.SchemaError, match="no rows"):
        validate.check_raw(raw_frame().iloc[:0], "2026-10-05.csv")


def test_raw_implausible_timestamp_fails():
    with pytest.raises(validate.SchemaError, match="ts out of range"):
        validate.check_raw(raw_frame(ts=42), "2026-10-05.csv")


def test_raw_bad_start_date_format_fails():
    with pytest.raises(validate.SchemaError, match="start_date"):
        validate.check_raw(raw_frame(start_date="2026-10-05"), "2026-10-05.csv")


def test_feed_without_stop_ids_fails():
    with pytest.raises(validate.SchemaError, match="stop_id"):
        validate.check_feed(pd.DataFrame({"route_id": ["21"] * 10, "trip_id": ["t"] * 10, "stop_id": [None] * 10,
                                         "stop_sequence": [1] * 10, "source": ["feed"] * 10}))


def test_gtfs_rename_fails_loudly(tmp_path):
    """A renamed column in Metro Transit's stop_times.txt must name the file and field."""
    import zipfile

    z = tmp_path / "gtfs.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("stop_times.txt", "trip_id,arrival_t,departure_time,stop_id,stop_sequence\nT1,07:00:00,07:00:00,S1,1\n")
    with pytest.raises(gtfs.SchemaError, match=r"stop_times.txt.*arrival_time"):
        gtfs.read(z, "stop_times.txt", ["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"])
