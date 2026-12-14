# metro-transit-delays

Static Pages site (`docs/`): per-departure delay forecasts for Twin Cities buses. Python collector + LightGBM trainer run in GitHub Actions; trees exported to JSON and evaluated in vanilla JS. No backend, no secrets.

## Commands
- Setup: `cd ~/Documents/Github/metro-transit-delays && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt` (Python 3.14 locally, 3.15 in CI; node 22 for the parity test)
- Test (same as `ci.yml`): `cd ~/Documents/Github/metro-transit-delays && .venv/bin/python -m pytest -q tests` (~2.5 min, uses every core; expect `14 passed`). `tests/ablation.py` is a manual synthetic experiment, not part of the suite.
- Preview: `cd ~/Documents/Github/metro-transit-delays && python3 -m http.server 8000 -d docs`, then `mobile-check http://localhost:8000`
- Deploy: push to main.
- Don't run `collector/collect.py` or `model/train.py` locally unless asked: they need the `data` branch snapshots (Actions checks it out to `store/`, `RAW_DIR` points there) and overwrite `docs/data/`.

## Rules
- Committed by bots: `docs/data/**` incl. `model_*.json` (daily `forecast.yml`), and the `data` branch (`collect.yml` every 15 min; `forecast.yml` force-pushes it as one orphan commit daily). `git pull --rebase` first; never hand-edit `docs/data/` or touch the `data` branch.
- Edit together: `model/features.py build()` ↔ `docs/features.js featureRow()`; `model/trees.py` ↔ `docs/model.js`. The parity test (`tests/parity.js`) catches drift.
- `docs/data/routes/<route>.json` trip ids are GTFS `trip_id`s; Gopher X Metro (separate org repo, never edit it) matches on them and reads these files. Keep the format.
- Bump `style.css?v=N` in `docs/index.html` when changing CSS.
- Limits in code: raw data keeps 3 years / 600 MB (`collector/trim.py`); training samples at most `MAX_TRAIN_ROWS` = 5M rows; predictions start after `MIN_DAYS` = 10 days of data; `train.py` fails if the newest snapshot is > 36 h old.
- `collect.yml` restarts itself after each ~5.5 h run (6-hourly cron is a backup) and also kicks `forecast.yml` once a day if its cron didn't fire. Collect and forecast use separate concurrency groups; keep it that way.

Done when: pytest passes, `mobile-check` passes, and the page shows departures for a sample route/stop.
