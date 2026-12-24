# metro-transit-delays

Static Pages site (`docs/`): per-departure delay forecasts for Twin Cities buses. Python collector + LightGBM trainer run in GitHub Actions; trees exported to JSON and evaluated in vanilla JS. No backend, no secrets.

## Commands
- Setup: `cd ~/Documents/Github/metro-transit-delays && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt` (Python 3.14 locally, 3.15 in CI; node 22 for the parity test)
- Checks (also CI): `cd ~/Documents/Github/metro-transit-delays && bash scripts/check.sh` — pytest, `model/validate.py docs/data` and JS syntax. Pytest takes ~3 min and uses every core; expect `33 passed`, and check.sh defaults `OMP_NUM_THREADS=4` because LightGBM's spin-waiting makes the suite take hours when a desktop reports more cores than it can run. `tests/ablation.py` is a manual synthetic experiment, not part of the suite.
- Check a committed export without retraining: `.venv/bin/python model/validate.py docs/data` (schema, tree shapes, finite probabilities; CI runs it).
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

## When a check fails (source schema change, broken export)
- **Nothing half-updated is live.** `train.py` builds the export in `docs/data.new/` and only moves it over `docs/data/` after `model/validate.py check_outputs()` passes. A failed run leaves the last good site; the one exception is the `stale_since` flag in `meta.json`, which is published deliberately.
- **Order of checks:** (1) `common/gtfs.py read()` — a renamed static GTFS column fails with `stop_times.txt: missing column(s) [...]`; (2) `collector/collect.py` → `validate.check_feed()` — a changed TripUpdates feed fails with `feed: only N% of trip updates have a 'stop_id'` (that poll writes nothing); (3) `features.load_obs()` → `validate.check_observations()` — bad raw snapshots fail naming the date/column; (4) `validate.check_outputs()` — `model_*.json: features differ from meta.json`, bad tree shape, non-finite values, a route file whose trip times no longer match its stops, or a probability outside [0,1].
- **Fix the mapping, not the data:** expected columns live in `common/gtfs.py REQUIRED` and `model/validate.py RAW_COLUMNS`. When the feed adds/renames a field, update both plus the parsers, and bump `style.css?v=N` only if the page changed.
- **Rollback:** `git revert <forecast commit>` on main (those commits touch only `docs/data/`), or re-run the last green "Daily forecast" run from Actions. Revert only the `docs/data` commit: the `data` branch and `collect.yml` are separate. Never hand-edit `docs/data/`.
- **Dependency drift:** CI installs `requirements.lock.txt` and runs weekly (`ci.yml`, Mondays) even when no new data arrives. Dependabot is monthly with semver-major ignored; a major bump is a reviewed change.

Done when: `bash scripts/check.sh` passes, `mobile-check` passes, and the page shows departures for a sample route/stop.
