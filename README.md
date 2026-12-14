# Will my bus be late?

Pick a Twin Cities Metro Transit route, stop, day and time, and see how late each scheduled departure usually runs, the chance it's 5+ minutes late, and the chance it leaves early.

**Live site:** https://kennedyjohnson.github.io/metro-transit-delays/

[![Will my bus be late? on an iPhone: picking a route and stop, then seeing how late each departure usually runs](media/demo.gif)](https://kennedyjohnson.github.io/metro-transit-delays/)

Full-quality video: [media/demo.mp4](media/demo.mp4). It also names the most and least reliable buses around your time and saves your regular trips. It's the planning companion to [Gopher X Metro](https://github.com/Gopher-X-Metro/Gopher-X-Metro), which shows where buses are right now (and reads this site's data to flag departures that usually run late).

## How it works

- **Collect** ([`collector/collect.py`](collector/collect.py), every 15 min in GitHub Actions): reads Metro Transit's GTFS-Realtime TripUpdates, matches each trip's next-stop delay to the static schedule, and stores it on the `data` branch (last 3 years, compacted to Parquet).
- **Train** ([`model/train.py`](model/train.py), daily): three LightGBM models on individual departures (typical delay, P(5+ min late), P(1+ min early)) using only features known before the day: scheduled hour, day of week, holiday, position along the trip, smoothed route history for the whole day and for the trip's start hour, trip history (shrunk toward that route/hour), stop history including its own late/early rates, the route's past week, and hourly Open-Meteo weather.
- **Serve** in the browser: models are exported as JSON trees ([`docs/model.js`](docs/model.js)) and features rebuilt in [`docs/features.js`](docs/features.js); a test checks they match Python exactly.
- **Evaluate:** a 7-day backtest against simple baselines (`docs/data/metrics.json`), and each morning the model the site was serving is scored on the departures it predicted (`docs/data/live.json`).

**Limitations:** delay is measured at each trip's next stop when polled, so trips are sampled at a few stops, not every stop. Arrival delay stands in for departure delay. GitHub may delay or skip 15-minute runs. Predictions can't see crashes, detours or breakdowns on the day.

## Run it locally

```bash
pip install -r requirements.txt
python -m pytest -q tests            # synthetic data, no network; needs node for the parity test
python -m http.server -d docs 8000
```

Data: Metro Transit (not affiliated). Weather: Open-Meteo (CC BY 4.0). Code: MIT.
