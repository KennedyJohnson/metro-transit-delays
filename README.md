# Will my bus be late?

Pick a Twin Cities Metro Transit route, stop, day and time, and see how late each scheduled departure usually runs, the chance it's 5+ minutes late, and the chance it leaves early.

**Live site:** https://kennedyjohnson.github.io/metro-transit-delays/

[![Will my bus be late? on an iPhone: picking a route and stop, then seeing how late each departure usually runs](media/demo.gif)](https://kennedyjohnson.github.io/metro-transit-delays/)

Full-quality video: [media/demo.mp4](media/demo.mp4). It also names the most and least reliable buses around your time and saves your regular trips. It's the planning companion to [Gopher X Metro](https://github.com/Gopher-X-Metro/Gopher-X-Metro), which shows where buses are right now (and reads this site's data to flag departures that usually run late).

## How it works

- **Collect** ([`collector/collect.py`](collector/collect.py), every 15 min in GitHub Actions): reads Metro Transit's GTFS-Realtime TripUpdates, matches each trip's next-stop delay to the static schedule, and stores it on the `data` branch (last 3 years, compacted to Parquet).
- **Train** ([`model/train.py`](model/train.py), daily): three LightGBM models on individual departures (typical delay, P(5+ min late), P(1+ min early)) using only features known before the day: scheduled hour, day of week, holiday, position along the trip, smoothed route history for the whole day and for the trip's start hour, trip history (shrunk toward that route/hour), stop history including its own late/early rates, the route's past week, and hourly Open-Meteo weather. Older rows get exponentially less weight (180-day half-life), and each probability model is Platt-calibrated on the held-out backtest week before export.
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

## Methods and sources

- **Model:** three LightGBM gradient-boosted trees — typical delay (L1), P(5+ min late), P(1+ min early); Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017 ([paper](https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)).
- **History features:** a trip's and stop's own means and rates are shrunk toward their wider group (trip → route at the same start hour → route-direction → whole system): `(sum + K·prior) / (n + K)` with `K = 20` in [model/features.py](model/features.py). That is additive smoothing / empirical-Bayes shrinkage; the idea goes back to Stein estimation, Efron & Morris, *Data Analysis Using Stein's Estimator and its Generalizations*, JASA 70(350), 1975 ([doi](https://doi.org/10.1080/01621459.1975.10479864)).
- **Probability calibration:** logistic (Platt) scaling on held-out raw scores, `p = sigmoid(a·score + b)`, fitted by log loss and exported with the trees; Platt, *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods*, 1999; Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017 ([paper](https://arxiv.org/abs/1706.04599)).
- **Recency:** exponential time-decay sample weights with a 180-day half-life; see the temporal-decay weighting discussion in recent calibration/retraining work (e.g. Frontiers in Artificial Intelligence 2026, [doi](https://doi.org/10.3389/frai.2026.1929687)).
- **Standards:** [GTFS Schedule](https://gtfs.org/schedule/reference/) for the timetable and trip ids; [GTFS-Realtime](https://gtfs.org/realtime/reference/) TripUpdates for observations ([collector/collect.py](collector/collect.py)).
- **Data:** Metro Transit's GTFS-Realtime and static feeds (not affiliated), hourly weather from [Open-Meteo](https://open-meteo.com/) ([CC BY 4.0](https://open-meteo.com/en/license)).
- **Libraries:** pandas, LightGBM, scikit-learn, gtfs-realtime-bindings (collect and train); plain JavaScript in the browser.

**Similar tools:** [Metro Transit NexTrip](https://www.metrotransit.org/nextrip), [Transit](https://transitapp.com/) and [Citymapper](https://citymapper.com/) show where a bus is and when it will arrive. This plans around how late a scheduled departure usually runs, from three years of trip-level history, with no real-time feed needed.
