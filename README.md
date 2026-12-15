# stormcrew

**Live tool:** https://thomashaydon26-pixel.github.io/stormcrew/

Links Ontario storm weather to major distribution outages and the line-crew labour needed to restore power.

- **Risk model.** Scores each day's weather across six regions for the chance that a major outage event starts (an event that interrupts 10% or more of customers).
- **7-day forecast.** Pulls the latest forecast and flags storm days. It also estimates the crews needed if a storm turns into a major event.
- **Labour simulator.** An insurance-style frequency × severity Monte Carlo. It gives typical-year and bad-year (P90) restoration person-hours, FTEs and cost, and how often a year exceeds in-house surge capacity.
- **Trends.** Thirty years of storm and winter-instability indicators, each tested for whether its trend is real.

Built only from public data: Ontario Energy Board (OEB) filings, ECMWF ERA5 weather via Open-Meteo, and utility annual reports. This is an independent concept, not affiliated with Hydro One. The labour outputs are modelled estimates.

## Quick start

**Live demo, no install:** visit https://thomashaydon26-pixel.github.io/stormcrew/, or open `stormcrew-live.html` in Chrome or Edge. It pulls the current 7-day forecast for the six regions, scores each day with the trained model and shows the crews needed. It also replays four past storms (these work offline), and has the risk engine, trends and labour simulator.

**Full app on Windows:** double-click `start_app.bat`. The first run sets up a private Python environment, downloads the data, trains the model and opens the Streamlit app. Later runs open in seconds. `update_forecast.bat` saves a daily forecast file.

### From a terminal

Needs Python 3.10+ and internet access to `archive-api.open-meteo.com`, `api.open-meteo.com` and `www.oeb.ca`.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[app]"

stormcrew all          # fetch data (~5 min), train, trends, simulate, 7-day forecast
streamlit run app.py   # interactive app at http://localhost:8501
```

Individual steps:

| Command | What it does | Main outputs (`outputs/`) |
|---|---|---|
| `stormcrew fetch` | Downloads ERA5 daily weather since 1995 for 6 sites, plus OEB major events and reliability data | `data/*.csv` |
| `stormcrew train` | Builds features, trains the model and validates it leave-one-year-out | `risk_model.joblib`, `validation.json`, `coefficients.csv`, `daily_scores.csv` |
| `stormcrew trends` | Annual indicators, decade comparison with t-statistics, and the monthly profile | `annual_indicators.csv`, `trend_table.csv`, `monthly_profile.csv` |
| `stormcrew forecast` | Scores the next 7 days | `forecast_YYYY-MM-DD.csv` |
| `stormcrew simulate --events-per-year 4.4 --size-change 0.25 --capacity 3000` | Runs the annual labour Monte Carlo | `simulation_summary.json` |

To produce a daily forecast file, run `stormcrew forecast` each morning from cron, Windows Task Scheduler or a Databricks job.

**On Databricks:** run `%pip install /path/to/stormcrew` in a notebook. Then call the same functions (`stormcrew.data`, `.features`, `.model`, `.labour`) or the CLI through `stormcrew.cli.main(["train"])`. The CSVs in `data/` and `outputs/` map directly to Delta tables.

## How it works

**Data**

| Source | Content |
|---|---|
| ERA5 reanalysis | Daily peak gust, precipitation, snowfall, and high and low temperature for Perth, Peterborough, Orillia, Owen Sound, London and Sudbury. Pinned to ERA5 so the 30-year record comes from one model. |
| OEB RRR 2.1.4.2.10, Major Event Response Reporting | One row per major event: date, cause, customers interrupted, hours to restore 90%, and whether outside crews helped. Older reports give some of these in prose, which the parser reads. |
| OEB RRR 2.1.4.2, System Reliability Indicators | Annual customer-hours of interruption from major and non-major events. |

The OEB files go back to 2017 and are snapshotted in `stormcrew/bundled/` (37 Hydro One events to June 2026), so the labour model works offline.

**Risk model** (`features.py`, `model.py`)

There are nine regional features a day:
- strongest gust above each site's normal
- how widespread the wind is
- sites at extreme gusts
- freezing rain
- heaviest precipitation
- snow
- mean daytime high
- warm-and-wet sites
- warm-day gusts

Each feature takes the worse of today and yesterday. Two interactions are added: thunderstorm (warm × gusty) and ice storm (freezing rain × heavy precipitation).

The model is a weighted logistic regression, with major-event days upweighted 20× because they are about 1% of days. It is deliberately simple: 37 events can't support a deep model, and every coefficient can be explained.

**Validation** is leave-one-year-out: the model is retrained with each year hidden and scored on that year. Probabilities are then recalibrated so that expected events over the training period equal actual events. "Storm days" are the riskiest 10% of days, about 37 a year, close to the utility's own 10-year average of 33.

**Forecast** (`forecast.py`): forecast models show stronger gusts than ERA5. Before scoring, each site's forecast gusts are quantile-mapped onto the ERA5 scale using the 92 past days where both exist.

**Labour** (`labour.py`)

```
person-hours  = labour factor × customers interrupted × hours to restore 90%
window (days) = 1.6 × hours to restore 90% / 24
peak people   = person-hours / (window × shift hours × 60% loading)
```

- **Event size:** lognormal fitted to the 37 events (median about 222,000 customers).
- **Restoration time:** rises with event size (log-log fit on the 29 events with reported times).
- **Labour factor:** 0.0027, calibrated to the March 2025 ice storm. That storm hit 1.13M customers and took 182 h to restore 90%, with 4,800+ staff. The model reproduces about 4,780 people.
- **Check against the 2022 derecho:** the model gives about 3,750 people, against 3,200 reported (including about 500 from outside).

All assumptions are in `config.py`, with their sources.

## Results from the build run (December 2026)

These numbers come from the first analysis, which ran the same method on the real data:

| Result | Value |
|---|---|
| Leave-one-year-out AUC | 0.91 |
| Events caught, riskiest 10% of days (held-out years) | 29 of 37 |
| Events caught, riskiest 5% of days | 21 of 37 |
| Expected major events from weather, 1995–2005 | 3.7 a year |
| Expected major events from weather, 2015–2025 | 3.9 a year (not a significant trend) |
| Winter rain days, change between those decades | +24% |
| Freezing-rain days, change between those decades | +30% |
| Share of major-event customer-hours since 2015 from 2018, 2022 and 2025 | 68% |
| Months with the most major events | April to June, and December |

The winter rain and freezing-rain changes are individually not significant (|t| < 2), but both point the same way. Your own run will differ slightly, because ERA5 gets revised and this package uses scikit-learn's solver.

## Limits

- Six points stand in for a province-wide territory. Daily reanalysis smooths fast summer thunderstorms, and these account for most missed events. Hourly data, lightning or convective (CAPE) indices would help.
- Event size is drawn from history, not predicted from the weather.
- Labour covers major events only, not everyday outages.
- The OEB moves its open-data files each year. If `fetch` fails, update the URLs in `config.py` from oeb.ca/node/4314 and oeb.ca/node/3785.

## With internal data

The obvious next steps with utility data are:
- replace the labour factor with measured crew-hours per event, from timesheets and work orders
- predict event size and duration from the weather, using outage-management records
- add operations-centre geography so crews can be pre-staged by region
- track overtime and fatigue during multi-day events

## Tests

```bash
pip install -e ".[dev]" && pytest
```

The tests run offline on synthetic weather with storms injected on the real event dates. They cover the parsers, features, training and calibration, labour calibration against the ice storm and derecho, simulation behaviour, forecast bias correction and scoring.

## Data sources

- OEB Open Data: https://oeb.ca/node/4314 (major events) and https://oeb.ca/node/3785 (reliability)
- Open-Meteo historical weather API (ERA5): https://open-meteo.com/en/docs/historical-weather-api
- Hydro One 2025 annual report: https://www.hydroone.com/investor-relations/2025-annual-report
- Hydro One news release, May 26 2022 (derecho response, 3,200 workers)
