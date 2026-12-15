"""Synthetic weather for offline tests: seasonal noise plus storms on event dates."""
import numpy as np
import pandas as pd

from stormcrew import config


def make_weather(events: pd.DataFrame, start="1995-01-01", end="2026-12-08", seed=1,
                 false_alarms_per_year=6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    doy = dates.dayofyear.to_numpy()
    season = np.cos(2 * np.pi * (doy - 200) / 365.25)  # +1 mid-July, -1 mid-January
    ev = set(pd.to_datetime(events["date"]))
    storm_days = np.array([d in ev for d in dates])
    # Weather-only storms that caused no major event, so the model can't be perfect.
    extra = rng.random(len(dates)) < false_alarms_per_year / 365.25
    frames = []
    for site in config.SITES:
        tmax = 10 + 14 * season + rng.normal(0, 4, len(dates))
        tmin = tmax - 9 + rng.normal(0, 2, len(dates))
        gust = rng.gamma(9, 4.3, len(dates))
        precip = rng.gamma(0.5, 5, len(dates)) * (rng.random(len(dates)) < 0.4)
        hit = (storm_days | extra) & (rng.random(len(dates)) < 0.7)
        gust = np.where(hit, gust + rng.normal(35, 10, len(dates)), gust)
        precip = np.where(hit, precip + rng.gamma(4, 5, len(dates)), precip)
        snow = np.where(tmax < 0, precip * 0.7, 0.0)
        frames.append(pd.DataFrame({
            "date": dates, "site": site, "wind_gusts_10m_max": gust.round(1),
            "precipitation_sum": precip.round(1), "snowfall_sum": snow.round(2),
            "temperature_2m_max": tmax.round(1), "temperature_2m_min": tmin.round(1)}))
    return pd.concat(frames, ignore_index=True)
