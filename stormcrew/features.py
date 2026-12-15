"""Turn six sites of daily weather into one row of regional storm features a day.

The features describe how unusual the day is across the whole territory:
how far the strongest gust sits above each site's normal, how widespread the
wind is, freezing rain, heavy rain, snow, and a warm-and-wet signal for
thunderstorms. Each feature also looks back one day, because a storm that
arrives in the evening is often reported as a major event the next morning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "gust_excess",      # strongest gust above that site's median, /10 km/h
    "wind_spread",      # summed gust excess across sites, /30
    "extreme_sites",    # sites at or above their 98th-percentile gust
    "freezing_rain",    # log(1 + mm of rain falling with highs <= 3C, lows < 0C)
    "heaviest_precip",  # log(1 + max precipitation mm)
    "heaviest_snow",    # log(1 + max snowfall cm)
    "mean_high",        # mean daytime high, /10 C
    "warm_wet_sites",   # sites with high >= 24C and >= 2 mm rain
    "warm_gust",        # gust_excess on days with mean high >= 20C
]


def site_baselines(wx: pd.DataFrame) -> pd.DataFrame:
    """Each site's median and 98th-percentile daily gust over the history."""
    g = wx.groupby("site")["wind_gusts_10m_max"]
    return pd.DataFrame({"g50": g.quantile(0.5), "g98": g.quantile(0.98)})


def daily_features(wx: pd.DataFrame, baselines: pd.DataFrame | None = None) -> pd.DataFrame:
    """Regional feature table indexed by date.

    `baselines` should come from the training history; pass them in when
    scoring a forecast so the forecast is judged against the same normals.
    """
    base = site_baselines(wx) if baselines is None else baselines
    w = wx.join(base, on="site").fillna({"precipitation_sum": 0, "snowfall_sum": 0})
    w["excess"] = (w["wind_gusts_10m_max"] - w["g50"]).clip(lower=0)
    w["extreme"] = (w["wind_gusts_10m_max"] >= w["g98"]).astype(int)
    # Open-Meteo reports snowfall in cm at ~0.7 cm per mm of water.
    liquid = (w["precipitation_sum"] - w["snowfall_sum"] / 0.7).clip(lower=0)
    icy = (w["temperature_2m_max"] <= 3) & (w["temperature_2m_min"] <= -0.5)
    w["frz"] = np.where(icy, liquid, 0.0)
    w["warmwet"] = ((w["temperature_2m_max"] >= 24) & (w["precipitation_sum"] >= 2)).astype(int)

    g = w.groupby("date")
    f = pd.DataFrame({
        "gust_excess": g["excess"].max() / 10,
        "wind_spread": g["excess"].sum() / 30,
        "extreme_sites": g["extreme"].sum(),
        "freezing_rain": np.log1p(g["frz"].max()),
        "heaviest_precip": np.log1p(g["precipitation_sum"].max()),
        "heaviest_snow": np.log1p(g["snowfall_sum"].max()),
        "mean_high": g["temperature_2m_max"].mean() / 10,
        "warm_wet_sites": g["warmwet"].sum(),
    })
    f["warm_gust"] = np.where(f["mean_high"] >= 2.0, f["gust_excess"], 0.0)
    f = f.sort_index()
    # Two-day window: today or yesterday, whichever is worse.
    return f.combine(f.shift(1), np.fmax).fillna(f)[FEATURES]


def label_days(index: pd.DatetimeIndex, events: pd.DataFrame) -> pd.Series:
    """1 on days a major event started, else 0."""
    y = pd.Series(0, index=index, name="major_event")
    y.loc[y.index.isin(pd.to_datetime(events["date"]))] = 1
    return y
