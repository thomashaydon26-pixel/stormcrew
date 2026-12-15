"""Is the weather getting more unstable? Annual indicators and their trends."""
from __future__ import annotations

import numpy as np
import pandas as pd


def annual_indicators(wx: pd.DataFrame, p_daily: pd.Series) -> pd.DataFrame:
    """Per-year indicators, averaged across sites where they are per-site counts.

    expected_events   sum of the model's daily major-event probabilities
    winter_rain_days  Dec-Mar days with >= 2 mm of liquid precipitation
    freezing_rain_days >= 2 mm liquid with highs <= 3C and lows < 0C
    freeze_thaw_days  days crossing 0C
    heavy_rain_days   >= 25 mm precipitation
    """
    w = wx.copy()
    w["year"] = w["date"].dt.year
    m = w["date"].dt.month
    liquid = (w["precipitation_sum"].fillna(0) - w["snowfall_sum"].fillna(0) / 0.7).clip(lower=0)
    w["winter_rain"] = ((m.isin([12, 1, 2, 3])) & (liquid >= 2)).astype(int)
    w["freezing_rain"] = ((liquid >= 2) & (w["temperature_2m_max"] <= 3)
                          & (w["temperature_2m_min"] <= -0.5)).astype(int)
    w["freeze_thaw"] = ((w["temperature_2m_max"] > 0) & (w["temperature_2m_min"] < 0)).astype(int)
    w["heavy_rain"] = (w["precipitation_sum"] >= 25).astype(int)
    per_site = w.groupby(["year", "site"])[["winter_rain", "freezing_rain", "freeze_thaw", "heavy_rain"]].sum()
    out = per_site.groupby("year").mean().add_suffix("_days")
    out["days_of_data"] = w.groupby("year")["date"].nunique()
    out["expected_events"] = p_daily.groupby(p_daily.index.year).sum()
    return out.round(2)


def trend_table(ind: pd.DataFrame, first=(1995, 2005), last=(2015, 2025)) -> pd.DataFrame:
    """Decade comparison and linear trend with a t-statistic for each indicator.

    Only complete years are used. |t| above about 2 suggests a real trend;
    below that, the change could be year-to-year noise.
    """
    full = ind[ind["days_of_data"] >= 365]
    rows = []
    for col in [c for c in full.columns if c != "days_of_data"]:
        y = full[col].to_numpy(float)
        x = full.index.to_numpy(float)
        b, a = np.polyfit(x, y, 1)
        resid = y - (a + b * x)
        se = np.sqrt(resid.var(ddof=2) / ((x - x.mean()) ** 2).sum())
        early = full.loc[first[0]:first[1], col].mean()
        late = full.loc[last[0]:last[1], col].mean()
        rows.append({"indicator": col, f"{first[0]}-{first[1]}": round(early, 2),
                     f"{last[0]}-{last[1]}": round(late, 2),
                     "change_pct": round((late / early - 1) * 100, 1) if early else np.nan,
                     "trend_per_decade": round(b * 10, 2), "t_stat": round(b / se, 2) if se else np.nan})
    return pd.DataFrame(rows)


def monthly_profile(events: pd.DataFrame, tiers: pd.Series) -> pd.DataFrame:
    """Events by start month and average storm days per month."""
    ev = pd.to_datetime(events["date"]).dt.month.value_counts().reindex(range(1, 13), fill_value=0)
    storm = (tiers != "Normal").astype(int)
    years = storm.index.year.nunique()
    sd = storm.groupby(storm.index.month).sum() / years
    return pd.DataFrame({"major_events": ev, "storm_days_per_year": sd.round(1)}).rename_axis("month")
