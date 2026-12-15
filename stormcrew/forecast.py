"""Score the next seven days.

The model learned from ERA5 reanalysis, which smooths peak gusts. Operational
forecast models usually show stronger gusts, so raw forecasts would over-alert.
Before scoring, each site's forecast gusts are mapped onto the ERA5 scale by
quantile matching over the recent days where both exist.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import LabourAssumptions
from .features import daily_features
from .labour import Severity, event_labour
from .model import RiskModel


def bias_correct(fc: pd.DataFrame, era5: pd.DataFrame, min_overlap: int = 30) -> pd.DataFrame:
    """Quantile-map forecast gusts to ERA5 per site using overlapping past days.

    Inside the overlap's range, values follow the matched quantiles. Outside it,
    the forecast keeps its distance from the nearest matched end, so a record
    gust in the forecast stays a record after correction.
    """
    out = fc.copy()
    for site, f in fc.groupby("site"):
        e = era5[era5["site"] == site].set_index("date")["wind_gusts_10m_max"].rename("era5")
        both = f.set_index("date")["wind_gusts_10m_max"].rename("fc").to_frame().join(e, how="inner").dropna()
        if len(both) < min_overlap:
            continue
        qs = np.linspace(0.02, 0.98, 25)
        src = np.maximum.accumulate(np.quantile(both["fc"], qs))
        dst = np.maximum.accumulate(np.quantile(both["era5"], qs))
        idx = out["site"] == site
        g = out.loc[idx, "wind_gusts_10m_max"].to_numpy(float)
        mapped = np.interp(g, src, dst)
        mapped = np.where(g < src[0], g - (src[0] - dst[0]), mapped)
        mapped = np.where(g > src[-1], g - (src[-1] - dst[-1]), mapped)
        out.loc[idx, "wind_gusts_10m_max"] = np.maximum(mapped, 0)
    return out


def score_forecast(fc: pd.DataFrame, era5: pd.DataFrame, model: RiskModel,
                   sev: Severity, la: LabourAssumptions, today=None) -> pd.DataFrame:
    """One row per forecast day: risk, tier and the labour it would need."""
    corrected = bias_correct(fc, era5)
    X = daily_features(corrected, model.baselines)
    today = pd.Timestamp(today or pd.Timestamp.now().normalize())
    X = X[X.index >= today]
    p = model.probability(X)
    tier = model.tier(X)
    c50, c90 = sev.customers_quantile(0.5), sev.customers_quantile(0.9)
    typ = event_labour(c50, float(sev.hours_to_90(c50)), la)
    bad = event_labour(c90, float(sev.hours_to_90(c90)), la)
    raw = fc.groupby("date").agg(peak_gust_kmh=("wind_gusts_10m_max", "max"),
                                 max_precip_mm=("precipitation_sum", "max"),
                                 max_snow_cm=("snowfall_sum", "max"),
                                 mean_high_c=("temperature_2m_max", "mean"))
    out = pd.DataFrame({
        "p_major_event": p.round(4), "tier": tier,
        "expected_person_hours": (p * typ["person_hours"]).round(0),
        "crew_if_typical_event": round(typ["peak_workforce"]),
        "crew_if_severe_event": round(bad["peak_workforce"]),
    }).join(raw.round(1))
    out.index.name = "date"
    return out
