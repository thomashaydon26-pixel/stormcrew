"""From outage events to restoration labour.

Severity: customers interrupted per event follows a lognormal fitted to the
utility's major events. Hours to restore 90% of customers rises with event
size (log-log fit). Labour then follows three transparent steps:

    person-hours  = labour_factor x customers x hours_to_restore_90
    window (days) = window_multiple x hours_to_restore_90 / 24
    peak people   = person-hours / (window x shift_hours x utilisation)

An annual Monte Carlo draws the number of events (Poisson) and each event's
size, giving the spread of yearly demand rather than one average.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import LabourAssumptions, SimulationSettings


@dataclass
class Severity:
    mu: float          # mean of log customers interrupted
    sigma: float       # sd of log customers interrupted
    h_a: float         # log h90 = h_a + h_b * log customers + noise
    h_b: float
    h_sigma: float
    n_events: int
    n_with_hours: int

    def customers_quantile(self, q: float) -> float:
        from statistics import NormalDist
        return float(np.exp(self.mu + self.sigma * NormalDist().inv_cdf(q)))

    def hours_to_90(self, customers, noise=0.0):
        return np.exp(self.h_a + self.h_b * np.log(customers) + self.h_sigma * noise)


def fit_severity(events: pd.DataFrame) -> Severity:
    ci = events["customers_interrupted"].dropna().astype(float)
    logc = np.log(ci)
    h = events.dropna(subset=["customers_interrupted", "hours_to_restore_90"])
    x, y = np.log(h["customers_interrupted"].astype(float)), np.log(h["hours_to_restore_90"].astype(float))
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    return Severity(float(logc.mean()), float(logc.std(ddof=1)), float(a), float(b),
                    float(resid.std(ddof=2)), int(len(ci)), int(len(h)))


def person_hours(customers, hours90, la: LabourAssumptions):
    return la.labour_factor * np.asarray(customers) * np.asarray(hours90)


def peak_workforce(ph, hours90, la: LabourAssumptions):
    window_days = la.window_multiple * np.asarray(hours90) / 24
    return np.asarray(ph) / (window_days * la.shift_hours * la.utilisation)


def event_labour(customers: float, hours90: float, la: LabourAssumptions) -> dict:
    ph = float(person_hours(customers, hours90, la))
    return {
        "customers": customers, "hours_to_restore_90": hours90,
        "person_hours": ph, "peak_workforce": float(peak_workforce(ph, hours90, la)),
        "cost": ph * la.cost_per_hour,
    }


def calibration_checks(la: LabourAssumptions, sev: Severity) -> pd.DataFrame:
    """Compare modelled workforce with what the utility reported."""
    rows = [
        ("2025 ice storm", 1_133_000, 182.0, "4,800+ Hydro One staff plus 30 partner utilities"),
        ("2022 derecho", 890_100, float(sev.hours_to_90(890_100)), "3,200 power workers incl. ~500 external"),
    ]
    out = []
    for name, ci, h, reported in rows:
        e = event_labour(ci, h, la)
        out.append({"event": name, "customers": ci, "hours_to_90": round(h),
                    "modelled_peak_workforce": round(e["peak_workforce"]),
                    "modelled_person_hours": round(e["person_hours"]), "reported": reported})
    return pd.DataFrame(out)


def simulate_years(sev: Severity, s: SimulationSettings) -> dict:
    """Monte Carlo of annual restoration labour. Vectorised over events."""
    rng = np.random.default_rng(s.seed)
    la = s.labour
    n = rng.poisson(s.events_per_year, size=s.years)
    total = int(n.sum())
    year_of = np.repeat(np.arange(s.years), n)
    cust = np.minimum(np.exp(sev.mu + sev.sigma * rng.standard_normal(total)) * (1 + s.size_change),
                      s.max_customers)
    h = sev.hours_to_90(cust, rng.standard_normal(total))
    ph = person_hours(cust, h, la)
    pk = peak_workforce(ph, h, la)

    annual_ph = np.bincount(year_of, weights=ph, minlength=s.years)
    annual_peak = np.zeros(s.years)
    np.maximum.at(annual_peak, year_of, pk)
    over = np.zeros(s.years, dtype=bool)
    np.logical_or.at(over, year_of, pk > la.in_house_capacity)

    q = lambda a, p: float(np.quantile(a, p))
    return {
        "annual_person_hours": annual_ph,
        "summary": {
            "events_per_year": s.events_per_year,
            "size_change": s.size_change,
            "person_hours_p50": q(annual_ph, .5),
            "person_hours_p90": q(annual_ph, .9),
            "person_hours_p99": q(annual_ph, .99),
            "fte_p50": q(annual_ph, .5) / la.fte_hours,
            "fte_p90": q(annual_ph, .9) / la.fte_hours,
            "cost_p50": q(annual_ph, .5) * la.cost_per_hour,
            "cost_p90": q(annual_ph, .9) * la.cost_per_hour,
            "share_of_years_beyond_in_house": float(over.mean()),
            "largest_event_workforce_p90": q(annual_peak, .9),
        },
    }
