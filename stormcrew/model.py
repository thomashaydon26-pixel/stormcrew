"""Daily major-event risk model.

A weighted logistic regression on standardised regional features plus two
interactions (warm x gusty for thunderstorms, freezing rain x heavy precip
for ice storms). Simple on purpose: 37 events cannot support a deep model,
and every coefficient can be explained to an operations or HR audience.

Validation is leave-one-year-out: retrain with one year hidden, predict it,
repeat for every year, then score all the held-out predictions together.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from . import config
from .features import FEATURES


def _design(X: pd.DataFrame, mu: pd.Series, sd: pd.Series) -> np.ndarray:
    z = (X[FEATURES] - mu) / sd
    inter = np.column_stack([
        z["mean_high"] * z["gust_excess"],
        z["freezing_rain"] * z["heaviest_precip"],
    ])
    return np.column_stack([z.to_numpy(), inter])


def _fit(X: pd.DataFrame, y: pd.Series, mu, sd) -> LogisticRegression:
    clf = LogisticRegression(C=config.L2_C, class_weight={0: 1.0, 1: config.POSITIVE_WEIGHT},
                             max_iter=2000)
    clf.fit(_design(X, mu, sd), y.to_numpy())
    return clf


@dataclass
class RiskModel:
    clf: LogisticRegression
    mu: pd.Series
    sd: pd.Series
    baselines: pd.DataFrame
    offset: float = 0.0            # recalibrates the upweighted model to real event rates
    storm_day_score: float = 0.0   # raw score cut-off for the top STORM_DAY_SHARE of days
    validation: dict = field(default_factory=dict)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.clf.decision_function(_design(X, self.mu, self.sd))

    def probability(self, X: pd.DataFrame) -> pd.Series:
        """Calibrated chance that a major event starts on each day."""
        p = 1 / (1 + np.exp(-(self.score(X) + self.offset)))
        return pd.Series(p, index=X.index, name="p_major_event")

    def tier(self, X: pd.DataFrame) -> pd.Series:
        s = self.score(X)
        p = self.probability(X)
        t = np.where(p >= 0.10, "Major-event watch",
                     np.where(s >= self.storm_day_score, "Storm day", "Normal"))
        return pd.Series(t, index=X.index, name="tier")

    def coefficients(self) -> pd.Series:
        names = FEATURES + ["warm_x_gust", "freezing_x_precip"]
        return pd.Series(self.clf.coef_[0], index=names).sort_values(key=abs, ascending=False)

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "RiskModel":
        return joblib.load(path)


def train(X: pd.DataFrame, y: pd.Series, baselines: pd.DataFrame,
          start: str = config.TRAIN_START, end: str | None = None) -> RiskModel:
    """Fit on the event-reporting period, validate by year, calibrate."""
    end = end or y[y == 1].index.max().strftime("%Y-%m-%d")
    # Train through the end of the last month with a reported event.
    end = (pd.Timestamp(end) + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
    Xt, yt = X.loc[start:end], y.loc[start:end]
    mu, sd = Xt.mean(), Xt.std(ddof=0).replace(0, 1)

    # Leave-one-year-out validation
    years = Xt.index.year
    held = pd.Series(np.nan, index=Xt.index)
    for yr in np.unique(years):
        tr, te = years != yr, years == yr
        if yt[tr].sum() == 0:
            continue
        clf = _fit(Xt[tr], yt[tr], mu, sd)
        held[te] = clf.decision_function(_design(Xt[te], mu, sd))
    ok = held.notna()
    auc = roc_auc_score(yt[ok], held[ok]) if yt[ok].nunique() == 2 else float("nan")
    cut = {}
    for share in (0.05, 0.10):
        th = held[ok].quantile(1 - share)
        cut[share] = int(((held >= th) & (yt == 1)).sum())
    missed_th = held[ok].quantile(1 - config.STORM_DAY_SHARE)
    missed = [d.strftime("%Y-%m-%d") for d in yt[(yt == 1) & (held < missed_th)].index]

    # Final model on everything, then shift the intercept so expected events
    # over the training period equal the events that actually happened.
    clf = _fit(Xt, yt, mu, sd)
    model = RiskModel(clf, mu, sd, baselines)
    s = model.score(Xt)
    target = yt.sum()
    lo, hi = -15.0, 15.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(s + mid)))).sum() > target:
            hi = mid
        else:
            lo = mid
    model.offset = (lo + hi) / 2
    model.storm_day_score = float(np.quantile(s, 1 - config.STORM_DAY_SHARE))
    model.validation = {
        "train_period": f"{start} to {end}",
        "days": int(len(yt)), "events": int(target),
        "loyo_auc": round(float(auc), 3),
        "events_caught_top5pct_days": cut[0.05],
        "events_caught_top10pct_days": cut[0.10],
        "storm_days_per_year": round(config.STORM_DAY_SHARE * 365.25, 1),
        "missed_events": missed,
    }
    return model
