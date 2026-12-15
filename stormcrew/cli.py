"""Command line: `stormcrew <command>`.

    fetch     download weather history and OEB event data (about 5 minutes)
    train     build features, train and validate the risk model
    trends    annual instability indicators, decade comparison, monthly profile
    forecast  score the next 7 days and estimate crews
    simulate  annual labour Monte Carlo
    all       every step above, in order
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import pandas as pd

from . import data
from .config import LabourAssumptions, SimulationSettings
from .features import daily_features, label_days, site_baselines
from .labour import calibration_checks, fit_severity, simulate_years
from .model import RiskModel, train
from .trends import annual_indicators, monthly_profile, trend_table

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)


def _paths(args):
    d, out = Path(args.data_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return d, out, out / "risk_model.joblib"


def cmd_fetch(args):
    d, _, _ = _paths(args)
    print("Downloading OEB major events and reliability data...")
    ev, rel = data.fetch_oeb(d)
    print(f"  {len(ev)} major events, {len(rel)} years of reliability data")
    print("Downloading daily ERA5 weather for 6 sites since 1995 (pauses between sites)...")
    wx = data.fetch_weather_history(data_dir=d)
    print(f"  {len(wx):,} site-days, {wx['date'].min():%Y-%m-%d} to {wx['date'].max():%Y-%m-%d}")


def _build(args):
    d, out, mp = _paths(args)
    wx = data.load_weather(d)
    ev = data.load_events(d)
    base = site_baselines(wx)
    X = daily_features(wx, base)
    y = label_days(X.index, ev)
    return d, out, mp, wx, ev, base, X, y


def cmd_train(args):
    d, out, mp, wx, ev, base, X, y = _build(args)
    model = train(X, y, base)
    model.save(mp)
    v = model.validation
    (out / "validation.json").write_text(json.dumps(v, indent=2))
    model.coefficients().round(3).to_csv(out / "coefficients.csv", header=["coefficient"])
    p = model.probability(X)
    pd.DataFrame({"p_major_event": p, "tier": model.tier(X), "major_event": y}).to_csv(out / "daily_scores.csv")
    print(f"Trained on {v['train_period']}: {v['events']} events over {v['days']:,} days")
    print(f"Leave-one-year-out AUC: {v['loyo_auc']}")
    print(f"Riskiest 10% of days (~{v['storm_days_per_year']}/yr) catch {v['events_caught_top10pct_days']} "
          f"of {v['events']} events; riskiest 5% catch {v['events_caught_top5pct_days']}")
    print("Missed:", ", ".join(v["missed_events"]) or "none")
    print("\nStrongest drivers (standardised coefficients):")
    print(model.coefficients().round(2).head(6).to_string())


def _model(mp) -> RiskModel:
    if not mp.exists():
        raise SystemExit(f"{mp} not found: run `stormcrew train` first.")
    return RiskModel.load(mp)


def cmd_trends(args):
    d, out, mp, wx, ev, base, X, y = _build(args)
    model = _model(mp)
    ind = annual_indicators(wx, model.probability(X))
    tt = trend_table(ind)
    mon = monthly_profile(ev, model.tier(X))
    rel = data.load_reliability(d)
    ind.to_csv(out / "annual_indicators.csv")
    tt.to_csv(out / "trend_table.csv", index=False)
    mon.to_csv(out / "monthly_profile.csv")
    print("Decade comparison and trend (|t| > 2 suggests a real trend):")
    print(tt.to_string(index=False))
    if not rel.empty:
        r = rel.set_index("year")["major_customer_hours"] / 1e6
        top3 = r.nlargest(3)
        print(f"\nMajor-event customer-hours {r.index.min()}-{r.index.max()}: {r.sum():.0f}M total; "
              f"top 3 years ({', '.join(map(str, top3.index))}) = {top3.sum() / r.sum():.0%}")
    print("\nMonthly profile:")
    print(mon.T.to_string())


def _labour(args) -> LabourAssumptions:
    la = LabourAssumptions()
    return replace(la, in_house_capacity=args.capacity or la.in_house_capacity,
                   cost_per_hour=args.cost or la.cost_per_hour,
                   shift_hours=args.shift or la.shift_hours)


def cmd_forecast(args):
    from .forecast import score_forecast
    d, out, _ = _paths(args)
    model = _model(out / "risk_model.joblib")
    wx = data.load_weather(d)
    sev = fit_severity(data.load_events(d))
    print("Downloading 7-day forecast for 6 sites...")
    fc = data.fetch_forecast()
    table = score_forecast(fc, wx, model, sev, _labour(args))
    path = out / f"forecast_{date.today():%Y-%m-%d}.csv"
    table.to_csv(path)
    print(table.to_string())
    print(f"\nSaved {path}")


def cmd_simulate(args):
    d, out, _ = _paths(args)
    sev = fit_severity(data.load_events(d))
    la = _labour(args)
    s = SimulationSettings(events_per_year=args.events_per_year, size_change=args.size_change, labour=la)
    res = simulate_years(sev, s)
    sm = res["summary"]
    (out / "simulation_summary.json").write_text(json.dumps(sm, indent=2))
    print(f"Event size: median {sev.customers_quantile(.5):,.0f} customers, "
          f"1-in-10 {sev.customers_quantile(.9):,.0f} ({sev.n_events} events)")
    print(f"{s.years:,} simulated years at {s.events_per_year} events/yr, size change {s.size_change:+.0%}:")
    print(f"  person-hours   P50 {sm['person_hours_p50']:,.0f}   P90 {sm['person_hours_p90']:,.0f}   P99 {sm['person_hours_p99']:,.0f}")
    print(f"  FTE equivalent P50 {sm['fte_p50']:,.0f}   P90 {sm['fte_p90']:,.0f}")
    print(f"  labour cost    P50 ${sm['cost_p50'] / 1e6:,.1f}M   P90 ${sm['cost_p90'] / 1e6:,.1f}M")
    print(f"  years with an event beyond in-house capacity ({la.in_house_capacity:,}): "
          f"{sm['share_of_years_beyond_in_house']:.0%}")
    print("\nCalibration check against reported events:")
    print(calibration_checks(la, sev).to_string(index=False))


def cmd_all(args):
    if not args.skip_fetch:
        cmd_fetch(args)
    cmd_train(args)
    print()
    cmd_trends(args)
    print()
    cmd_simulate(args)
    print()
    cmd_forecast(args)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="stormcrew", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="outputs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "train", "trends"):
        sub.add_parser(name)
    for name in ("forecast", "simulate", "all"):
        p = sub.add_parser(name)
        p.add_argument("--capacity", type=int, help="in-house surge capacity, people")
        p.add_argument("--cost", type=float, help="emergency labour cost per hour")
        p.add_argument("--shift", type=float, help="shift length, hours")
        p.add_argument("--events-per-year", type=float, default=3.9)
        p.add_argument("--size-change", type=float, default=0.0, help="e.g. 0.25 for 25%% larger events")
        if name == "all":
            p.add_argument("--skip-fetch", action="store_true")
    args = ap.parse_args(argv)
    {"fetch": cmd_fetch, "train": cmd_train, "trends": cmd_trends, "forecast": cmd_forecast,
     "simulate": cmd_simulate, "all": cmd_all}[args.cmd](args)


if __name__ == "__main__":
    main()
