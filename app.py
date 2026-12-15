"""Storm crew planner: Streamlit app.

Run after `stormcrew fetch` and `stormcrew train`:
    streamlit run app.py
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from stormcrew import data
from stormcrew.config import LabourAssumptions, SimulationSettings
from stormcrew.features import FEATURES, daily_features, site_baselines
from stormcrew.labour import calibration_checks, event_labour, fit_severity, simulate_years
from stormcrew.model import RiskModel
from stormcrew.trends import annual_indicators, monthly_profile, trend_table

DATA, OUT = Path("data"), Path("outputs")
TIER_COLOUR = {"Normal": "#3fae6a", "Storm day": "#f2b000", "Major-event watch": "#e0482f"}
ACCENT, BLUE = "#ff6a2b", "#257de0"

st.set_page_config(page_title="Storm crew planner", layout="wide")
st.title("Storm crew planner")
st.caption("Links Ontario storm weather to major distribution outages and the line-crew labour "
           "needed to restore power. Built from public data (OEB filings, ERA5 weather, utility "
           "reports). Independent concept; labour figures are modelled estimates.")


@st.cache_resource
def load_all():
    model = RiskModel.load(OUT / "risk_model.joblib")
    wx = data.load_weather(DATA)
    ev = data.load_events(DATA)
    rel = data.load_reliability(DATA)
    X = daily_features(wx, model.baselines)
    p = model.probability(X)
    return model, wx, ev, rel, X, p


if not (OUT / "risk_model.joblib").exists() or not (DATA / "weather_history.csv").exists():
    st.warning("No trained model yet. In a terminal, run `stormcrew fetch` then `stormcrew train`, "
               "then reload this page.")
    st.stop()

model, wx, ev, rel, X, p_hist = load_all()
sev = fit_severity(ev)

with st.sidebar:
    st.header("Labour assumptions")
    la = LabourAssumptions()
    la = replace(
        la,
        in_house_capacity=st.number_input("In-house surge capacity, people", 500, 10000, la.in_house_capacity, 100),
        shift_hours=st.slider("Shift length, hours", 10, 16, int(la.shift_hours)),
        cost_per_hour=st.number_input("Emergency labour cost, $/h", 40, 250, int(la.cost_per_hour), 5),
        labour_factor=st.number_input("Labour factor (person-hours per customer-outage-hour)",
                                      0.0005, 0.01, la.labour_factor, 0.0001, format="%.4f"),
    )
    st.caption("Labour factor default is calibrated to the March 2025 ice storm.")

tabs = st.tabs(["7-day forecast", "Risk engine", "Trends", "Labour simulator", "Model card"])

# ------------------------------------------------------------ forecast
with tabs[0]:
    st.subheader("Next 7 days")
    st.write("Pulls the latest forecast for six regions, corrects forecast gusts to the scale the "
             "model was trained on, and scores each day.")
    if st.button("Fetch and score the forecast", type="primary"):
        from stormcrew.forecast import score_forecast
        with st.spinner("Downloading forecast..."):
            fc = data.fetch_forecast()
        st.session_state["fc"] = score_forecast(fc, wx, model, sev, la)
    fc_tab = st.session_state.get("fc")
    if fc_tab is not None:
        worst = fc_tab["p_major_event"].idxmax()
        c = st.columns(3)
        c[0].metric("Highest-risk day", worst.strftime("%a %b %d"))
        c[1].metric("Chance of a major event that day", f"{fc_tab.loc[worst, 'p_major_event']:.1%}")
        c[2].metric("Storm days this week", int((fc_tab["tier"] != "Normal").sum()))
        fig = px.bar(fc_tab.reset_index(), x="date", y="p_major_event", color="tier",
                     color_discrete_map=TIER_COLOUR, labels={"p_major_event": "Chance of major event"})
        fig.update_layout(yaxis_tickformat=".0%", height=320, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(fc_tab, width="stretch")
        st.download_button("Download CSV", fc_tab.to_csv().encode(), "forecast.csv", "text/csv")

# ------------------------------------------------------------ risk engine
with tabs[1]:
    st.subheader("What-if: score any day's weather")
    g50 = float(model.baselines["g50"].mean())
    presets = {
        "2025 ice storm": dict(gust=68, reg=1, frz=25, rain=26, snow=9, temp=3),
        "2022 derecho": dict(gust=62, reg=4, frz=0, rain=35, snow=0, temp=25),
        "May 2018 windstorm": dict(gust=98, reg=4, frz=0, rain=19, snow=0, temp=19),
        "Calm day": dict(gust=35, reg=0, frz=0, rain=0, snow=0, temp=15),
    }
    pick = st.radio("Start from", list(presets), horizontal=True)
    v = presets[pick]
    a, b = st.columns(2)
    with a:
        gust = st.slider("Peak wind gust, km/h", 30, 130, v["gust"], key=f"g{pick}")
        reg = st.slider("Regions with damaging wind (of 6)", 0, 6, v["reg"], key=f"r{pick}")
        frz = st.slider("Freezing rain, mm", 0, 40, v["frz"], key=f"f{pick}")
    with b:
        rain = st.slider("Heaviest rainfall, mm", 0, 80, v["rain"], key=f"p{pick}")
        snow = st.slider("Snowfall, cm", 0, 40, v["snow"], key=f"s{pick}")
        temp = st.slider("Average daytime high, °C", -20, 35, v["temp"], key=f"t{pick}")
    ga = max(0.0, gust - g50)
    g98 = float(model.baselines["g98"].mean())
    row = pd.DataFrame([{
        "gust_excess": ga / 10, "wind_spread": ga * (reg + 0.25 * (6 - reg)) / 30,
        "extreme_sites": reg if gust >= g98 else 0, "freezing_rain": np.log1p(frz),
        "heaviest_precip": np.log1p(max(rain, frz)), "heaviest_snow": np.log1p(snow),
        "mean_high": temp / 10, "warm_wet_sites": max(1, reg) if (temp >= 24 and rain >= 2) else 0,
        "warm_gust": ga / 10 if temp >= 20 else 0.0}])[FEATURES]
    prob = float(model.probability(row).iloc[0])
    tier = model.tier(row).iloc[0]
    c = st.columns(3)
    c[0].metric("Chance this day starts a major event", f"{prob:.1%}")
    c[1].metric("Tier", tier)
    c[2].metric("Riskier than", f"{(p_hist < prob).mean():.0%} of days since 1995")
    c50, c90 = sev.customers_quantile(.5), sev.customers_quantile(.9)
    typ, bad = (event_labour(c, float(sev.hours_to_90(c)), la) for c in (c50, c90))
    st.write("**If it becomes a major event** (size drawn from history, not yet predicted from weather):")
    st.table(pd.DataFrame({
        "Typical (median)": [f"{c50:,.0f}", f"{typ['hours_to_restore_90']:.0f}", f"{typ['person_hours']:,.0f}",
                             f"{typ['peak_workforce']:,.0f}", f"${typ['cost'] / 1e6:,.1f}M"],
        "Severe (1 in 10)": [f"{c90:,.0f}", f"{bad['hours_to_restore_90']:.0f}", f"{bad['person_hours']:,.0f}",
                             f"{bad['peak_workforce']:,.0f}", f"${bad['cost'] / 1e6:,.1f}M"]},
        index=["Customers out", "Hours to restore 90%", "Person-hours", "Peak workforce", "Labour cost"]))

# ------------------------------------------------------------ trends
with tabs[2]:
    ind = annual_indicators(wx, p_hist)
    tt = trend_table(ind)
    st.subheader("Is the weather getting more unstable?")
    st.write("Decade comparison and linear trend. |t| above about 2 suggests a real trend; "
             "below that the change may be noise.")
    st.dataframe(tt, width="stretch", hide_index=True)
    col = st.selectbox("Indicator", [c for c in ind.columns if c != "days_of_data"])
    full = ind[ind["days_of_data"] >= 365].reset_index()
    fig = px.bar(full, x="year", y=col, color_discrete_sequence=[BLUE])
    if col == "expected_events":
        act = ev.assign(year=pd.to_datetime(ev["date"]).dt.year).groupby("year").size().rename("actual").reset_index()
        fig.add_scatter(x=act["year"], y=act["actual"], mode="markers", name="Declared events",
                        marker=dict(color=ACCENT, size=10))
    fig.update_layout(height=340, margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")
    if not rel.empty:
        st.write("**Customer-hours lost to major events** (OEB reliability filings)")
        r = rel.assign(millions=rel["major_customer_hours"] / 1e6)
        f2 = px.bar(r, x="year", y="millions", color_discrete_sequence=[ACCENT])
        f2.update_layout(height=300, margin=dict(t=10), yaxis_title="Million customer-hours")
        st.plotly_chart(f2, width="stretch")
    mon = monthly_profile(ev, model.tier(X))
    st.write("**When events happen**")
    f3 = go.Figure()
    f3.add_bar(x=mon.index, y=mon["major_events"], name="Major events (count)", marker_color=ACCENT)
    f3.update_layout(height=280, margin=dict(t=10), xaxis=dict(tickmode="array", tickvals=list(range(1, 13)),
                     ticktext=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]))
    st.plotly_chart(f3, width="stretch")

# ------------------------------------------------------------ simulator
with tabs[3]:
    st.subheader("Annual labour demand: 20,000 simulated years")
    a, b = st.columns(2)
    lam = a.slider("Major events per year", 1.0, 8.0, 3.9, 0.1,
                   help="2017-21 averaged 3.4; 2022-mid 2026 averaged 4.4")
    size = b.slider("Change in event size", -30, 60, 0, 5, format="%d%%") / 100
    res = simulate_years(sev, SimulationSettings(events_per_year=lam, size_change=size, labour=la))
    sm = res["summary"]
    c = st.columns(4)
    c[0].metric("Person-hours, typical year", f"{sm['person_hours_p50']:,.0f}")
    c[1].metric("Person-hours, bad year (P90)", f"{sm['person_hours_p90']:,.0f}")
    c[2].metric("Cost, typical vs bad", f"${sm['cost_p50'] / 1e6:,.0f}M / ${sm['cost_p90'] / 1e6:,.0f}M")
    c[3].metric("Years exceeding in-house capacity", f"{sm['share_of_years_beyond_in_house']:.0%}")
    ph = res["annual_person_hours"]
    fig = px.histogram(x=ph[ph <= np.quantile(ph, .99)], nbins=40, color_discrete_sequence=[BLUE])
    for q, n in ((sm["person_hours_p50"], "P50"), (sm["person_hours_p90"], "P90")):
        fig.add_vline(x=q, line_dash="dash", annotation_text=n)
    fig.update_layout(height=320, margin=dict(t=10), xaxis_title="Annual restoration person-hours",
                      yaxis_title="Simulated years", showlegend=False)
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------ model card
with tabs[4]:
    st.subheader("Model card")
    st.json(model.validation)
    st.write("**Drivers** (standardised logistic coefficients)")
    st.dataframe(model.coefficients().round(3).rename("coefficient"), width="stretch")
    st.write("**Labour calibration against reported events**")
    st.dataframe(calibration_checks(la, sev), width="stretch", hide_index=True)
    st.markdown("""
**Limits**
- Six weather points stand in for the whole territory; daily reanalysis smooths fast summer
  thunderstorms, which account for most missed events.
- Event size is drawn from history rather than predicted from the weather.
- Labour covers major events only, not everyday outages.
- With internal outage, crew-hour and timesheet data, event size and crew-hours can be learned
  directly and the labour factor replaced with measured values.
""")
