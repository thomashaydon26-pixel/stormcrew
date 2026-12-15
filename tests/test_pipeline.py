import numpy as np
import pandas as pd
import pytest

from stormcrew import data
from stormcrew.config import LabourAssumptions, SimulationSettings
from stormcrew.features import FEATURES, daily_features, label_days, site_baselines
from stormcrew.forecast import bias_correct, score_forecast
from stormcrew.labour import calibration_checks, event_labour, fit_severity, simulate_years
from stormcrew.model import RiskModel, train
from stormcrew.trends import annual_indicators, monthly_profile, trend_table
from synthetic import make_weather


@pytest.fixture(scope="module")
def world():
    ev = data.load_events()
    wx = make_weather(ev)
    base = site_baselines(wx)
    X = daily_features(wx, base)
    y = label_days(X.index, ev)
    model = train(X, y, base)
    return ev, wx, base, X, y, model


def test_bundled_events():
    ev = data.load_events()
    assert len(ev) == 37
    assert ev["customers_interrupted"].notna().all()
    assert ev["outside_help"].sum() == 24
    assert ev.loc[ev["date"] == "2025-03-29", "customers_interrupted"].item() == 1_133_000


def test_features(world):
    ev, wx, base, X, y, _ = world
    assert list(X.columns) == FEATURES
    assert X.index.is_monotonic_increasing and X.notna().all().all()
    assert y.sum() == 37
    assert (X["extreme_sites"].between(0, 6)).all()


def test_model_learns_and_calibrates(world):
    ev, wx, base, X, y, model = world
    v = model.validation
    assert v["events"] == 37
    assert v["loyo_auc"] > 0.8, v
    p = model.probability(X.loc[v["train_period"][:10]:v["train_period"][-10:]])
    assert p.sum() == pytest.approx(37, rel=0.01)  # calibrated to the real event count
    tiers = model.tier(X)
    share = (tiers != "Normal").loc["2017":"2025"].mean()
    assert 0.07 < share < 0.14


def test_model_roundtrip(world, tmp_path):
    *_, X, y, model = world
    model.save(tmp_path / "m.joblib")
    m2 = RiskModel.load(tmp_path / "m.joblib")
    assert np.allclose(m2.probability(X.tail(30)), model.probability(X.tail(30)))


def test_severity_fit():
    sev = fit_severity(data.load_events())
    assert sev.n_events == 37 and sev.n_with_hours == 29
    assert 200_000 < sev.customers_quantile(0.5) < 245_000
    assert 0.3 < sev.h_b < 0.5


def test_labour_calibration():
    la = LabourAssumptions()
    ice = event_labour(1_133_000, 182, la)
    assert ice["peak_workforce"] == pytest.approx(4780, rel=0.02)   # reported 4,800+
    chk = calibration_checks(la, fit_severity(data.load_events()))
    der = chk.set_index("event").loc["2022 derecho", "modelled_peak_workforce"]
    assert 3000 < der < 4200                                         # reported 3,200


def test_simulation_monotonic():
    sev = fit_severity(data.load_events())
    base = simulate_years(sev, SimulationSettings(years=5000))["summary"]
    more = simulate_years(sev, SimulationSettings(years=5000, events_per_year=5.0))["summary"]
    bigger = simulate_years(sev, SimulationSettings(years=5000, size_change=0.3))["summary"]
    assert base["person_hours_p90"] > base["person_hours_p50"] > 0
    assert more["person_hours_p50"] > base["person_hours_p50"]
    assert bigger["share_of_years_beyond_in_house"] > base["share_of_years_beyond_in_house"]
    again = simulate_years(sev, SimulationSettings(years=5000))["summary"]
    assert again == base  # seeded, reproducible


def test_trends(world):
    ev, wx, base, X, y, model = world
    ind = annual_indicators(wx, model.probability(X))
    tt = trend_table(ind)
    assert {"expected_events", "freezing_rain_days", "winter_rain_days"} <= set(tt["indicator"])
    assert 2026 not in ind[ind["days_of_data"] >= 365].index
    mon = monthly_profile(ev, model.tier(X))
    assert mon["major_events"].sum() == 37 and mon.loc[4, "major_events"] == 9


def test_bias_correct_identity_and_order(world):
    ev, wx, *_ = world
    recent = wx[wx["date"] >= "2026-09-01"].copy()
    same = bias_correct(recent, wx)
    assert np.allclose(same["wind_gusts_10m_max"], recent["wind_gusts_10m_max"], atol=1.5)
    hot = recent.assign(wind_gusts_10m_max=recent["wind_gusts_10m_max"] * 1.3)
    fixed = bias_correct(hot, wx)
    assert abs(fixed["wind_gusts_10m_max"].median() - recent["wind_gusts_10m_max"].median()) < 3
    # ordering preserved within each site
    for _, g in fixed.join(hot["wind_gusts_10m_max"].rename("raw")).groupby("site"):
        assert (g.sort_values("raw")["wind_gusts_10m_max"].diff().dropna() >= -1e-9).all()


def test_score_forecast(world):
    ev, wx, base, X, y, model = world
    fc = wx[wx["date"] >= "2026-09-01"].copy()
    storm = fc["date"] == "2026-12-07"
    fc.loc[storm, "wind_gusts_10m_max"] += 45
    out = score_forecast(fc, wx, model, fit_severity(ev), LabourAssumptions(), today="2026-12-02")
    assert list(out.index.strftime("%Y-%m-%d")) == [f"2026-12-0{d}" for d in range(2, 9)]
    assert out.loc["2026-12-07", "p_major_event"] > out.loc["2026-12-03", "p_major_event"]
    assert out["tier"].isin(["Normal", "Storm day", "Major-event watch"]).all()


EVENT_XML = """<?xml version="1.0"?><dataroot>
<Major_Response_Reporting><Current_Company_Name>Hydro One Networks Inc.</Current_Company_Name>
<Historical_Company_Name>Hydro One Networks Inc.</Historical_Company_Name><Event_Date>2018-05-04T00:00:00</Event_Date>
<During_the_Major_Event_Brief_Description>This event impacted approximately 620,000 customers or about 45 per cent.</During_the_Major_Event_Brief_Description>
<During_the_Major_Event_How_Many_Hours_Did_it_Take_to_Restore_Nin>after 76 hours and 10 minutes from the onset</During_the_Major_Event_How_Many_Hours_Did_it_Take_to_Restore_Nin>
<During_the_Major_Event_Assistance_Through_Third_Party_Mutual_Ass>Yes, twenty LDCs assisted</During_the_Major_Event_Assistance_Through_Third_Party_Mutual_Ass>
</Major_Response_Reporting>
<Major_Response_Reporting><Current_Company_Name>Hydro One Networks Inc.</Current_Company_Name>
<Historical_Company_Name>Hydro One Networks Inc.</Historical_Company_Name><Event_Date>2025-12-28T00:00:00</Event_Date>
<During_the_Major_Event_Main_Contributing_Event_As_Per_RRR_Sectio>Adverse Weather-Freezing rain/Ice storm</During_the_Major_Event_Main_Contributing_Event_As_Per_RRR_Sectio>
<During_the_Major_Event_Number_of_Customers_Interrupted>239000</During_the_Major_Event_Number_of_Customers_Interrupted>
<During_the_Major_Event_Assistance_Through_Third_Party_Mutual_Ass>No.</During_the_Major_Event_Assistance_Through_Third_Party_Mutual_Ass>
</Major_Response_Reporting>
<Major_Response_Reporting><Current_Company_Name>Hydro One Networks Inc.</Current_Company_Name>
<Historical_Company_Name>Peterborough Distribution Inc.</Historical_Company_Name><Event_Date>2025-12-28T00:00:00</Event_Date>
</Major_Response_Reporting></dataroot>"""


def test_parse_major_events():
    ev = data.parse_major_events(EVENT_XML)
    assert len(ev) == 2
    a, b = ev.iloc[0], ev.iloc[1]
    assert a["customers_interrupted"] == 620000 and a["hours_to_restore_90"] == 76 and a["outside_help"]
    assert b["cause"] == "ice" and b["customers_interrupted"] == 239000 and not b["outside_help"]


def test_parse_reliability():
    xml = """<dataroot><System_Reliability_Indicators><Current_Company_Name>Hydro One Networks Inc.</Current_Company_Name>
<Historical_Company_Name>Hydro One Networks Inc.</Historical_Company_Name><Year>2025</Year>
<Average_Number_of_Customers_Served>1502658</Average_Number_of_Customers_Served>
<Number_of_Customer-Hours_of_Interruptions_from_Major_Events>39081000</Number_of_Customer-Hours_of_Interruptions_from_Major_Events>
<Number_of_Customer-Hours_of_Interruptions_from_Non-Major_Events>10810</Number_of_Customer-Hours_of_Interruptions_from_Non-Major_Events>
</System_Reliability_Indicators></dataroot>"""
    rel = data.parse_reliability(xml)
    assert rel.iloc[0]["year"] == 2025 and rel.iloc[0]["major_customer_hours"] == 39081000
