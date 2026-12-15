"""Download and tidy the three public inputs.

* Daily weather history (ERA5 via Open-Meteo) and 7-day forecasts.
* OEB major event reports for the utility (one row per event).
* OEB annual reliability indicators (customer-hours from major events).

Downloads are cached as CSV under the data directory so later runs work
offline and the inputs can be inspected.
"""
from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from . import config

DATA_DIR = Path("data")
BUNDLED = Path(__file__).parent / "bundled"


def _get(url: str, params: dict | None = None, tries: int = 5, wait: float = 30.0):
    """GET with polite retries (Open-Meteo rate-limits large requests)."""
    last = None
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, timeout=120)
            if r.status_code == 429:
                raise RuntimeError("rate limited")
            r.raise_for_status()
            return r
        except Exception as exc:  # network blips and 429s
            last = exc
            time.sleep(wait * (attempt + 1))
    raise RuntimeError(f"Download failed after {tries} tries: {url} ({last})")


# ---------------------------------------------------------------- weather
def _daily_frame(js: dict, site: str) -> pd.DataFrame:
    d = pd.DataFrame(js["daily"])
    d["date"] = pd.to_datetime(d.pop("time"))
    d["site"] = site
    return d


def fetch_weather_history(end: str | None = None, data_dir: Path = DATA_DIR,
                          pause: float = 45.0) -> pd.DataFrame:
    """Daily ERA5 weather for every site from HISTORY_START to `end`.

    ERA5 runs about five days behind, so the default end is six days ago.
    Pauses between sites keep within Open-Meteo's free-tier limits.
    """
    end = end or (date.today() - timedelta(days=6)).isoformat()
    frames = []
    for i, (site, (lat, lon)) in enumerate(config.SITES.items()):
        if i:
            time.sleep(pause)
        r = _get(config.ARCHIVE_URL, {
            "latitude": lat, "longitude": lon,
            "start_date": config.HISTORY_START, "end_date": end,
            "daily": ",".join(config.DAILY_VARS),
            "timezone": config.TIMEZONE, "models": config.ARCHIVE_MODEL,
        })
        frames.append(_daily_frame(r.json(), site))
    wx = pd.concat(frames, ignore_index=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    wx.to_csv(data_dir / "weather_history.csv", index=False)
    return wx


def fetch_forecast(days: int = 7, past_days: int = 92) -> pd.DataFrame:
    """Daily forecast for every site, plus up to 92 past days.

    The past days overlap the ERA5 record and are used to correct the forecast
    model's wind-gust bias (see forecast.bias_correct).
    """
    frames = []
    for site, (lat, lon) in config.SITES.items():
        r = _get(config.FORECAST_URL, {
            "latitude": lat, "longitude": lon,
            "daily": ",".join(config.DAILY_VARS),
            "timezone": config.TIMEZONE,
            "forecast_days": days, "past_days": past_days,
        }, wait=5)
        frames.append(_daily_frame(r.json(), site))
    return pd.concat(frames, ignore_index=True)


def load_weather(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    path = data_dir / "weather_history.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `stormcrew fetch` first (needs internet).")
    return pd.read_csv(path, parse_dates=["date"])


# ---------------------------------------------------------------- OEB events
def _field(row: ET.Element, prefix: str) -> str:
    for child in row:
        if child.tag.startswith(prefix):
            return (child.text or "").strip()
    return ""


def _num(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _cause(text: str, desc: str) -> str:
    t = f"{text} {desc}".lower()
    if "freezing" in t or "ice" in t:
        return "ice"
    if "snow" in t:
        return "snow"
    if "wind" in t or "thunder" in t or "derecho" in t or "tornado" in t:
        return "wind"
    return "unknown"


def parse_major_events(xml_text: str, utility: str = config.UTILITY_NAME) -> pd.DataFrame:
    """One row per major event for `utility` from the OEB RRR 2.1.4.2.10 file.

    Older reports leave the numeric fields blank and give the customer count
    and restoration time in prose, so both are also read from the text.
    """
    root = ET.fromstring(xml_text.encode("utf-8") if isinstance(xml_text, str) else xml_text)
    rows = []
    for r in root:
        if _field(r, "Current_Company_Name") != utility:
            continue
        if _field(r, "Historical_Company_Name") != utility:
            continue  # skip utilities it has since acquired
        desc = _field(r, "During_the_Major_Event_Brief_Description")
        restore = _field(r, "During_the_Major_Event_How_Many_Hours")
        ci = _num(_field(r, "During_the_Major_Event_Number_of_Customers_Interrupted"))
        if not ci:
            m = re.search(r"approximately\s+([\d,]+)", desc + " " + restore)
            ci = float(m.group(1).replace(",", "")) if m else None
        m = re.search(r"(\d+)\s*hours?", restore)
        aid_text = _field(r, "During_the_Major_Event_Assistance")
        rows.append({
            "date": pd.to_datetime(_field(r, "Event_Date")[:10]),
            "cause": _cause(_field(r, "During_the_Major_Event_Main_Contributing"), desc),
            "customers_interrupted": ci,
            "hours_to_restore_90": float(m.group(1)) if m else None,
            "outside_help": bool(aid_text) and not aid_text.lower().startswith("no"),
        })
    ev = pd.DataFrame(rows)
    if ev.empty:
        return ev
    return ev.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def parse_reliability(xml_text: str, utility: str = config.UTILITY_NAME) -> pd.DataFrame:
    """Annual customer-hours of interruption, split major vs non-major events."""
    root = ET.fromstring(xml_text.encode("utf-8") if isinstance(xml_text, str) else xml_text)
    tot: dict[int, dict] = {}
    for r in root:
        if (_field(r, "Current_Company_Name") != utility
                or _field(r, "Historical_Company_Name") != utility):
            continue
        y = int(_field(r, "Year"))
        o = tot.setdefault(y, {"year": y, "customers": 0.0,
                               "major_customer_hours": 0.0, "other_customer_hours": 0.0})
        o["customers"] = max(o["customers"], _num(_field(r, "Average_Number_of_Customers_Served")) or 0)
        o["major_customer_hours"] += _num(_field(
            r, "Number_of_Customer-Hours_of_Interruptions_from_Major_Events")) or 0
        o["other_customer_hours"] += _num(_field(
            r, "Number_of_Customer-Hours_of_Interruptions_from_Non-Major_Events")) or 0
    return pd.DataFrame(sorted(tot.values(), key=lambda o: o["year"]))


def fetch_oeb(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir.mkdir(parents=True, exist_ok=True)
    ev = parse_major_events(_get(config.OEB_MAJOR_EVENTS_URL, wait=5).text)
    rel = parse_reliability(_get(config.OEB_RELIABILITY_URL, wait=5).text)
    ev.to_csv(data_dir / "major_events.csv", index=False)
    rel.to_csv(data_dir / "reliability.csv", index=False)
    return ev, rel


def load_events(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Downloaded events if present, otherwise the snapshot shipped with the package."""
    path = data_dir / "major_events.csv"
    if not path.exists():
        path = BUNDLED / "major_events.csv"
    return pd.read_csv(path, parse_dates=["date"])


def load_reliability(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    path = data_dir / "reliability.csv"
    if not path.exists():
        path = BUNDLED / "reliability.csv"
    return pd.read_csv(path)
