"""Settings for the storm-to-workforce model.

Everything a planner might want to change lives here: weather points, data
sources, model choices and labour assumptions. Each labour assumption says
where its default comes from.
"""
from dataclasses import dataclass, field

# Six weather points spread across Hydro One's distribution territory.
SITES = {
    "Perth": (44.90, -76.25),
    "Peterborough": (44.30, -78.32),
    "Orillia": (44.61, -79.42),
    "OwenSound": (44.57, -80.94),
    "London": (42.98, -81.25),
    "Sudbury": (46.49, -80.99),
}

TIMEZONE = "America/Toronto"
DAILY_VARS = [
    "wind_gusts_10m_max",
    "precipitation_sum",
    "snowfall_sum",
    "temperature_2m_max",
    "temperature_2m_min",
]

# Open-Meteo endpoints. The archive is pinned to ERA5 so the 1995-present record
# comes from one model; the default "best match" blends models after about 2021,
# which understates recent wind gusts.
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_MODEL = "era5"
HISTORY_START = "1995-01-01"

# Ontario Energy Board open data (Reporting and Record-keeping Requirements).
# The OEB republishes these yearly under new paths; check oeb.ca/node/4314 and
# oeb.ca/node/3785 for the latest file if a download fails.
OEB_MAJOR_EVENTS_URL = (
    "https://www.oeb.ca/documents/opendata/rrr/2025/"
    "ED%202.1.4.2.10%20-%20Major%20Response%20Reporting.xml"
)
OEB_RELIABILITY_URL = (
    "https://www.oeb.ca/documents/opendata/rrr/2025/"
    "ED%202.1.4.2%20System%20Reliability%20Indicators.xml"
)
UTILITY_NAME = "Hydro One Networks Inc."

# Model
TRAIN_START = "2017-01-01"     # first year of event reports with dates
POSITIVE_WEIGHT = 20.0         # events are ~1% of days; upweight them in training
L2_C = 1.0                     # inverse regularisation strength
STORM_DAY_SHARE = 0.10         # top share of days called "storm days" (~37/yr)


@dataclass
class LabourAssumptions:
    """Defaults for turning an outage event into restoration labour."""

    # Person-hours = factor x customers interrupted x hours to restore 90%.
    # Calibrated to the March 2025 ice storm: 1,133,000 customers, 182 h to 90%,
    # about 4,800 Hydro One staff over ~12 days on 16-hour shifts at 60% loading.
    labour_factor: float = 0.0027
    shift_hours: float = 16.0
    utilisation: float = 0.60
    # Restoration window (days to fully restore) as a multiple of time to 90%.
    window_multiple: float = 1.6
    # In-house surge capacity: 2022 derecho team of 3,200 less ~500 from partners.
    in_house_capacity: int = 2700
    # Blended emergency labour cost per hour (assumption; base powerline
    # technician package is roughly $66/h before overtime).
    cost_per_hour: float = 95.0
    fte_hours: float = 1800.0


@dataclass
class SimulationSettings:
    events_per_year: float = 3.9   # 37 events, Jan 2017 to Jun 2026
    size_change: float = 0.0       # +0.25 = events 25% larger
    years: int = 20000
    seed: int = 20261215
    max_customers: float = 1.5e6   # cap at roughly the whole customer base
    labour: LabourAssumptions = field(default_factory=LabourAssumptions)
