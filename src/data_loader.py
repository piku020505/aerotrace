"""
data_loader.py
===============
Ingests the AQUI (Air Quality/Weather Union of India) station dataset and
converts it into the local Cartesian, SI-unit form the physics/inverse
modules need.

Unit assumptions (documented, not silently applied)
-----------------------------------------------------
- `so2`, `no2`, `pm10`, `pm25` are treated as micrograms per cubic metre
  (ug/m3), the standard CPCB/WHO reporting unit for these species.
- `co` is treated as reported in the source feed's native units, which for
  this endpoint are ug/m3-scaled CO index points (NOT ppm); it is kept only
  for display, and is not fed into the physics engine's SO2-centric demo
  pathway without the user explicitly selecting it.
- `wind_kph` -> m/s via / 3.6.
- Concentrations are converted to g/m3 for the physics engine (physics.py
  works in g/m3 to match the Q in g/s convention from the project brief):
  g/m3 = (ug/m3) * 1e-6.
- Station latitude/longitude are projected to a local East-North Cartesian
  plane (metres) with an equirectangular approximation centered on the
  centroid of stations being analyzed together. This is accurate to well
  under 1% error at the <100 km scales relevant to a single city's plume
  network, and avoids pulling in a heavier geodesy dependency.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6_371_000.0
UGM3_TO_GM3 = 1e-6

POLLUTANT_COLUMNS = ["so2", "no2", "pm10", "pm25", "co", "o3"]


def load_raw(path: str) -> pd.DataFrame:
    """Load the AQUI Index workbook (sheet 'aqui') into a DataFrame."""
    df = pd.read_excel(path, sheet_name="aqui")
    df["Date"] = pd.to_datetime(df["Date"])
    df["updated_at"] = pd.to_datetime(df["updated_at"])
    return df


def project_local_xy(lat, lon, lat0, lon0):
    """Equirectangular projection: (lat, lon) in degrees -> local (x, y)
    metres, with +x = East and +y = North, centered at (lat0, lon0).
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    lat0_rad = np.radians(lat0)
    x = np.radians(lon - lon0) * np.cos(lat0_rad) * EARTH_RADIUS_M
    y = np.radians(lat - lat0) * EARTH_RADIUS_M
    return x, y


def local_xy_to_latlon(x, y, lat0, lon0):
    """Inverse of project_local_xy: local metres -> (lat, lon) degrees."""
    lat0_rad = np.radians(lat0)
    lon = lon0 + np.degrees(np.asarray(x) / (EARTH_RADIUS_M * np.cos(lat0_rad)))
    lat = lat0 + np.degrees(np.asarray(y) / EARTH_RADIUS_M)
    return lat, lon


@dataclass
class CityTimestamp:
    city: str
    date: pd.Timestamp
    n_stations: int
    rows: pd.DataFrame


def list_city_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize station coverage per (city, Date), sorted by station count
    descending so the richest -- and most identifiable -- networks surface
    first in the UI.
    """
    g = (
        df.groupby(["city", "Date"])
        .agg(n_stations=("station", "nunique"), state=("state", "first"))
        .reset_index()
        .sort_values(["n_stations", "city", "Date"], ascending=[False, True, True])
    )
    return g


def get_city_date_rows(df: pd.DataFrame, city: str, date) -> pd.DataFrame:
    date = pd.Timestamp(date)
    rows = df[(df["city"] == city) & (df["Date"] == date)].drop_duplicates(
        subset=["station"]
    )
    return rows.reset_index(drop=True)


def rows_to_local_frame(rows: pd.DataFrame):
    """Project a set of station rows (same city/date) into a local metric
    frame centered on their centroid.

    Returns
    -------
    rows_with_xy : DataFrame copy with added 'x_m', 'y_m' columns.
    (lat0, lon0) : the projection origin used (station centroid).
    """
    lat0 = rows["latitude"].mean()
    lon0 = rows["longitude"].mean()
    x, y = project_local_xy(rows["latitude"], rows["longitude"], lat0, lon0)
    out = rows.copy()
    out["x_m"] = x
    out["y_m"] = y
    return out, (lat0, lon0)


def representative_weather(rows: pd.DataFrame) -> dict:
    """Aggregate a single representative wind/atmosphere state for a
    city/date group. Real facilities emit continuously while stations are
    polled at slightly different timestamps, so we average the reported
    weather across stations in the group rather than trusting one reading.
    """
    wind_kph = rows["wind_kph"].mean()
    wind_degree_sin = np.sin(np.radians(rows["wind_degree"])).mean()
    wind_degree_cos = np.cos(np.radians(rows["wind_degree"])).mean()
    wind_degree = (np.degrees(np.arctan2(wind_degree_sin, wind_degree_cos))) % 360
    return {
        "wind_kph": float(wind_kph),
        "wind_mps": float(wind_kph / 3.6),
        "wind_degree": float(wind_degree),
        "temp_c": float(rows["temp_c"].mean()),
        "pressure_mb": float(rows["pressure_mb"].mean()),
        "humidity": float(rows["humidity"].mean()) if "humidity" in rows else None,
    }


def pollutant_to_gm3(rows: pd.DataFrame, pollutant: str) -> pd.Series:
    """Convert a pollutant column (ug/m3 convention) to g/m3 for the
    physics engine. Missing readings are left as NaN (caller must drop).
    """
    if pollutant not in rows.columns:
        raise KeyError(f"Unknown pollutant column: {pollutant}")
    return rows[pollutant] * UGM3_TO_GM3
