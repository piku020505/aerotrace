"""
geo.py
======
Geographic / GIS-facing visualization helpers for AeroTrace.

Everything here is presentation logic built on top of the existing
physics/inverse engine — no new modeling assumptions are introduced.
Uses Plotly's Mapbox traces with the free "open-street-map" base style,
so no API key / token is required to run this.

Contents
--------
- confidence_ellipse_xy   : 95% (or arbitrary) confidence ellipse for the
  (x0, y0) block of the inverse solver's covariance matrix, in local
  metres. Uses the chi-square quantile for 2 degrees of freedom, which is
  the statistically correct scaling for a joint 2-parameter region (NOT
  simply the 1.96*sigma per-axis rule, which under-covers in 2D).
- plume_latlon_grid       : samples the Gaussian plume concentration field
  and reprojects it to (lat, lon) for a Mapbox density/heat layer.
- geo_dashboard_figure    : assembles stations, source, recovered source,
  confidence ellipse and plume heat layer onto a single Mapbox figure.
"""

from __future__ import annotations
import numpy as np
import plotly.graph_objects as go
from scipy.stats import chi2

from physics import plume_grid


def confidence_ellipse_xy(x0, y0, cov, confidence=0.95, n_points=100):
    """95% confidence ellipse for a 2-parameter (x0, y0) fit.

    cov : full covariance matrix from the solver (>=2x2); only the
        top-left (x0, y0) block is used. Returns None if cov is
        unavailable or not positive semi-definite (solver near a
        singularity), so the caller can skip drawing it.
    """
    if cov is None:
        return None
    try:
        cov_xy = np.asarray(cov)[:2, :2]
        eigvals, eigvecs = np.linalg.eigh(cov_xy)
        if np.any(eigvals <= 0):
            return None
        # Chi-square quantile, 2 DOF -- correct joint scaling for an
        # elliptical confidence *region* (not a per-axis z-score).
        scale = np.sqrt(chi2.ppf(confidence, df=2))
        t = np.linspace(0, 2 * np.pi, n_points)
        circle = np.stack([np.cos(t), np.sin(t)])  # 2 x n
        ellipse = eigvecs @ (np.sqrt(eigvals)[:, None] * scale * circle)
        return x0 + ellipse[0], y0 + ellipse[1]
    except Exception:
        return None


def plume_latlon_grid(x0, y0, Q, u, wind_degree, H, lat0, lon0,
                       local_xy_to_latlon, extent_m=4000, n=70,
                       floor_frac=0.02):
    """Sample the plume field and return (lat, lon, C) flattened arrays
    suitable for a Mapbox density layer, dropping near-zero cells (below
    floor_frac of the field max) to keep the point count small.
    """
    X, Y, C = plume_grid(x0, y0, Q, u, wind_degree, H, extent_m=extent_m, n=n)
    cmax = C.max() if C.max() > 0 else 1.0
    mask = C > (floor_frac * cmax)
    lat, lon = local_xy_to_latlon(X[mask], Y[mask], lat0, lon0)
    return lat, lon, C[mask]


def geo_dashboard_figure(lat0, lon0, local_xy_to_latlon, x0, y0, Q, u,
                          wind_degree, H, stations_latlon=None,
                          recovered=None, cov=None, extent_m=4000,
                          zoom=11, title="Plume — geographic view"):
    """stations_latlon : list of (name, lat, lon) tuples.
    recovered : (x0, y0) in local metres, or None.
    """
    fig = go.Figure()

    plat, plon, pc = plume_latlon_grid(x0, y0, Q, u, wind_degree, H,
                                        lat0, lon0, local_xy_to_latlon,
                                        extent_m=extent_m)
    if len(plat):
        fig.add_trace(go.Densitymapbox(
            lat=plat, lon=plon, z=pc, radius=14,
            colorscale="Turbo", opacity=0.55,
            colorbar=dict(title="g/m³"),
            name="Plume / heatmap",
        ))

    if stations_latlon:
        fig.add_trace(go.Scattermapbox(
            lat=[s[1] for s in stations_latlon],
            lon=[s[2] for s in stations_latlon],
            mode="markers+text",
            text=[s[0] for s in stations_latlon],
            textposition="top right",
            marker=dict(size=11, color="cyan"),
            name="Monitoring stations",
        ))

    src_lat, src_lon = local_xy_to_latlon(x0, y0, lat0, lon0)
    fig.add_trace(go.Scattermapbox(
        lat=[src_lat], lon=[src_lon], mode="markers+text",
        text=["Source"], textposition="bottom right",
        marker=dict(size=15, symbol="star", color="white"),
        name="Source",
    ))

    if recovered is not None:
        rec_lat, rec_lon = local_xy_to_latlon(recovered[0], recovered[1], lat0, lon0)
        fig.add_trace(go.Scattermapbox(
            lat=[rec_lat], lon=[rec_lon], mode="markers+text",
            text=["Recovered"], textposition="bottom right",
            marker=dict(size=14, color="red"),
            name="Recovered source",
        ))

        ell = confidence_ellipse_xy(recovered[0], recovered[1], cov)
        if ell is not None:
            ex, ey = ell
            elat, elon = local_xy_to_latlon(ex, ey, lat0, lon0)
            fig.add_trace(go.Scattermapbox(
                lat=elat, lon=elon, mode="lines",
                line=dict(color="yellow", width=2),
                name="95% confidence region",
            ))

    fig.update_layout(
        mapbox=dict(style="open-street-map", center=dict(lat=lat0, lon=lon0), zoom=zoom),
        height=600,
        margin=dict(l=0, r=0, t=40, b=0),
        title=title,
        legend=dict(orientation="h", y=-0.02),
    )
    return fig


def pollutant_timeline_figure(df, city, pollutant, list_city_dates_fn):
    """Animated Mapbox scatter of a real pollutant reading across every
    date available for a city — an actual time slider driven by real
    dataset timestamps (not a simulated animation).
    """
    summary = list_city_dates_fn(df)
    dates = sorted(summary[summary["city"] == city]["Date"].dt.strftime("%Y-%m-%d").unique())
    sub = df[(df["city"] == city) & df[pollutant].notna()].copy()
    sub["Date_str"] = sub["Date"].dt.strftime("%Y-%m-%d")
    sub = sub[sub["Date_str"].isin(dates)]

    if sub.empty:
        return None

    cmax = sub[pollutant].max()
    fig = go.Figure(
        go.Scattermapbox(
            lat=sub[sub["Date_str"] == dates[0]]["latitude"],
            lon=sub[sub["Date_str"] == dates[0]]["longitude"],
            mode="markers",
            marker=dict(
                size=18,
                color=sub[sub["Date_str"] == dates[0]][pollutant],
                colorscale="Turbo", cmin=0, cmax=cmax,
                colorbar=dict(title=f"{pollutant} (µg/m³)"),
            ),
            text=sub[sub["Date_str"] == dates[0]]["station"],
        )
    )

    frames = []
    for d in dates:
        rows = sub[sub["Date_str"] == d]
        frames.append(go.Frame(
            data=[go.Scattermapbox(
                lat=rows["latitude"], lon=rows["longitude"], mode="markers",
                marker=dict(size=18, color=rows[pollutant], colorscale="Turbo",
                            cmin=0, cmax=cmax),
                text=rows["station"],
            )],
            name=d,
        ))
    fig.frames = frames

    fig.update_layout(
        mapbox=dict(style="open-street-map",
                     center=dict(lat=sub["latitude"].mean(), lon=sub["longitude"].mean()),
                     zoom=10),
        height=560,
        margin=dict(l=0, r=0, t=40, b=0),
        title=f"{pollutant.upper()} across reporting dates — {city}",
        updatemenus=[dict(
            type="buttons", showactive=False,
            buttons=[dict(label="▶ Play", method="animate",
                           args=[None, dict(frame=dict(duration=800, redraw=True),
                                             fromcurrent=True)]),
                     dict(label="⏸ Pause", method="animate",
                           args=[[None], dict(frame=dict(duration=0, redraw=False),
                                               mode="immediate")])],
        )],
        sliders=[dict(
            steps=[dict(method="animate", args=[[d], dict(mode="immediate",
                                                            frame=dict(duration=0, redraw=True))],
                        label=d) for d in dates],
            currentvalue=dict(prefix="Date: "),
        )],
    )
    return fig
