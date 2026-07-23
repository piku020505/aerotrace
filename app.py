"""
AeroTrace — Industrial Plume Dispersion & Anomaly Forensic System
====================================================================
Streamlit dashboard.

Two modes are exposed, both grounded in the same physics/inverse engine:

1. Plume Simulator (Real Meteorology)
   Drive the forward Gaussian plume model with real wind/pressure/
   temperature readings pulled from the AQUI station dataset for a chosen
   city and date, for a hypothetical or suspected source location.

2. Source Attribution Lab (Synthetic Sensor Network)
   Validate the inverse Levenberg-Marquardt solver end-to-end: place a
   known source, generate a synthetic monitoring network under the same
   real meteorology, add measurement noise, and recover the source.

   NOTE ON REAL-DATA TRIANGULATION: the AQUI workbook reports every
   station within a city at that city's single centroid latitude/
   longitude (verified: all "different" stations in a city share
   identical coordinates). That means the real dataset alone cannot
   supply the spatially distinct receptor network the inverse solver
   needs (min. 3 non-collinear points at different (x, y)). Mode 2
   works around this honestly by keeping the real wind/atmosphere state
   but placing the sensor network synthetically -- this is disclosed in
   the UI, not hidden.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from physics import plume_grid, concentration_at_receptors, sigma_y, wind_to_math_bearing
from inverse_solver import Station, solve_source, solve_source_fixed_Q
from data_loader import (
    load_raw,
    list_city_dates,
    get_city_date_rows,
    rows_to_local_frame,
    representative_weather,
    pollutant_to_gm3,
    local_xy_to_latlon,
)

st.set_page_config(page_title="AeroTrace", layout="wide", page_icon="🏭")

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "AQUI_Index.xlsx")


@st.cache_data
def _load_data():
    return load_raw(DATA_PATH)


def plume_figure(x0, y0, Q, u, wind_degree, H, stations=None, recovered=None,
                  extent_m=4000, title="Plume concentration field (g/m³, z=1.5m)"):
    X, Y, C = plume_grid(x0, y0, Q, u, wind_degree, H, extent_m=extent_m, n=140)
    fig = go.Figure()
    fig.add_trace(
        go.Contour(
            x=X[0, :],
            y=Y[:, 0],
            z=C,
            colorscale="Turbo",
            contours=dict(coloring="heatmap"),
            colorbar=dict(title="g/m³"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[x0], y=[y0], mode="markers+text", text=["Source"],
            textposition="top center",
            marker=dict(symbol="star", size=16, color="white",
                        line=dict(color="black", width=1)),
            name="Source",
        )
    )
    if stations is not None:
        fig.add_trace(
            go.Scatter(
                x=[s.x for s in stations], y=[s.y for s in stations],
                mode="markers+text",
                text=[s.name.split(",")[0] for s in stations],
                textposition="bottom center",
                marker=dict(symbol="circle", size=10, color="cyan",
                            line=dict(color="black", width=1)),
                name="Monitoring stations",
            )
        )
    if recovered is not None:
        fig.add_trace(
            go.Scatter(
                x=[recovered[0]], y=[recovered[1]], mode="markers+text",
                text=["Recovered"], textposition="top center",
                marker=dict(symbol="x", size=16, color="red"),
                name="Recovered source",
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title="Easting from reference (m)",
        yaxis_title="Northing from reference (m)",
        height=560,
        yaxis=dict(scaleanchor="x", scaleratio=1),
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


def sidebar_mode():
    st.sidebar.title("🏭 AeroTrace")
    st.sidebar.caption("Industrial Plume Dispersion & Anomaly Forensic System")
    mode = st.sidebar.radio(
        "Mode",
        ["Plume Simulator (Real Meteorology)",
         "Source Attribution Lab (Synthetic Network)"],
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Forward model:** 3D Gaussian plume, Pasquill-Gifford class D.\n\n"
        "**Inverse solver:** Levenberg-Marquardt non-linear least squares "
        "(`scipy.optimize.least_squares`, `method='lm'`)."
    )
    return mode


def mode_forward(df):
    st.header("Plume Simulator — driven by real station meteorology")
    st.caption(
        "Wind speed, wind direction, temperature and pressure are pulled from "
        "the AQUI dataset for the city/date you pick. Source location, "
        "emission rate, and stack height are hypothetical — set them to "
        "explore how a suspected leak would disperse under that day's real "
        "wind field."
    )

    summary = list_city_dates(df)
    cities = sorted(summary["city"].unique())
    c1, c2 = st.columns(2)
    city = c1.selectbox("City", cities, index=cities.index("Kolkata") if "Kolkata" in cities else 0)
    city_dates = summary[summary["city"] == city]["Date"].dt.strftime("%Y-%m-%d").tolist()
    date = c2.selectbox("Date", city_dates)

    rows = get_city_date_rows(df, city, date)
    if rows.empty:
        st.warning("No rows for that city/date.")
        return
    rows_xy, origin = rows_to_local_frame(rows)
    wx = representative_weather(rows_xy)

    st.subheader("Meteorology used")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Wind speed", f"{wx['wind_mps']:.1f} m/s", f"{wx['wind_kph']:.1f} kph")
    m2.metric("Wind FROM", f"{wx['wind_degree']:.0f}°")
    m3.metric("Temp", f"{wx['temp_c']:.1f} °C")
    m4.metric("Pressure", f"{wx['pressure_mb']:.0f} mb")

    st.subheader("Hypothetical source")
    s1, s2, s3, s4 = st.columns(4)
    off_x = s1.slider("Source offset East (m)", -3000, 3000, 0, step=50)
    off_y = s2.slider("Source offset North (m)", -3000, 3000, 0, step=50)
    Q = s3.slider("Emission rate Q (g/s)", 0.1, 200.0, 20.0, step=0.1)
    H = s4.slider("Stack height H (m)", 2.0, 150.0, 30.0, step=1.0)

    stations = [
        Station(r.station, r.x_m, r.y_m, np.nan) for r in rows_xy.itertuples()
    ]

    fig = plume_figure(off_x, off_y, Q, wx["wind_mps"], wx["wind_degree"], H,
                        stations=stations, extent_m=4000)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Modeled concentration at each real station")
    xs = rows_xy["x_m"].values
    ys = rows_xy["y_m"].values
    C_model = concentration_at_receptors(xs, ys, off_x, off_y, Q, wx["wind_mps"],
                                          wx["wind_degree"], H)
    out = pd.DataFrame({
        "station": rows_xy["station"].str.split(",").str[0],
        "modeled_C (µg/m³)": C_model * 1e6,
        "reported SO2 (µg/m³)": rows_xy.get("so2"),
        "reported NO2 (µg/m³)": rows_xy.get("no2"),
        "reported PM2.5 (µg/m³)": rows_xy.get("pm25"),
    })
    st.dataframe(out, use_container_width=True)
    st.caption(
        "Real station coordinates in this feed are reported at the city "
        "centroid (all stations in a city share one lat/lon), so 'modeled "
        "vs reported' here is illustrative of the plume shape and decay, "
        "not a spatially resolved fit. See README for details."
    )


def mode_inverse(df):
    st.header("Source Attribution Lab — recover an unknown source")
    st.caption(
        "Places a *known* synthetic source under a *real* wind field pulled "
        "from the AQUI dataset, scatters a synthetic monitoring network "
        "around it, adds measurement noise, then runs the Levenberg-"
        "Marquardt inverse solver to recover the source location and "
        "emission rate blind. This validates the inversion end-to-end; see "
        "the note at the bottom on why the sensor network is synthetic."
    )

    summary = list_city_dates(df)
    cities = sorted(summary["city"].unique())
    c1, c2 = st.columns(2)
    city = c1.selectbox("City (sets real wind/weather)", cities,
                         index=cities.index("Kolkata") if "Kolkata" in cities else 0,
                         key="inv_city")
    city_dates = summary[summary["city"] == city]["Date"].dt.strftime("%Y-%m-%d").tolist()
    date = c2.selectbox("Date", city_dates, key="inv_date")

    rows = get_city_date_rows(df, city, date)
    rows_xy, origin = rows_to_local_frame(rows)
    wx = representative_weather(rows_xy)

    st.subheader("Real meteorology for this city/date")
    m1, m2 = st.columns(2)
    m1.metric("Wind speed", f"{wx['wind_mps']:.1f} m/s")
    m2.metric("Wind FROM", f"{wx['wind_degree']:.0f}°")

    st.subheader("Ground-truth source (hidden from the solver)")
    g1, g2, g3, g4 = st.columns(4)
    true_x0 = g1.slider("True source East (m)", -2000, 2000, 800, step=25)
    true_y0 = g2.slider("True source North (m)", -2000, 2000, -300, step=25)
    true_Q = g3.slider("True Q (g/s)", 0.5, 100.0, 15.0, step=0.5)
    H = g4.slider("Stack height H (m)", 2.0, 150.0, 25.0, step=1.0)

    st.subheader("Synthetic sensor network")
    n1, n2, n3 = st.columns(3)
    n_stations = n1.slider("Number of stations", 3, 15, 6)
    noise_pct = n2.slider("Measurement noise (%)", 0, 50, 10)
    seed = n3.number_input("Random seed", 0, 9999, 42)

    # Place stations spread along downwind distance, hugging the plume's
    # crosswind envelope (a few sigma_y wide) so every reading carries real
    # signal -- a Gaussian plume's footprint is narrow, so a network
    # scattered uniformly in all directions would return near-zero at most
    # points and starve the solver of information, independent of how good
    # the optimizer is.
    rng = np.random.default_rng(int(seed))
    theta = wind_to_math_bearing(wx["wind_degree"])
    downwind = rng.uniform(200, 3000, size=n_stations)
    sy = sigma_y(downwind)
    crosswind = rng.uniform(-1.3, 1.3, size=n_stations) * sy
    xs = true_x0 + downwind * np.cos(theta) - crosswind * np.sin(theta)
    ys = true_y0 + downwind * np.sin(theta) + crosswind * np.cos(theta)

    C_true = concentration_at_receptors(xs, ys, true_x0, true_y0, true_Q,
                                         wx["wind_mps"], wx["wind_degree"], H)
    noise = rng.normal(0, (noise_pct / 100.0) * np.maximum(C_true, 1e-12), n_stations)
    C_obs = np.clip(C_true + noise, 0, None)

    stations = [Station(f"Sensor {i+1}", xs[i], ys[i], C_obs[i])
                for i in range(n_stations)]

    run = st.button("Run source attribution", type="primary")

    if run:
        try:
            res = solve_source(stations, u=wx["wind_mps"], wind_degree=wx["wind_degree"], H=H)
        except ValueError as e:
            st.error(str(e))
            return

        err_dist = np.hypot(res.x0 - true_x0, res.y0 - true_y0)
        err_Q_pct = 100 * abs(res.Q0 - true_Q) / true_Q

        st.subheader("Recovered vs. true source")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Recovered X (m)", f"{res.x0:.0f}", f"{res.x0-true_x0:+.0f} vs true")
        r2.metric("Recovered Y (m)", f"{res.y0:.0f}", f"{res.y0-true_y0:+.0f} vs true")
        r3.metric("Recovered Q (g/s)", f"{res.Q0:.2f}", f"{err_Q_pct:.1f}% error")
        r4.metric("Position error", f"{err_dist:.0f} m")

        status = "✅ converged" if res.success else "⚠️ did not fully converge"
        st.write(f"**Solver status:** {status} — {res.message}")
        st.write(f"**Residual RMSE:** {res.residual_rmse:.3e} g/m³ across {res.n_stations} stations")

        fig = plume_figure(true_x0, true_y0, true_Q, wx["wind_mps"], wx["wind_degree"], H,
                            stations=stations, recovered=(res.x0, res.y0), extent_m=4000,
                            title="Ground truth plume, sensor network, and recovered source")
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Per-station observed vs. modeled-at-recovered-source"):
            comp = pd.DataFrame({
                "station": res.station_names,
                "observed (g/m³)": res.observed,
                "predicted (g/m³)": res.predicted,
            })
            st.dataframe(comp, use_container_width=True)

        lat0, lon0 = origin
        rec_lat, rec_lon = local_xy_to_latlon(res.x0, res.y0, lat0, lon0)
        true_lat, true_lon = local_xy_to_latlon(true_x0, true_y0, lat0, lon0)
        st.caption(
            f"Projected back to geography (origin = {city} station centroid "
            f"{lat0:.4f}, {lon0:.4f}): true source ≈ ({true_lat:.4f}, "
            f"{true_lon:.4f}), recovered source ≈ ({rec_lat:.4f}, {rec_lon:.4f})."
        )
    else:
        fig = plume_figure(true_x0, true_y0, true_Q, wx["wind_mps"], wx["wind_degree"], H,
                            stations=stations, extent_m=4000,
                            title="Ground-truth plume and sensor network (before inversion)")
        st.plotly_chart(fig, use_container_width=True)

    st.info(
        "**Why is the sensor network synthetic?** The AQUI workbook reports "
        "every station in a city at that city's single centroid latitude/"
        "longitude — i.e. 'different' stations in the same city share "
        "identical coordinates. The inverse solver needs receptors at "
        "genuinely distinct (x, y) positions to triangulate a source, so "
        "this lab keeps the real wind/pressure/temperature for the chosen "
        "city and date, but places the monitoring network synthetically "
        "around a known source to demonstrate and validate the recovery."
    )


def main():
    df = _load_data()
    mode = sidebar_mode()
    if mode.startswith("Plume Simulator"):
        mode_forward(df)
    else:
        mode_inverse(df)


if __name__ == "__main__":
    main()
