# AeroTrace — Industrial Plume Dispersion & Anomaly Forensic System

[![WHO?, with a smoke ring as the O](images/cover-2027.jpg)](https://piku020505.github.io/aerotrace/)

**Live demo:** [piku020505.github.io/aerotrace](https://piku020505.github.io/aerotrace/) lets you move a chimney, turn the wind and see if the sensors can find it. The version with real city weather is at [/previous.html](https://piku020505.github.io/aerotrace/previous.html).

**Domain:** Environmental Chemical Engineering × Spatial Data Science
**Stack:** Python, NumPy/SciPy, Streamlit, Plotly

AeroTrace is a digital twin that (1) **forward-simulates** how a gaseous
industrial release (SO₂, CO, NO₂, PM₂.₅) disperses through the atmosphere
using a 3D Gaussian plume model driven by real weather data, and (2)
**inverts** that model — given concentrations reported at several
monitoring stations, it solves a non-linear least-squares problem via
Levenberg-Marquardt to back out the unmonitored source's location `(x₀,
y₀)` and emission rate `Q`.

---

## 1. Mathematical foundations

### 1.1 Forward model — 3D Gaussian plume

For a continuous point source at height `H` (m), emitting at rate `Q`
(g/s) into a mean wind speed `u` (m/s), the steady-state ground-reflected
concentration at a receptor `(x, y, z)` in the plume-aligned frame
(`x` = downwind, `y` = crosswind) is:

```
C(x,y,z) = Q / (2π u σ_y σ_z)
           · exp( -y² / (2σ_y²) )
           · [ exp( -(z-H)² / (2σ_z²) ) + exp( -(z+H)² / (2σ_z²) ) ]
```

The second exponential term is the classic "image source" that enforces
zero pollutant flux through the ground (z = 0).

`σ_y(x)`, `σ_z(x)` are the Pasquill-Gifford dispersion coefficients for
**stability class D** (neutral atmosphere — a reasonable default for a
generic urban boundary layer absent a measured stability class):

```
σ_y(x) = 0.08 x (1 + 0.0001 x)^(-0.5)
σ_z(x) = 0.06 x (1 + 0.0015 x)^(-0.5)
```

Implemented in [`src/physics.py`](src/physics.py). Receptors upwind of the
source (`x ≤ 0`) return `C = 0` — the steady-state plume has no meaning
there.

**Wind convention.** `wind_degree` follows the meteorological convention
(the direction the wind blows **from**, clockwise from North). The plume
travels toward `wind_degree + 180°`. `physics.wind_to_math_bearing` and
`physics.world_to_plume_frame` handle the conversion into the source-
centered, downwind-aligned coordinate frame the equations above assume.

### 1.2 Inverse model — source attribution

Given `N` stations at `(xᵢ, yᵢ)` reporting `C_obs,i`, AeroTrace recovers
the unknown source by solving:

```
min_{x₀,y₀,Q₀}  Σᵢ ( log(C_model,i + ε) − log(C_obs,i + ε) )²
```

via `scipy.optimize.least_squares(method='lm')` (Levenberg-Marquardt),
falling back to bounds-constrained Trust-Region-Reflective if LM strays
into unphysical territory (negative `Q`, absurd offsets).

**Why fit in log-concentration space, not raw g/m³?** A Gaussian plume's
concentration field spans many orders of magnitude between the centerline
and the fringe. Fitting raw residuals lets the one or two loudest stations
dominate the cost function entirely and starves the optimizer of gradient
signal from the rest — a classic ill-conditioning failure mode in plume
source-term estimation. Log-space residuals (standard practice in the
atmospheric inversion literature) put every station on comparable
footing regardless of its distance from the plume centerline. This one
change took the solver from failing to converge on well-posed synthetic
problems to recovering the source to <1% error (see `tests/`).

**Identifiability.** Three free parameters need **≥ 3 non-collinear
stations**. `solve_source` enforces this. For 2-station networks,
`solve_source_fixed_Q` solves only `(x₀, y₀)` with `Q` held at a supplied
prior, and flags the result `underdetermined=True` so callers don't
mistake a constrained solve for a fully-fitted one.

---

## 2. Project structure

```
aerotrace/
├── data/
│   └── AQUI_Index.xlsx          # Station dataset (weather + AQI, India)
├── src/
│   ├── physics.py               # Gaussian plume forward model
│   ├── inverse_solver.py        # Levenberg-Marquardt source attribution
│   └── data_loader.py           # Ingestion, unit conversion, projection
├── tests/
│   └── test_aerotrace.py        # Unit tests (physics + inversion)
├── app.py                       # Streamlit dashboard (two modes)
├── requirements.txt
└── README.md
```

## 3. Running it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Run the test suite (works with or without `pytest` installed):

```bash
python -m pytest tests/ -v
# or
python tests/test_aerotrace.py
```

---

## 4. The dashboard — two modes

### Mode 1 — Plume Simulator (Real Meteorology)
Pick a city and date from the AQUI dataset; the app pulls the real
average wind speed/direction, temperature and pressure for that
city/date, and renders how a hypothetical source (you set its offset,
`Q`, and stack height) would disperse under those actual conditions.

### Mode 2 — Source Attribution Lab (Synthetic Sensor Network)
Validates the inverse solver end-to-end: you place a **known** source and
a synthetic monitoring network under the **same real wind field**, the
app adds measurement noise, and the Levenberg-Marquardt solver recovers
the source blind. You directly see recovered-vs-true error in position
and emission rate.

---

## 🖥️ Dashboard Screenshots & Visual Tour

### Mode 1 — Plume Simulator (Real Meteorology)

| Real Meteorological Metrics & Source Sliders | 3D Gaussian Plume Dispersion Heatmap |
| :---: | :---: |
| ![Mode 1 Controls](docs/screenshots/mode1_overview.png) | ![Mode 1 Plume Contour](docs/screenshots/mode1_plume_contour.png) |

> **Mode 1:** Simulates plume dispersion driven by real atmospheric data (Wind speed, Wind direction, Temperature, Pressure) and maps ground-level concentration fields ($g/m^3$).

### Mode 2 — Source Attribution Lab (Anomaly Forensics)

| Pre-Inversion Ground Truth & Sensor Setup | Post-Inversion Recovered Source & Metrics |
| :---: | :---: |
| ![Mode 2 Setup](docs/screenshots/mode2_setup_pre_inversion.png) | ![Mode 2 Solver Results](docs/screenshots/mode2_attribution_results.png) |

| Per-Station Observed vs Predicted Concentration Grid |
| :---: |
| ![Mode 2 Per Station Table](docs/screenshots/mode2_per_station_table.png) |

> **Mode 2:** Solves the inverse non-linear least-squares problem via Levenberg-Marquardt optimization to accurately back out unmonitored source locations $(x_0, y_0)$ and emission rate $Q$.


---

## 5. Important, honestly-documented data limitation

The AQUI workbook reports **every station within a city at that city's
single centroid latitude/longitude** — verified by inspecting the raw
file: all "different" station names in a city (e.g. eight distinct
station names in Ahmedabad) share one identical `(lat, lon)` pair. Real
per-station GPS coordinates are not present in this feed.

**Consequence:** the inverse solver needs receptors at genuinely distinct
`(x, y)` positions to triangulate a source; this dataset alone cannot
supply that. Mode 2 works around it transparently — real wind/pressure/
temperature come from the dataset, but the sensor network's *positions*
are placed synthetically around a known source, so the inversion has real
geometry to solve and a verifiable ground truth to check against. This is
disclosed directly in the app (see the info box in Mode 2), not hidden.

If a future data source includes true per-station GPS coordinates, Mode 2
becomes directly applicable to real anomaly forensics with no code
changes — just point `solve_source` at real station `(x, y, C_obs)`
triples instead of the synthetic ones.

## 6. Other documented assumptions

- `so2`, `no2`, `pm10`, `pm25` are treated as µg/m³ (standard CPCB/WHO
  reporting unit); converted to g/m³ (`× 1e-6`) for the physics engine,
  which works in g/s in → g/m³ out.
- `co` is retained for display only; this feed's CO column is not in ppm,
  so it isn't fed through the SO₂-style concentration pathway.
- Station coordinates are projected to a local East-North Cartesian plane
  (metres) via an equirectangular approximation centered on the analysis
  group's centroid — accurate to well under 1% error at the <100 km
  scales relevant here.
- Stability class D (neutral) is used throughout; the brief specifies
  this for a generic urban atmosphere. A future extension could select
  Pasquill-Gifford class A–F from observed cloud cover / wind speed /
  time of day.
- Minimum wind speed is floored at 0.5 m/s — the steady-state Gaussian
  plume equation is undefined at u → 0 (the plume degenerates into a
  puff, which needs a different, time-dependent model).
