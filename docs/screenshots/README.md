# AeroTrace — Complete Web Application Screenshot Suite

These are direct, actual browser screenshots rendered from the **AeroTrace Streamlit Application** (`http://localhost:8501`).

| File | Mode / Section | Description |
|------|----------------|-------------|
| `mode1_overview.png` | Mode 1 — Plume Simulator Header & Weather | City/Date selection controls, real-time meteorological metrics (Wind speed, Wind direction, Temperature, Pressure), and hypothetical source sliders. |
| `mode1_plume_contour.png` | Mode 1 — Plume Dispersion Heatmap | Interactive 3D Gaussian plume dispersion contour heatmap plotted in Plotly with Pasquill-Gifford class D parameters and monitoring station overlays. |
| `mode1_station_data_table.png` | Mode 1 — Modeled Station Concentration Table | Interactive data table comparing modeled concentration ($\mu g/m^3$) with reported $SO_2$, $NO_2$, and $PM_{2.5}$ pollutant levels at real monitoring stations. |
| `mode2_setup_pre_inversion.png` | Mode 2 — Pre-Inversion Setup & Network | Ground-truth source sliders (East/North offsets, emission rate $Q$, stack height $H$), synthetic sensor network controls (noise %, random seed), and initial pre-inversion plume map. |
| `mode2_attribution_results.png` | Mode 2 — Inverse Solver Results | Post-inversion Levenberg-Marquardt solver output: Recovered vs. true coordinates, emission rate $Q$, position error, solver convergence status, residual RMSE, and map overlay with the red 'X' recovered source marker. |
| `mode2_per_station_table.png` | Mode 2 — Per-Station Comparative Table | Expanded per-station observed vs predicted concentration comparison matrix and geographical lat/lon coordinate projection disclosures. |

All captured live via automated browser session.
