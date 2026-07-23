"""
physics.py
==========
Forward model for AeroTrace: 3D Gaussian Plume Dispersion.

Implements the steady-state Gaussian plume equation together with the
Pasquill-Gifford dispersion coefficients (neutral, class-D atmosphere,
appropriate for a generic urban/industrial boundary layer where a specific
stability class has not been measured).

All spatial quantities are in metres, concentrations in the same units as
the emission rate Q divided by m^3 (e.g. g/s in -> g/m^3 out).

References
----------
- Turner, D.B. (1994). "Workbook of Atmospheric Dispersion Estimates."
- Pasquill, F. (1961). "The estimation of the dispersion of windborne
  material." Meteorological Magazine, 90, 33-49.
"""

from __future__ import annotations
import numpy as np

# Minimum wind speed used as a numerical floor. Real Gaussian plume theory is
# undefined at u -> 0 (the plume degenerates into a puff); we clip to avoid
# division blow-ups while flagging the condition upstream in the UI.
MIN_WIND_SPEED_MPS = 0.5


def sigma_y(x: np.ndarray) -> np.ndarray:
    """Crosswind dispersion coefficient (m), Pasquill-Gifford class D.

    Parameters
    ----------
    x : downwind distance from source (m). Must be > 0 for physically
        meaningful output; values <= 0 are clipped to a small positive
        number since a receptor cannot sit upwind of the plume centerline
        in this steady-state formulation.
    """
    x = np.maximum(np.asarray(x, dtype=float), 1e-6)
    return 0.08 * x * (1.0 + 0.0001 * x) ** -0.5


def sigma_z(x: np.ndarray) -> np.ndarray:
    """Vertical dispersion coefficient (m), Pasquill-Gifford class D."""
    x = np.maximum(np.asarray(x, dtype=float), 1e-6)
    return 0.06 * x * (1.0 + 0.0015 * x) ** -0.5


def wind_to_math_bearing(wind_degree: float) -> float:
    """Convert meteorological wind DIRECTION (degrees, direction wind is
    blowing FROM, 0=N/360, clockwise) into the standard-math bearing
    (radians, CCW from +x/East) that the plume TRAVELS TOWARD.

    Meteorological convention: wind_degree is where the wind comes FROM.
    The plume travels in the opposite direction (wind_degree + 180).
    """
    travel_from_north_cw = (wind_degree + 180.0) % 360.0
    # convert compass bearing (CW from North) to math angle (CCW from East)
    math_deg = (90.0 - travel_from_north_cw) % 360.0
    return np.radians(math_deg)


def world_to_plume_frame(x_world, y_world, x0, y0, wind_degree):
    """Rotate/translate world (Easting, Northing) receptor coordinates into
    the source-centered, downwind-aligned plume frame (x = downwind,
    y = crosswind).

    Parameters
    ----------
    x_world, y_world : array-like, receptor coordinates in metres (local
        equirectangular projection, +x = East, +y = North)
    x0, y0 : source coordinates in the same frame
    wind_degree : meteorological wind direction (deg, FROM which wind blows)

    Returns
    -------
    (x_down, y_cross) : downwind and crosswind distances (m) of each
        receptor relative to the source, in the plume-aligned frame.
    """
    x_world = np.asarray(x_world, dtype=float)
    y_world = np.asarray(y_world, dtype=float)

    dx = x_world - x0
    dy = y_world - y0

    theta = wind_to_math_bearing(wind_degree)  # direction plume travels
    # Rotate the world vector into a frame where the plume travel direction
    # is the new +x axis.
    x_down = dx * np.cos(theta) + dy * np.sin(theta)
    y_cross = -dx * np.sin(theta) + dy * np.cos(theta)
    return x_down, y_cross


def gaussian_plume_concentration(
    x_down: np.ndarray,
    y_cross: np.ndarray,
    z: float,
    Q: float,
    u: float,
    H: float,
) -> np.ndarray:
    """Steady-state 3D Gaussian plume concentration C(x, y, z).

    C(x,y,z) = Q / (2*pi*u*sigma_y*sigma_z)
               * exp(-y^2 / (2*sigma_y^2))
               * [exp(-(z-H)^2/(2*sigma_z^2)) + exp(-(z+H)^2/(2*sigma_z^2))]

    The second exponential term is the "ground reflection" image source,
    which enforces the zero-flux boundary condition at the ground (z=0).

    Parameters
    ----------
    x_down : downwind distance(s) from the source (m), plume frame.
    y_cross : crosswind distance(s) from the source (m), plume frame.
    z : receptor height above ground (m). Typically 0-2 m for a ground
        monitoring station.
    Q : emission rate (g/s).
    u : wind speed at stack/plume height (m/s).
    H : effective stack (source) height (m).

    Returns
    -------
    Concentration array, same shape as x_down/y_cross, in g/m^3. Receptors
    with x_down <= 0 (upwind of the source, i.e. outside the plume in this
    steady-state model) are returned as 0.
    """
    x_down = np.asarray(x_down, dtype=float)
    y_cross = np.asarray(y_cross, dtype=float)
    u_eff = max(u, MIN_WIND_SPEED_MPS)

    sy = sigma_y(x_down)
    sz = sigma_z(x_down)

    crosswind_term = np.exp(-(y_cross ** 2) / (2.0 * sy ** 2))
    vertical_term = np.exp(-((z - H) ** 2) / (2.0 * sz ** 2)) + np.exp(
        -((z + H) ** 2) / (2.0 * sz ** 2)
    )

    C = (Q / (2.0 * np.pi * u_eff * sy * sz)) * crosswind_term * vertical_term

    # Zero out receptors upwind of the source: the steady-state plume model
    # has no physical meaning for x_down <= 0.
    C = np.where(x_down > 0, C, 0.0)
    return C


def concentration_at_receptors(
    x_world, y_world, x0, y0, Q, u, wind_degree, H, z=1.5
):
    """Convenience wrapper: given receptor world coordinates and source/
    met parameters, return modeled ground-level concentrations (g/m^3).

    This is the function the inverse solver calls repeatedly, and the one
    the Streamlit UI uses to render the plume field over a map grid.
    """
    x_down, y_cross = world_to_plume_frame(x_world, y_world, x0, y0, wind_degree)
    return gaussian_plume_concentration(x_down, y_cross, z, Q, u, H)


def plume_grid(x0, y0, Q, u, wind_degree, H, extent_m=5000, n=120, z=1.5):
    """Evaluate the plume on a regular world-frame grid for visualization.

    Returns
    -------
    X, Y, C : 2D meshgrid arrays (world Easting/Northing in metres relative
        to the source) and the concentration field (g/m^3) at height z.
    """
    coords = np.linspace(-extent_m, extent_m, n)
    X, Y = np.meshgrid(coords + x0, coords + y0)
    C = concentration_at_receptors(X, Y, x0, y0, Q, u, wind_degree, H, z=z)
    return X, Y, C
