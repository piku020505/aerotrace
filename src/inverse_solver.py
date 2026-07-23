"""
inverse_solver.py
==================
Source Attribution Engine for AeroTrace.

Given pollutant concentrations measured at N monitoring stations, this
module solves the non-linear least-squares inverse problem

    min_{x0,y0,Q0}  sum_i ( C_obs_i - C_model(x_i - x0, y_i - y0, Q0) )^2

using the Levenberg-Marquardt algorithm (`scipy.optimize.least_squares`,
method='lm'), recovering the unmonitored source location (x0, y0) and
emission rate Q0.

Identifiability
----------------
Three free parameters (x0, y0, Q0) require at minimum N = 3 non-collinear
stations to be well-posed; N < 3 is under-determined and, if attempted,
one parameter must be fixed (see `solve_source_fixed_Q`). More stations,
spread in azimuth around the plausible source, sharply improve conditioning
because the plume is a strongly directional (anisotropic) signal.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import least_squares

from physics import concentration_at_receptors, MIN_WIND_SPEED_MPS


@dataclass
class Station:
    name: str
    x: float  # local Easting (m)
    y: float  # local Northing (m)
    c_obs: float  # measured concentration (g/m^3)


@dataclass
class InversionResult:
    x0: float
    y0: float
    Q0: float
    success: bool
    message: str
    n_stations: int
    n_free_params: int
    residual_rmse: float
    cost: float
    covariance: np.ndarray | None = field(default=None, repr=False)
    param_std_err: tuple | None = None
    predicted: np.ndarray = field(default=None, repr=False)
    observed: np.ndarray = field(default=None, repr=False)
    station_names: list = field(default_factory=list)
    underdetermined: bool = False
    fixed_Q: float | None = None


# A Gaussian plume's concentration field spans many orders of magnitude
# between the centerline and the fringe (see sigma_y/sigma_z), so fitting
# raw g/m3 residuals lets the one or two loudest stations dominate the cost
# and starves the optimizer of gradient signal from the rest -- a classic
# ill-conditioning failure mode in plume source-term estimation. Fitting in
# log-concentration space (standard practice in the atmospheric inversion
# literature) puts every station on a comparable footing regardless of its
# distance from the plume centerline.
LOG_FLOOR = 1e-15


def _residuals(params, stations, u, wind_degree, H, z, free_Q, fixed_Q_value):
    if free_Q:
        x0, y0, Q0 = params
    else:
        x0, y0 = params
        Q0 = fixed_Q_value

    xs = np.array([s.x for s in stations])
    ys = np.array([s.y for s in stations])
    obs = np.array([s.c_obs for s in stations])

    model = concentration_at_receptors(xs, ys, x0, y0, Q0, u, wind_degree, H, z=z)
    return np.log(model + LOG_FLOOR) - np.log(obs + LOG_FLOOR)


def _initial_guess(stations, wind_degree):
    """Seed the optimizer just upwind of the concentration-weighted
    centroid of the stations, along the reported wind bearing. A good
    physically-motivated seed matters a lot for Levenberg-Marquardt on a
    non-convex, anisotropic cost surface like this one.
    """
    xs = np.array([s.x for s in stations])
    ys = np.array([s.y for s in stations])
    w = np.array([max(s.c_obs, 1e-9) for s in stations])
    cx = np.average(xs, weights=w)
    cy = np.average(ys, weights=w)

    # Wind blows FROM wind_degree; the source is expected upwind of the
    # plume, i.e. in the direction the wind is coming FROM relative to the
    # weighted receptor centroid.
    theta_from = np.radians(wind_degree)
    # unit vector pointing FROM (source side)
    ux, uy = np.sin(theta_from), np.cos(theta_from)
    offset = max(200.0, 0.25 * np.hypot(xs.std() + 1, ys.std() + 1) * 4)
    return cx + ux * offset, cy + uy * offset


def solve_source(
    stations,
    u,
    wind_degree,
    H=30.0,
    z=1.5,
    Q_bounds=(0.001, 5000.0),
    xy_bound_m=20000.0,
):
    """Full 3-parameter inversion: recover (x0, y0, Q0).

    Requires len(stations) >= 3. Uses Levenberg-Marquardt
    (scipy `method='lm'`) when unbounded convergence is safe, falling back
    to the bounded Trust Region Reflective algorithm if LM strays outside
    physically sane bounds (LM itself cannot accept bounds in scipy).

    Parameters
    ----------
    stations : list[Station]
    u : wind speed (m/s)
    wind_degree : meteorological wind direction (deg FROM)
    H : assumed effective stack/source height (m)
    z : receptor height (m)
    Q_bounds : sanity bounds (g/s) used only for the TRF fallback / final
        validity check, not fed into raw LM.
    xy_bound_m : sanity bounds (m) on source offset from the station
        centroid, used only for the TRF fallback / validity check.
    """
    if len(stations) < 3:
        raise ValueError(
            f"Full inversion needs >= 3 stations to be well-posed for "
            f"(x0, y0, Q0); got {len(stations)}. Use solve_source_fixed_Q "
            f"for 2-station networks."
        )

    x0_guess, y0_guess = _initial_guess(stations, wind_degree)
    Q_guess = 10.0
    p0 = np.array([x0_guess, y0_guess, Q_guess])

    result = least_squares(
        _residuals,
        p0,
        method="lm",
        args=(stations, u, wind_degree, H, z, True, None),
        max_nfev=5000,
    )

    x0, y0, Q0 = result.x

    # If LM wandered somewhere unphysical (negative Q, absurd distance),
    # retry with a bounded Trust-Region-Reflective solve.
    out_of_bounds = (
        Q0 <= 0
        or Q0 > Q_bounds[1] * 5
        or abs(x0 - x0_guess) > xy_bound_m
        or abs(y0 - y0_guess) > xy_bound_m
    )
    if out_of_bounds:
        lower = [x0_guess - xy_bound_m, y0_guess - xy_bound_m, Q_bounds[0]]
        upper = [x0_guess + xy_bound_m, y0_guess + xy_bound_m, Q_bounds[1]]
        result = least_squares(
            _residuals,
            p0,
            method="trf",
            bounds=(lower, upper),
            args=(stations, u, wind_degree, H, z, True, None),
            max_nfev=5000,
        )
        x0, y0, Q0 = result.x

    return _package_result(result, stations, x0, y0, Q0, free_Q=True,
                            u=u, wind_degree=wind_degree, H=H, z=z)


def solve_source_fixed_Q(stations, u, wind_degree, Q_fixed, H=30.0, z=1.5,
                          xy_bound_m=20000.0):
    """2-parameter inversion for under-determined networks (N=2 stations):
    recover (x0, y0) only, holding the emission rate Q at a fixed prior
    (e.g. a typical value for the suspected source category). Flags the
    result as `underdetermined=True` so the UI can warn the user that Q
    was assumed, not fitted.
    """
    if len(stations) < 2:
        raise ValueError("Need >= 2 stations even for the fixed-Q solve.")

    x0_guess, y0_guess = _initial_guess(stations, wind_degree)
    p0 = np.array([x0_guess, y0_guess])

    result = least_squares(
        _residuals,
        p0,
        method="lm",
        args=(stations, u, wind_degree, H, z, False, Q_fixed),
        max_nfev=5000,
    )
    x0, y0 = result.x
    r = _package_result(result, stations, x0, y0, Q_fixed, free_Q=False,
                         u=u, wind_degree=wind_degree, H=H, z=z)
    r.underdetermined = True
    r.fixed_Q = Q_fixed
    return r


def _package_result(result, stations, x0, y0, Q0, free_Q, u, wind_degree, H, z):
    log_resid = result.fun  # residuals are in log-concentration space
    rmse = float(np.sqrt(np.mean(log_resid ** 2)))  # log-space RMSE (unitless)
    n_params = 3 if free_Q else 2

    cov = None
    std_err = None
    try:
        J = result.jac
        dof = max(len(log_resid) - n_params, 1)
        s_sq = result.cost * 2.0 / dof
        JTJ = J.T @ J
        cov = np.linalg.pinv(JTJ) * s_sq
        std_err = tuple(np.sqrt(np.abs(np.diag(cov))))
    except Exception:
        pass

    xs = np.array([s.x for s in stations])
    ys = np.array([s.y for s in stations])
    obs = np.array([s.c_obs for s in stations])
    # Recompute predicted concentrations directly (physical g/m3 units) at
    # the converged parameters, rather than back-transforming the log
    # residuals, so downstream consumers (UI tables, plots) get plain
    # concentrations.
    predicted = concentration_at_receptors(xs, ys, x0, y0, Q0, u, wind_degree, H, z=z)

    return InversionResult(
        x0=float(x0),
        y0=float(y0),
        Q0=float(Q0),
        success=bool(result.success),
        message=str(result.message),
        n_stations=len(stations),
        n_free_params=n_params,
        residual_rmse=rmse,
        cost=float(result.cost),
        covariance=cov,
        param_std_err=std_err,
        predicted=predicted,
        observed=obs,
        station_names=[s.name for s in stations],
    )
