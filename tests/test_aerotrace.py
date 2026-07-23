"""
Unit tests for AeroTrace's physics and inverse_solver modules.

Run with:  python -m pytest tests/ -v
(or, with no pytest available:  python tests/test_aerotrace.py)
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from physics import (
    sigma_y, sigma_z, concentration_at_receptors, wind_to_math_bearing,
    world_to_plume_frame,
)
from inverse_solver import Station, solve_source, solve_source_fixed_Q


def test_sigma_monotonic_increasing():
    x = np.array([10, 100, 1000, 10000])
    sy = sigma_y(x)
    sz = sigma_z(x)
    assert np.all(np.diff(sy) > 0), "sigma_y must grow with downwind distance"
    assert np.all(np.diff(sz) > 0), "sigma_z must grow with downwind distance"


def test_concentration_zero_upwind():
    # Receptor directly upwind of the source (x_down < 0) must read zero.
    C = concentration_at_receptors(
        x_world=[-500], y_world=[0], x0=0, y0=0, Q=10, u=3,
        wind_degree=0,  # wind FROM north -> travels south (-y)
        H=20,
    )
    assert C[0] == 0.0


def test_concentration_peaks_on_centerline():
    xs = [1000, 1000, 1000]
    ys = [-50, 0, 50]
    C = concentration_at_receptors(xs, ys, x0=0, y0=0, Q=10, u=3,
                                    wind_degree=180,  # wind FROM south -> travels north (+y)... 
                                    H=20)
    # travel direction for wind_degree=180 is toward north; rotate check instead
    # simpler: use wind blowing toward +x (wind_degree=270, from west)
    xs = [1000, 1000, 1000]
    ys = [-50, 0, 50]
    C = concentration_at_receptors(xs, ys, x0=0, y0=0, Q=10, u=3,
                                    wind_degree=270, H=20)
    assert C[1] > C[0] and C[1] > C[2], "peak concentration should be on the plume centerline"


def test_wind_bearing_roundtrip():
    # wind FROM north (0 deg) should travel toward south: math angle 270 deg (i.e. -y)
    theta = wind_to_math_bearing(0)
    dx, dy = np.cos(theta), np.sin(theta)
    assert dy < -0.9 and abs(dx) < 0.2


def test_inverse_recovers_synthetic_source():
    # A Gaussian plume's footprint is narrow (sigma_y ~ a few % of x), so
    # stations must be placed within a few sigma_y of the centerline at
    # each downwind distance, or their concentration reading underflows to
    # ~0 and carries no signal for the fit -- a property of the physics,
    # not the solver. This mirrors how a real monitoring network would be
    # sited: spread along downwind distance, hugging the plume envelope.
    rng = np.random.default_rng(7)
    true_x0, true_y0, true_Q = 900.0, 400.0, 12.0
    u, wind_degree, H = 4.0, 200.0, 20.0

    travel_deg = (90 - ((wind_degree + 180) % 360)) % 360
    theta = np.radians(travel_deg)

    n = 10
    downwind = rng.uniform(200, 2000, n)
    sy = sigma_y(downwind)
    crosswind = rng.uniform(-1.2, 1.2, n) * sy
    xs = true_x0 + downwind * np.cos(theta) - crosswind * np.sin(theta)
    ys = true_y0 + downwind * np.sin(theta) + crosswind * np.cos(theta)
    

    C_true = concentration_at_receptors(xs, ys, true_x0, true_y0, true_Q, u, wind_degree, H)
    stations = [Station(f"S{i}", xs[i], ys[i], C_true[i]) for i in range(10)]

    res = solve_source(stations, u=u, wind_degree=wind_degree, H=H)
    assert res.success
    assert abs(res.x0 - true_x0) < 5.0
    assert abs(res.y0 - true_y0) < 5.0
    assert abs(res.Q0 - true_Q) / true_Q < 0.02


def test_inverse_requires_min_stations():
    stations = [Station("A", 0, 0, 1e-6), Station("B", 100, 100, 1e-6)]
    try:
        solve_source(stations, u=3, wind_degree=0, H=20)
        assert False, "expected ValueError for < 3 stations"
    except ValueError:
        pass


def test_fixed_q_underdetermined_flag():
    stations = [Station("A", 200, 0, 1e-7), Station("B", 400, 100, 2e-7)]
    res = solve_source_fixed_Q(stations, u=3, wind_degree=270, Q_fixed=10, H=20)
    assert res.underdetermined is True
    assert res.fixed_Q == 10


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS: {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL: {t.__name__} -> {e}")
    print(f"\n{len(tests)-failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
