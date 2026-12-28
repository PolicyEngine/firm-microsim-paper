"""Regression tests for the taper schedule (referee finding 2).

The taper is meant to eliminate the dominated region rather than move it. That
requires net revenue R(y) = y * (1 - omega * f(y)) to be non-decreasing across
the band, so that keeping an extra pound of receipts never lowers net revenue.
The wedge omega is the VAT fraction, 1/6 of receipts at the 20% rate. The
shipped design must additionally be BAND-CONFINED: zero relief above the band
top. For a marginal rate rising linearly from 0 to 100% that fixes the top at
T / (1 - 2 * omega) = £127,500. A steeper marginal rate allows a narrower band,
down to £102,000. A monotone taper leaves no dominated interval; it does not
rule out two local optima (last tests below).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from firm_microsim.dynamic.model import (
    TAPER_TOP,
    TAPER_WIDE_TOP,
    T_STAR,
    VAT_FRACTION,
    iso_cost,
    make_schedule_taper_flat,
    schedule_taper,
    schedule_taper_average,
    schedule_taper_marginal_relief,
    taper_band_top,
)


def _net_revenue(sched, y):
    y = np.asarray(y, dtype=float)
    return y * (1.0 - VAT_FRACTION * np.asarray(sched(y), dtype=float))


def test_linear_taper_top_is_one_and_a_half_thresholds():
    assert TAPER_WIDE_TOP == pytest.approx(1.5 * T_STAR)
    assert TAPER_WIDE_TOP == pytest.approx(127_500.0)


def test_shipped_taper_net_revenue_is_monotone():
    """The shipped taper must not create a dominated interval."""
    y = np.arange(T_STAR - 5_000.0, TAPER_WIDE_TOP + 25_000.0, 25.0)
    R = _net_revenue(schedule_taper, y)
    assert np.all(np.diff(R) >= -1e-6), "net revenue must be non-decreasing"


def test_shipped_taper_is_band_confined():
    """Zero relief above the band: liability equals omega * y for y > top."""
    y = np.array([TAPER_WIDE_TOP + 1.0, 200_000.0, 1_000_000.0, 1e8])
    f = schedule_taper(y)
    assert np.allclose(f, 1.0), "no relief may leak above the band top"


def test_shipped_taper_marginal_rate_bounded_by_100pct():
    """dL/dy = (y - T)/(top - T) <= 1 in band; net revenue never falls."""
    y = np.arange(T_STAR, TAPER_WIDE_TOP, 10.0)
    L = VAT_FRACTION * schedule_taper(y) * y
    marginal = np.diff(L) / np.diff(y)
    assert np.all(marginal <= 1.0 + 1e-9)
    assert np.all(marginal >= -1e-9)


def test_shipped_taper_fraction_is_continuous_and_bounded():
    """f is 0 at the threshold and continuous (no jump) at the band top."""
    assert schedule_taper(np.array([T_STAR]))[0] == 0.0
    lo = schedule_taper(np.array([TAPER_WIDE_TOP - 1.0]))[0]
    hi = schedule_taper(np.array([TAPER_WIDE_TOP + 1.0]))[0]
    assert abs(hi - lo) < 1e-4
    y = np.arange(T_STAR, TAPER_WIDE_TOP + 50_000.0, 100.0)
    f = schedule_taper(y)
    assert np.all((f >= 0.0) & (f <= 1.0))


def test_legacy_average_taper_is_non_monotone():
    """Guards the documented reason the legacy schedule was replaced."""
    y = np.arange(T_STAR, TAPER_TOP + 1.0, 50.0)
    R = _net_revenue(schedule_taper_average, y)
    assert np.min(np.diff(R)) < 0.0, "legacy average-rate taper should dip"


def test_marginal_relief_variant_is_monotone_but_leaks_above_band():
    """Guards the documented reason the marginal-relief design is not shipped:
    monotone, but every firm above the nominal band keeps permanent relief of
    omega * (top + T)/2 — its incidence is economy-wide, not band-confined."""
    y = np.arange(T_STAR - 5_000.0, TAPER_TOP + 50_000.0, 50.0)
    R = _net_revenue(schedule_taper_marginal_relief, y)
    assert np.all(np.diff(R) >= -1e-6)
    y_big = np.array([1_000_000.0])
    relief = VAT_FRACTION * (1.0 - schedule_taper_marginal_relief(y_big)) * y_big
    assert abs(relief[0] - VAT_FRACTION * (TAPER_TOP + T_STAR) / 2.0) < 1e-6


def test_flat_marginal_taper_shares_band_top_and_is_monotone():
    assert taper_band_top(0.5) == pytest.approx(TAPER_WIDE_TOP)
    assert taper_band_top(1.0) == pytest.approx(102_000.0)
    sched = make_schedule_taper_flat(0.5)
    y = np.linspace(T_STAR, sched.band_top * 1.2, 20001)
    net = _net_revenue(sched, y)
    assert np.all(np.diff(net) > 0)                       # strictly monotone
    assert sched(np.array([T_STAR]))[0] == pytest.approx(0.0)
    assert sched(np.array([sched.band_top]))[0] == pytest.approx(1.0, abs=1e-9)
    # Peak marginal rate is 50%, against 100% for the linear design.
    liab = VAT_FRACTION * sched(y) * y
    band = y <= sched.band_top
    assert np.max(np.diff(liab[band]) / np.diff(y[band])) == pytest.approx(0.5, abs=1e-6)


def test_monotone_taper_exists_on_the_reduced_rate_band():
    """A band ending at £105,000 holds a monotone taper at m = 87.5%."""
    m = VAT_FRACTION * TAPER_TOP / (TAPER_TOP - T_STAR)
    assert m == pytest.approx(0.875)
    assert taper_band_top(m) == pytest.approx(TAPER_TOP)
    sched = make_schedule_taper_flat(m)
    y = np.arange(T_STAR - 5_000.0, TAPER_TOP + 25_000.0, 25.0)
    assert np.all(np.diff(_net_revenue(sched, y)) > 0)
    # Net revenue at full liability at the band top exceeds the threshold.
    assert (1.0 - VAT_FRACTION) * TAPER_TOP == pytest.approx(87_500.0)


# Audit counterexample (issue #61, section 3) on the statutory base.
_DELTA, _E = 0.6, 0.17


def _branch_optima(n, m=0.5):
    """Interior optima of the in-band and above-top branches, with profits."""
    va = 1.0 - _DELTA
    y_in = n * (va * (1.0 - m)) ** _E
    y_out = n * (va * (1.0 - VAT_FRACTION)) ** _E
    pi_in = va * (y_in - m * (y_in - T_STAR)) - float(iso_cost(y_in, n, _E))
    pi_out = va * (1.0 - VAT_FRACTION) * y_out - float(iso_cost(y_out, n, _E))
    return y_in, y_out, pi_in, pi_out


def test_two_local_optima_straddle_the_taper_top():
    """Constant 50% taper, input share 0.6, e = 0.17: at ability £159,862 two
    equally profitable choices sit either side of the £127,500 band top, even
    though net revenue is continuous and monotone."""
    n = brentq(lambda a: _branch_optima(a)[2] - _branch_optima(a)[3], 140e3, 180e3)
    y_in, y_out, pi_in, pi_out = _branch_optima(n)
    assert (n, y_in, y_out) == pytest.approx((159_861.9, 121_596.2, 132_627.7), abs=0.1)
    assert T_STAR < y_in < taper_band_top(0.5) < y_out
    assert pi_in == pytest.approx(pi_out)
    # Both are local maxima of the full problem under the shipped schedule.
    y = np.arange(T_STAR + 25.0, 170_000.0, 25.0)
    pi = (1.0 - _DELTA) * _net_revenue(make_schedule_taper_flat(0.5), y) - iso_cost(y, n, _E)
    peaks = y[1:-1][(pi[1:-1] > pi[:-2]) & (pi[1:-1] > pi[2:])]
    assert len(peaks) == 2
    assert peaks == pytest.approx([y_in, y_out], abs=25.0)
