"""Statutory base: the wedge on receipts is the VAT fraction, 1/6 at 20%.

VATA 1994 s.19(2) sets the value of a supply as the amount which, with the VAT
added, equals the price paid. Analytic checks only; no population is loaded.
"""

from __future__ import annotations

import numpy as np
import pytest

from firm_microsim.dynamic.model import (
    TAPER_TOP,
    TAU_MAX,
    T_STAR,
    VAT_FRACTION,
    dominated_region_width,
    forward_solve_iso,
    make_schedule_raise,
    make_schedule_reduced_rate,
    marginal_buncher_iso,
    net_vat_worked_example,
)
from firm_microsim.notch.model import NotchModel, vat_fraction


def test_vat_fraction_is_one_sixth() -> None:
    assert VAT_FRACTION == pytest.approx(1.0 / 6.0)
    assert vat_fraction(0.05) == pytest.approx(1.0 / 21.0)


def test_receipts_and_vat_exclusive_liabilities_agree() -> None:
    """omega (p - X) at customer prices equals tau (z - x) excluding VAT."""
    p, spend = 120_000.0, 72_000.0
    z, x = p / (1 + TAU_MAX), spend / (1 + TAU_MAX)
    assert VAT_FRACTION * (p - spend) == pytest.approx(TAU_MAX * (z - x))


def test_dominated_width_is_tau_times_threshold() -> None:
    assert dominated_region_width(85_000.0) == pytest.approx(17_000.0)
    assert dominated_region_width(100_000.0) == pytest.approx(20_000.0)
    # The upper edge is where registered net revenue recovers the threshold.
    assert (1 - VAT_FRACTION) * (T_STAR + 17_000.0) == pytest.approx(T_STAR)


def test_notch_model_uses_the_same_wedge() -> None:
    m = NotchModel.__new__(NotchModel)
    m.t_star, m.tau, m.wedge = 85.0, TAU_MAX, vat_fraction(TAU_MAX)
    assert m.dominated_region_width_kw() == pytest.approx(17.0)
    for e in (0.05, 0.17, 0.32):
        assert m.marginal_buncher(e)[0] * 1000 == pytest.approx(
            marginal_buncher_iso(e)[0], abs=1.0)


@pytest.mark.parametrize(
    ("e", "delta", "n_h"),
    [
        (0.05, 0.0, 108_038), (0.17, 0.0, 120_839), (0.32, 0.0, 134_478),
        (0.05, 0.4, 110_833), (0.17, 0.4, 131_801), (0.32, 0.4, 158_360),
        (0.05, 0.6, 113_103), (0.17, 0.6, 141_207), (0.32, 0.6, 180_299),
    ],
)
def test_marginal_buncher_grid(e, delta, n_h) -> None:
    assert marginal_buncher_iso(e, delta=delta)[0] == pytest.approx(n_h, abs=1.0)


def test_response_factors() -> None:
    """Released firms scale by 1.2^e; 10% and 15% band firms by 1.1^e, 1.05^e."""
    e = 0.17
    y = 86_000.0
    assert forward_solve_iso(y, e, make_schedule_raise(100_000.0)) == pytest.approx(y * 1.2**e)
    assert forward_solve_iso(y, e, make_schedule_reduced_rate(0.10)) == pytest.approx(y * 1.1**e)
    assert forward_solve_iso(y, e, make_schedule_reduced_rate(0.15)) == pytest.approx(y * 1.05**e)


@pytest.mark.parametrize(
    ("phi", "primary", "secondary"),
    [(0.75, 12_142.86, 5_250.0), (0.5, 7_727.27, 10_500.0)],
)
def test_reduced_rate_band_splits_the_dominated_region(phi, primary, secondary) -> None:
    w = VAT_FRACTION
    assert dominated_region_width(T_STAR, wedge=phi * w) == pytest.approx(primary, abs=0.01)
    # Above the band top: (1 - w)(T1 + a) = (1 - phi w) T1.
    a = TAPER_TOP * w * (1 - phi) / (1 - w)
    assert a == pytest.approx(secondary)
    assert (1 - w) * (TAPER_TOP + a) == pytest.approx((1 - phi * w) * TAPER_TOP)


def test_reduced_rate_is_a_relief_on_net_vat() -> None:
    """Issue #61 section 1: sales £100,000, inputs £60,000, both excluding VAT."""
    ex = net_vat_worked_example()
    assert ex["baseline"] == pytest.approx(8_000.0)
    assert ex["relief"] == pytest.approx(4_000.0)
    assert ex["invoice_rate"] == pytest.approx(-2_000.0)
    # The costed schedule applies the same fraction to net VAT.
    f = make_schedule_reduced_rate(0.10)(np.array([100_000.0]))[0]
    assert f * ex["baseline"] == pytest.approx(ex["relief"])
