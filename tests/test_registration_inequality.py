"""Registration follows the statute: liable once turnover has EXCEEDED the
threshold (VATA 1994 Sch. 1 para 1(1)); a registered firm may leave once it no
longer exceeds the deregistration threshold (para 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from firm_microsim.dynamic.model import (
    TAPER_TOP,
    T_STAR,
    forward_solve_iso_batch,
    make_schedule_raise,
    make_schedule_reduced_rate,
    recover_ability,
    schedule_notch,
    schedule_taper,
)
from firm_microsim.static.model import StaticVATModel

EDGE = np.array([T_STAR - 1.0, T_STAR, T_STAR + 1.0])


def test_firm_at_exactly_the_threshold_is_unregistered() -> None:
    assert list(schedule_notch(EDGE)) == [0.0, 0.0, 1.0]
    assert list(make_schedule_raise(100_000.0)(np.array([100_000.0, 100_001.0]))) == [0.0, 1.0]
    band = make_schedule_reduced_rate(0.10)
    assert list(band(np.array([T_STAR, T_STAR + 1.0, TAPER_TOP, TAPER_TOP + 1.0]))) == [
        0.0, 0.5, 0.5, 1.0]
    assert schedule_taper(np.array([T_STAR]))[0] == 0.0
    ability = recover_ability(EDGE, 0.17)
    assert ability[1] == T_STAR and ability[2] > T_STAR + 1.0


def test_response_stays_inside_the_half_open_region() -> None:
    band = make_schedule_reduced_rate(0.10)
    y = np.array([T_STAR, T_STAR + 1.0, 104_900.0, TAPER_TOP, 120_000.0])
    out = forward_solve_iso_batch(None, 0.32, band, 0.0, y_obs=y)
    assert out[0] == T_STAR                       # unregistered in both regimes
    assert T_STAR + 1.0 < out[1] < TAPER_TOP
    assert out[2] == out[3] == TAPER_TOP          # clipped at the inclusive top
    assert out[4] == 120_000.0


def _static(turnover_k, registered) -> StaticVATModel:
    m = StaticVATModel.__new__(StaticVATModel)
    m.vintage, m.data_threshold = "2023-24", 85_000.0
    t, reg = pd.Series(turnover_k), pd.Series(registered)
    m.firms = pd.DataFrame({
        "annual_turnover_k": t, "vat_liability_k": 0.08 * t, "weight": 10_000.0,
        "vat_scope": True, "vat_registered": reg,
        "voluntary": reg & (t <= 85.0), "mandatory": reg & (t > 85.0),
    })
    return m


def test_static_registration_and_deregistration_edges() -> None:
    m = _static([85.0, 88.0, 88.001, 90.0, 90.001], [False, True, True, True, True])
    df = m._aged(1.0)
    assert list(m._registered(df, 85_000.0)) == [False, True, True, True, True]
    # Raise to £90k: at or below the £88k deregistration threshold a firm may leave.
    assert list(m._registered(df, 90_000.0)) == [False, False, True, True, True]
    # Without the gap only turnover above £90k keeps a firm in.
    assert list(m._registered(df, 90_000.0, gap=0.0)) == [False, False, False, False, True]


def _population() -> StaticVATModel:
    # One firm each: never registered, voluntary, mandatory, at several turnovers.
    return _static(
        [72.0, 80.0, 84.0, 86.0, 86.5, 91.0, 110.0],
        [False, False, True, False, True, True, True],
    )


def test_switch_drops_only_firms_not_registered_at_the_data_year() -> None:
    m = _population()
    on = m.anchor_reform()["policyengine_impact_m"]
    df_years = m.anchor_reform(unregistered_below_in_scope=False)["policyengine_impact_m"]
    for i, fy in enumerate(["2024-25", "2025-26", "2026-27", "2027-28", "2028-29"]):
        df = m._aged(m._growth(fy))
        never = ~df["voluntary"] & ~df["mandatory"]
        base_t = [85e3, 85e3, 87e3, 89e3, 92e3][i]
        diff = (m._registered(df, 90e3).astype(int) - m._registered(df, base_t).astype(int))
        component = float((diff * df["liab"] * df["weight"])[never].sum()) / 1e6
        assert on[i] - df_years[i] == pytest.approx(component, abs=0.11)  # rounded to £0.1m
    assert on[0] - df_years[0] < -50.0  # the component is not zero by accident


def test_switch_sets_the_cut_rows_to_zero() -> None:
    m = _population()
    grid = [70_000, 80_000, 85_000, 100_000]
    on = m.threshold_sweep("2024-25", grid, baseline=85_000)
    off = m.threshold_sweep("2024-25", grid, baseline=85_000, unregistered_below_in_scope=False)
    assert (on["revenue_change_m"][:2] > 0).all()
    assert list(off["revenue_change_m"][:3]) == [0.0, 0.0, 0.0]
    # On the raise side it removes only the never-registered firm's liability.
    df = m._aged(m._growth("2024-25"))
    never = ~df["voluntary"] & ~df["mandatory"]
    released = m._registered(df, 85e3) & ~m._registered(df, 100e3) & never
    assert off["revenue_change_m"][3] - on["revenue_change_m"][3] == pytest.approx(
        float((df["liab"] * df["weight"])[released].sum()) / 1e6)
