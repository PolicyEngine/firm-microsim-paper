"""Counts by dominated width, the fine-band comparison and the seam-free placebo."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from firm_microsim.analysis.below_threshold_bands import compare
from firm_microsim.analysis.dominated_region_mass import (
    band_counts,
    primary_width,
    secondary_width,
)
from firm_microsim.analysis.placebo_bunching import (
    largest_adjacent_step,
    seam_free_weights,
    smooth_profile,
)
from firm_microsim.analysis.release_convention import release_groups
from firm_microsim.bunching.model import _run_estimator, bin_density


def test_band_counts_use_the_two_definitions() -> None:
    df = pd.DataFrame({
        "turnover": [70_800.0, 80_000.0, 85_000.0, 85_001.0, 102_000.0, 102_001.0, 106_000.0],
        "weight": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0],
        "vat_scope": [True, True, True, True, True, True, True],
        "vat_registered": [True, True, False, True, True, True, True],
        "in_frame": [True] * 7,
    })
    out = band_counts(df)
    base, r15, r10 = out["rows"]
    assert base["obs"] == 8.0 + 16.0             # (85,000, 102,000]
    assert out["absorb_registered"] == 2.0       # registered in (70,833, 85,000]
    assert out["absorb_frame"] == 2.0 + 4.0
    assert (base["a"], base["b"]) == (pytest.approx(17_000.0), 0.0)
    assert r15["obs_b"] == 64.0 and r10["obs_b"] == 64.0


def test_reduced_rate_widths_and_totals() -> None:
    total = {phi: primary_width(phi) + secondary_width(phi) for phi in (0.75, 0.5)}
    assert total[0.75] == pytest.approx(17_392.86, abs=0.01)
    assert total[0.5] == pytest.approx(18_227.27, abs=0.01)


def test_fine_band_comparison_counts_registered_firms_only() -> None:
    bands = pd.DataFrame({"Lower_£": [0.0, 10_000.0], "Upper_£": [10_000.0, 20_000.0],
                          "Traders": [10, 20]})
    firms = pd.DataFrame({"annual_turnover_k": [0.0, 10.0, 10.5, 19.0],
                          "weight": [99.0, 5.0, 30.0, 7.0],
                          "vat_registered": [True, True, True, False]})
    tab = compare(firms, bands)
    assert list(tab["model"]) == [5.0, 30.0]
    assert list(tab["diff_pct"]) == pytest.approx([-50.0, 50.0])


def test_placebo_is_smooth_over_the_whole_range() -> None:
    """A population with a step at £85k and another at £105k becomes the fitted
    profile everywhere: no step at the threshold and no seam."""
    t = np.arange(20.05, 140.0, 0.1)
    w = 100.0 * np.exp(-(t - 20.0) / 80.0) * np.where(t <= 85.0, 1.3, 1.0)
    w = w * np.where(t > 105.0, 0.8, 1.0)
    new = seam_free_weights(t, w)
    assert new.sum() == pytest.approx(w.sum())
    _, _, smooth = smooth_profile(t, w)
    _, density = bin_density(t, new, 85.0)
    np.testing.assert_allclose(density / smooth, density[0] / smooth[0])
    assert largest_adjacent_step(t, w) > 0.15
    assert largest_adjacent_step(t, new) < 0.05
    r = _run_estimator(t, new, 85.0)
    assert abs(r["E_net"]) < 0.001 * w.sum()


def test_release_groups_differ_by_price_convention() -> None:
    df = pd.DataFrame({
        "turnover": [70_000.0, 75_000.0, 83_333.0, 84_000.0, 85_000.0, 90_000.0, 100_000.0],
        "liability": [1e6] * 7, "weight": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0],
        "vat_scope": True, "vat_registered": True,
    })
    g = release_groups(df)
    assert g["static"] == (96.0, 96.0)
    assert g["fixed"] == (6.0, 6.0)
    assert g["both"] == (0.0, 0.0)
