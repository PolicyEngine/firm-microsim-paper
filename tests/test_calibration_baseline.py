"""Calibration fit is reported against the weights the optimiser starts from."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from firm_microsim.config import Config
from firm_microsim.report import shuffled_weights
from firm_microsim.validate import HMRC_BAND_NAMES, registered_weights, validate

ARTIFACT = Path(__file__).resolve().parents[1] / "results" / "calibration_accuracy.txt"
EMP = ["0-4", "5-9", "10-19", "20-49", "50-99", "100-249", "250+"]


def _toy():
    """400 firms whose targets are met exactly by known, uneven weights."""
    rng = np.random.default_rng(3)
    n = 400
    band_mid = np.array([40.0, 120.0, 220.0, 400.0, 800.0, 5_000.0, 20_000.0])
    b = np.arange(n) % 7
    sic = np.where((np.arange(n) // 7) % 2 == 0, 1, 2)
    turnover = band_mid[b] * rng.uniform(0.9, 1.1, n)
    df = pd.DataFrame({
        "sic_code": [f"{s:05d}" for s in sic],
        "annual_turnover_k": turnover, "annual_input_k": 0.6 * turnover,
        "employment": np.where(b < 4, 2, 60), "weight": np.where(sic == 1, 0.5, 3.0) + 0.1 * b,
        "vat_registered": True, "in_frame": True,
    })
    w = df["weight"].to_numpy()
    liab = 0.2 * 0.4 * turnover * w / 1000.0
    bands = {name: 0.0 for name in HMRC_BAND_NAMES}
    liabs = {name: 0.0 for name in HMRC_BAND_NAMES}
    for k in range(7):
        bands[HMRC_BAND_NAMES[k + 1]] = float(w[b == k].sum())
        liabs[HMRC_BAND_NAMES[k + 1]] = float(liab[b == k].sum())
    sectors = ["00001", "00002", "00003"]
    data = SimpleNamespace(
        hmrc_bands=bands, vat_liability_bands=liabs, ons_total=float(w.sum()),
        ons_employment=pd.DataFrame(
            [["all", float(w[b < 4].sum()), 0, 0, 0, float(w[b >= 4].sum()), 0, 0]],
            columns=["Description", *EMP]),
        hmrc_population_sector=pd.DataFrame({
            "Trade_Sector": sectors[:2],
            "2023-24": [float(w[sic == 1].sum()), float(w[sic == 2].sum())]}),
        hmrc_liability_sector=pd.DataFrame({
            "Trade_Sector": sectors,
            "2023-24": [float(liab[sic == 1].sum()), float(liab[sic == 2].sum()), np.nan]}),
    )
    return df, data, Config.for_vintage("2023-24")


def test_informative_dimensions_improve_on_unit_and_shuffled_weights() -> None:
    df, data, cfg = _toy()
    fit = validate(df, data, cfg)
    unit = validate(df, data, cfg, weights=np.ones(len(df)))
    shuffled = validate(df, data, cfg, weights=shuffled_weights(df["weight"].to_numpy()))
    assert fit.sector == pytest.approx(1.0) and fit.vat_liability_band == pytest.approx(1.0)
    for other in (unit, shuffled):
        assert other.sector < fit.sector
        assert other.vat_liability_band < fit.vat_liability_band


def test_suppressed_sector_cells_are_skipped_not_scored_as_zero() -> None:
    df, data, cfg = _toy()
    rep = validate(df, data, cfg)
    assert rep.vat_liability_sector == pytest.approx(1.0)
    assert rep.vat_liability_sector_suppressed == 1


def test_registered_weights_reach_the_band_count_and_cap_at_one() -> None:
    band = np.array([1, 1, 2, 0])
    frame = np.array([True, True, True, False])
    bands = dict.fromkeys(HMRC_BAND_NAMES, 0.0)
    bands[HMRC_BAND_NAMES[1]], bands[HMRC_BAND_NAMES[2]] = 1.0, 5.0
    out = registered_weights(band, np.array([1.0, 3.0, 2.0, 1.0]), frame, bands)
    assert list(out) == pytest.approx([0.25, 0.75, 2.0, 1.0])


@pytest.mark.parametrize("vintage", ["2023-24", "2024-25"])
def test_committed_report_shows_the_improvement(vintage) -> None:
    block = ARTIFACT.read_text().split(f"Vintage {vintage}")[1].split("Vintage")[0]
    shuffled = re.search(r"sector ([\d.]+)%, liability by band ([\d.]+)%", block)
    for i, label in enumerate(("Sector Distribution", "VAT Liability by Band"), start=1):
        fit, _err, unit = map(float, re.search(
            label + r"\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%", block).groups())
        assert fit > unit
        assert fit > float(shuffled.group(i))
