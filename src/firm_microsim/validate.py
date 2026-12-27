"""Calibration fit against ONS + HMRC targets.

Compares the weighted synthetic population against its targets on the two
declared universes (issue #37): HMRC turnover bands, sector counts and
VAT-liability targets are scored on VAT-registered rows; the ONS total and
employment bands on ONS-frame rows. Reporting uses the logging framework.

Three of the five calibrated dimensions hold almost by construction (HMRC band
counts, the ONS total, employment bands): the generator draws one row per ONS
enterprise and the registered share of each band is set to the HMRC count. A
high score there does not show fit. ``validate`` can therefore also score the
population at other weights, in particular the unit weights the optimiser
starts from, with the registered share per band reset to the HMRC count in the
same way. The informative dimensions are sector counts and liability by band.

Band edges are driven by the single configurable VAT threshold.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .calibration import (
    EMPLOYMENT_BANDS,
    VAT_LIABILITY_BANDS_CALIBRATED,
)
from .config import Config, STANDARD_VAT_RATE
from .data_loader import LoadedData

logger = logging.getLogger(__name__)


@dataclass
class ValidationReport:
    """Fit scores (0-1) for each dimension: ``max(0, 1 - relative error)``.

    Five dimensions are calibration targets; ``vat_liability_sector`` is an
    *informational diagnostic only* — it is no longer fed to the optimizer
    (see ``Config.calibrate_vat_liability_sector``), because the model does not
    yet calibrate the input/output tax structure, so it is structurally
    unhittable and competed with the dimensions the analysis relies on.
    """

    hmrc_bands: float
    ons_population: float
    employment: float
    sector: float
    vat_liability_sector: float  # informational diagnostic, NOT calibrated
    vat_liability_below_threshold: float  # informational diagnostic, NOT calibrated
    vat_liability_band: float
    total_population: float
    # Sector-liability cells HMRC suppressed, left out of the diagnostic.
    vat_liability_sector_suppressed: int = 0

    @property
    def overall(self) -> float:
        """Mean accuracy across the five *calibrated* dimensions.

        Excludes the informational ``vat_liability_sector`` diagnostic.

        Formula::

            (hmrc_bands + ons_population + employment
             + sector + vat_liability_band) / 5
        """
        return (
            self.hmrc_bands
            + self.ons_population
            + self.employment
            + self.sector
            + self.vat_liability_band
        ) / 5.0


def _accuracy(synthetic: float, target: float) -> float:
    """Clipped accuracy: ``max(0, 1 - relative absolute error)``."""
    if abs(target) < 1e-9:
        return 1.0 if abs(synthetic) < 1e-9 else 0.0
    relative_error = abs(synthetic - target) / abs(target)
    return max(0.0, 1.0 - relative_error)


HMRC_BAND_NAMES = [
    "Negative_or_Zero", "£1_to_Threshold", "£Threshold_to_£150k",
    "£150k_to_£300k", "£300k_to_£500k", "£500k_to_£1m", "£1m_to_£10m",
    "Greater_than_£10m",
]
_EMPLOYMENT_EDGES = [4, 9, 19, 49, 99, 249]


def _band_index(turnover_k: np.ndarray, threshold: float) -> np.ndarray:
    """Index into ``HMRC_BAND_NAMES``; upper band edges are inclusive."""
    edges = [0.0, threshold, 150.0, 300.0, 500.0, 1000.0, 10000.0]
    return np.digitize(turnover_k, edges, right=True)


def registered_weights(
    band_index: np.ndarray,
    weights: np.ndarray,
    in_frame: np.ndarray,
    hmrc_bands: Dict[str, float],
) -> np.ndarray:
    """Expected registered weight per row when each band's registered share is
    the HMRC count over the frame's weighted mass in that band (capped at one),
    the rule the calibration itself uses. Appended rows are all registered."""
    share = np.zeros(len(weights))
    for b in range(1, 8):
        mask = in_frame & (band_index == b)
        mass = float(weights[mask].sum())
        if mass > 0:
            share[mask] = min(1.0, float(hmrc_bands[HMRC_BAND_NAMES[b]]) / mass)
    share[~in_frame] = 1.0
    return weights * share


def validate(
    synthetic_df: pd.DataFrame,
    data: LoadedData,
    config: Config,
    weights: Optional[np.ndarray] = None,
) -> ValidationReport:
    """Validate the synthetic population against all official targets.

    Args:
        synthetic_df: Generated firm-level frame (must include sic_code,
            annual_turnover_k, annual_input_k, employment, weight,
            vat_registered).
        data: Loaded source frames + derived targets.
        config: Run configuration (threshold).
        weights: Score the population at these row weights instead of its
            calibrated ones. The stored registration flags were drawn for the
            calibrated weights, so the registered share of each HMRC band is
            then reset with :func:`registered_weights`.

    Returns:
        A :class:`ValidationReport` with per-dimension and overall accuracy.
    """
    turnover = synthetic_df["annual_turnover_k"].to_numpy(dtype=float)
    threshold = config.vat_threshold
    band_index = _band_index(turnover, threshold)
    # Two universes (issue #37): HMRC margins are scored on VAT-registered
    # rows; ONS margins on ONS-frame rows (appended negative/zero-turnover
    # traders are outside the frame).
    if "in_frame" in synthetic_df.columns:
        in_frame = synthetic_df["in_frame"].to_numpy(dtype=bool)
    else:  # legacy files: appended rows carry exactly zero turnover
        in_frame = turnover > 0
    if weights is None:
        w = synthetic_df["weight"].to_numpy(dtype=float)
        w_reg = np.where(synthetic_df["vat_registered"].astype(bool), w, 0.0)
    else:
        w = np.asarray(weights, dtype=float)
        w_reg = registered_weights(band_index, w, in_frame, data.hmrc_bands)
    value_added_k = turnover - synthetic_df["annual_input_k"].to_numpy(dtype=float)
    liability_m = STANDARD_VAT_RATE * value_added_k * w_reg / 1000.0
    sic = synthetic_df["sic_code"].astype(int).to_numpy()

    def band_sums(values: np.ndarray) -> Dict[str, float]:
        return dict(zip(HMRC_BAND_NAMES, np.bincount(band_index, values, minlength=8)))

    def sector_sums(values: np.ndarray) -> Dict[int, float]:
        return pd.Series(values).groupby(sic).sum().to_dict()

    reg_bands = band_sums(w_reg)

    # --- HMRC turnover-band accuracy: registered traders, all 8 bands.
    hmrc_accs: List[float] = []
    for band_name, target in data.hmrc_bands.items():
        synth = float(reg_bands.get(band_name, 0.0))
        hmrc_accs.append(_accuracy(synth, float(target)))
    hmrc_accuracy = float(np.mean(hmrc_accs)) if hmrc_accs else 0.0

    # --- ONS frame population accuracy.
    total_weighted = float(w[in_frame].sum())
    ons_accuracy = _accuracy(total_weighted, float(data.ons_total))

    # --- Employment-band accuracy.
    ons_emp_rows = data.ons_employment[
        ~data.ons_employment["Description"].str.contains("Total", na=False)
    ]
    emp_targets: Dict[str, float] = {
        band: float(ons_emp_rows[band].fillna(0).sum())
        if band in ons_emp_rows.columns
        else 0.0
        for band in EMPLOYMENT_BANDS
    }
    emp_index = np.digitize(
        synthetic_df["employment"].to_numpy()[in_frame], _EMPLOYMENT_EDGES, right=True)
    synth_emp = dict(zip(EMPLOYMENT_BANDS, np.bincount(emp_index, w[in_frame], minlength=7)))
    emp_accs = [
        _accuracy(float(synth_emp.get(band, 0.0)), emp_targets[band])
        for band in EMPLOYMENT_BANDS
    ]
    employment_accuracy = float(np.mean(emp_accs)) if emp_accs else 0.0

    # --- Sector accuracy (VAT-registered firms only).
    sector_rows = data.hmrc_population_sector[
        data.hmrc_population_sector["Trade_Sector"] != "Total"
    ]
    synth_sector = sector_sums(w_reg)
    # Same universe as calibration: HMRC 'Unknown'-band traders allocated
    # proportionally so sector totals equal the band total.
    band_total = float(sum(data.hmrc_bands.values()))
    sector_total = float(sum(float(r.iloc[-1]) for _, r in sector_rows.iterrows()))
    sector_scale = band_total / sector_total if sector_total > 0 else 1.0
    sector_accs = [
        _accuracy(
            float(synth_sector.get(int(r["Trade_Sector"]), 0.0)),
            float(r.iloc[-1]) * sector_scale,
        )
        for _, r in sector_rows.iterrows()
    ]
    sector_accuracy = float(np.mean(sector_accs)) if sector_accs else 0.0

    # --- VAT liability by sector (£m).
    liab_sector_rows = data.hmrc_liability_sector[
        data.hmrc_liability_sector["Trade_Sector"] != "Total"
    ]
    # Cells HMRC suppressed are missing in the table: skipped and counted.
    suppressed = liab_sector_rows.iloc[:, -1].isna()
    liab_sector_rows = liab_sector_rows[~suppressed]
    synth_liab_sector = sector_sums(liability_m)
    liab_sector_accs = [
        _accuracy(
            float(synth_liab_sector.get(int(r["Trade_Sector"]), 0.0)),
            float(r.iloc[-1]),
        )
        for _, r in liab_sector_rows.iterrows()
    ]
    vat_liability_sector_accuracy = (
        float(np.mean(liab_sector_accs)) if liab_sector_accs else 0.0
    )

    # --- VAT liability by turnover band (£m), VAT-registered firms only.
    synth_liab_band = band_sums(liability_m)
    liab_band_accs = [
        _accuracy(
            float(synth_liab_band.get(band, 0.0)),
            float(data.vat_liability_bands[band]),
        )
        for band in VAT_LIABILITY_BANDS_CALIBRATED
    ]
    # The below-threshold liability band is NOT calibrated (voluntary
    # registrants' net remittances are outside the liability model); log it
    # as an informational diagnostic, like VAT liability by sector.
    below_acc = _accuracy(
        float(synth_liab_band.get("£1_to_Threshold", 0.0)),
        float(data.vat_liability_bands["£1_to_Threshold"]),
    )
    logger.info(
        "VAT liability £1-to-Threshold (informational, NOT calibrated): %.1f%%",
        100.0 * below_acc,
    )
    vat_liability_band_accuracy = (
        float(np.mean(liab_band_accs)) if liab_band_accs else 0.0
    )

    report = ValidationReport(
        hmrc_bands=hmrc_accuracy,
        ons_population=ons_accuracy,
        employment=employment_accuracy,
        sector=sector_accuracy,
        vat_liability_sector=vat_liability_sector_accuracy,
        vat_liability_below_threshold=below_acc,
        vat_liability_band=vat_liability_band_accuracy,
        total_population=total_weighted,
        vat_liability_sector_suppressed=int(suppressed.sum()),
    )
    if weights is not None:
        return report

    logger.info("=== CALIBRATION SUMMARY (threshold £%.0fk) ===", threshold)
    logger.info("HMRC Turnover Bands:     %.1f%%", report.hmrc_bands * 100)
    logger.info("ONS Population:          %.1f%%", report.ons_population * 100)
    logger.info("Employment Bands:        %.1f%%", report.employment * 100)
    logger.info("Sector Distribution:     %.1f%%", report.sector * 100)
    logger.info("VAT Liability by Band:   %.1f%%", report.vat_liability_band * 100)
    logger.info("Overall fit (5 calibrated dims): %.1f%%", report.overall * 100)
    logger.info(
        "VAT Liability by Sector: %.1f%%  [informational, NOT calibrated]",
        report.vat_liability_sector * 100,
    )
    logger.info("ONS-frame population:    %s firms (all rows %s)",
                f"{total_weighted:,.0f}", f"{float(w.sum()):,.0f}")

    return report
