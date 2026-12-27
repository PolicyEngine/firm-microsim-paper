"""Calibration report — per-dimension fit for every vintage.

Loads each saved synthetic population, scores it against the official ONS + HMRC
targets, and renders an aligned table (the five calibrated dimensions, the
overall, and the informational sector-liability diagnostic). Each dimension is
scored twice: at the calibrated weights and at the unit weights the optimiser
starts from. Also reports the model's input/output tax ratio beside HMRC's.
Writes the report to ``results/calibration_accuracy.txt`` and prints it.

    python -m firm_microsim.report      # standalone
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from .config import PROCESSED_DATA_DIR, RESULTS_DIR, VINTAGES, Config
from .data_loader import load_data
from .validate import validate

# The five dimensions that are calibration targets (drive `overall`).
_CALIBRATED_DIMENSIONS = [
    ("hmrc_bands", "HMRC Turnover Bands"),
    ("ons_population", "ONS Population"),
    ("employment", "Employment Bands"),
    ("sector", "Sector Distribution"),
    ("vat_liability_band", "VAT Liability by Band"),
]


# HMRC Annual UK VAT Statistics, Table 9 (input and output tax by year).
INPUT_OUTPUT_TAX = PROCESSED_DATA_DIR / "2024-25" / "hmrc_input_output_tax.csv"
SHUFFLE_SEED = 0


def shuffled_weights(weights: np.ndarray, seed: int = SHUFFLE_SEED) -> np.ndarray:
    """The calibrated weights in random row order: same distribution of
    weights, no information about which firm carries which."""
    return np.random.default_rng(seed).permutation(weights)


def input_output_lines(df: pd.DataFrame, vintage: str) -> list[str]:
    """Input tax over output tax: registered model firms against HMRC."""
    reg = df["vat_registered"].astype(bool)
    w = df.loc[reg, "weight"].to_numpy(dtype=float)
    z = float((df.loc[reg, "annual_turnover_k"].to_numpy(dtype=float) * w).sum()) / 1e6
    x = float((df.loc[reg, "annual_input_k"].to_numpy(dtype=float) * w).sum()) / 1e6
    out = [
        "  Input tax over output tax (equals inputs over turnover in the model):",
        f"  model, registered firms: {x / z:.2f} (turnover £{z:,.0f}bn, inputs £{x:,.0f}bn)",
    ]
    if INPUT_OUTPUT_TAX.exists():
        t9 = pd.read_csv(INPUT_OUTPUT_TAX).set_index("Financial_Year").loc[vintage]
        i, o = float(t9["Input_Tax_£m"]) / 1000.0, float(t9["Output_Tax_£m"]) / 1000.0
        out.append(f"  HMRC Table 9, {vintage}: {i / o:.2f} "
                   f"(input tax £{i:,.1f}bn, output tax £{o:,.1f}bn)")
    else:
        out.append("  HMRC Table 9: extract not available")
    return out


def _vintage_lines(vintage: str) -> list[str]:
    """Return the report lines for one vintage (or a skip notice)."""
    cfg = Config.for_vintage(vintage)
    csv_path = cfg.synthetic_dir / f"synthetic_firms_{vintage}.csv"
    if not csv_path.exists():
        # A bare ``firm_microsim.generate()`` writes the generic
        # ``cfg.output_file`` name rather than the vintage-suffixed one.
        fallback = cfg.synthetic_dir / cfg.output_file
        if fallback.exists():
            csv_path = fallback

    out = ["", "=" * 64,
           f"  Vintage {vintage}  |  threshold £{int(cfg.vat_threshold)}k",
           "=" * 64]
    if not csv_path.exists():
        out.append(f"  skip: {csv_path} not found — run generation first.")
        return out

    df = pd.read_csv(csv_path)
    data = load_data(cfg)
    weights = df["weight"].to_numpy(dtype=float)
    rep = validate(df, data, cfg)
    unit = validate(df, data, cfg, weights=np.ones(len(df)))
    shuffled = validate(df, data, cfg, weights=shuffled_weights(weights))

    out += [
        f"  rows (firm types):   {len(df):,}",
        f"  weighted ONS-frame population: {rep.total_population:,.0f} firms"
        f"  (registered traders {float(df.loc[df['vat_registered'].astype(bool), 'weight'].sum()):,.0f})",
        "-" * 64,
        f"  {'Dimension':<26}{'calibrated':>12}{'error':>12}{'unit wts':>12}",
        "-" * 64,
    ]
    for attr, label in _CALIBRATED_DIMENSIONS:
        acc = getattr(rep, attr) * 100.0
        out.append(f"  {label:<26}{acc:>11.1f}%{100.0 - acc:>11.1f}%"
                   f"{getattr(unit, attr) * 100.0:>11.1f}%")
    out.append("-" * 64)
    overall = rep.overall * 100.0
    out.append(
        f"  {'Overall (5 calibrated dims)':<26}{overall:>11.1f}%"
        f"{100.0 - overall:>11.1f}%{unit.overall * 100.0:>11.1f}%"
    )
    out.append("-" * 64)
    out += [
        "  unit wts: every firm at weight 1, before the optimiser runs; the",
        "  registered share of each HMRC band is set to the HMRC count.",
        f"  shuffled calibrated weights: sector {shuffled.sector * 100.0:.1f}%, "
        f"liability by band {shuffled.vat_liability_band * 100.0:.1f}%",
        "-" * 64,
    ]
    diag = rep.vat_liability_sector * 100.0
    below = rep.vat_liability_below_threshold * 100.0
    out.append("  Informational diagnostics (not calibration targets):")
    out.append(
        f"  {'VAT Liability by Sector':<26}{diag:>11.1f}%{100.0 - diag:>11.1f}%"
    )
    out.append(
        f"  {'VAT Liability below Thresh.':<26}{below:>10.1f}%{100.0 - below:>11.1f}%"
    )
    if rep.vat_liability_sector_suppressed:
        out.append(f"  (sector liability skips {rep.vat_liability_sector_suppressed} "
                   "cells HMRC suppressed)")
    out.append("-" * 64)
    out += input_output_lines(df, vintage)
    out.append("=" * 64)
    weight_sum = float(weights.sum())
    effective_n = weight_sum**2 / float(np.square(weights).sum())
    quantiles = np.quantile(weights, [0, 0.5, 0.9, 0.99, 1.0])
    out += [
        "  Calibration-weight diagnostics:",
        f"  effective sample size: {effective_n:,.0f} ({effective_n / len(df):.1%} of rows)",
        "  min / p50 / p90 / p99 / max: "
        + " / ".join(f"{value:.3f}" for value in quantiles),
        f"  coefficient of variation: {float(weights.std() / weights.mean()):.3f}",
        "=" * 64,
    ]
    return out


def build_report() -> str:
    """Build the full calibration report for every configured vintage."""
    lines = [
        "Calibration report — synthetic UK firm populations",
        "",
        "Fit = max(0, 1 - relative absolute error); reported error is",
        "the clipped complement. Overall averages the five calibrated",
        "dimensions and excludes the VAT-liability-by-sector diagnostic.",
        "HMRC band counts, the ONS total and employment bands hold almost by",
        "construction: compare sector counts and liability by band with their",
        "unit-weight scores.",
    ]
    produced = 0
    for vintage in VINTAGES:
        block = _vintage_lines(vintage)
        lines += block
        if not any("skip:" in ln for ln in block):
            produced += 1
    lines.append("")
    lines.append(
        f"Done: {produced}/{len(VINTAGES)} vintage(s) reported."
        if produced
        else "No vintages reported — generate the synthetic CSVs first."
    )
    return "\n".join(lines) + "\n"


def main(write: bool = True) -> str:
    """Build the report, write it to results/, print it, and return it."""
    logging.getLogger("firm_microsim").setLevel(logging.WARNING)
    report = build_report()
    if write:
        (RESULTS_DIR / "calibration_accuracy.txt").write_text(report)
    print(report)
    return report


def cli(argv: list[str] | None = None) -> None:
    """Console entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Print the report without writing results/calibration_accuracy.txt.",
    )
    args = parser.parse_args(argv)
    main(write=not args.no_write)


if __name__ == "__main__":
    cli()
