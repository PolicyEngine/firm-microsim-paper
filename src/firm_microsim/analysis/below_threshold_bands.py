"""Registered traders below the threshold: HMRC £10,000 bands against the model.

HMRC's Annual UK VAT Statistics publish registered traders by £10,000 turnover
band below the threshold for 2024-25 (Table 5a2). They are NOT calibration
targets: the model is calibrated to one count for £1 to the threshold and
spreads turnover evenly inside the coarse ONS bands. This is a held-out
comparison on the 2024-25 vintage.

Run:  python -m firm_microsim.analysis.below_threshold_bands
Out:  results/below_threshold_fine_bands.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from firm_microsim.config import PROCESSED_DATA_DIR, RESULTS_DIR, SYNTHETIC_DATA_DIR

VINTAGE = "2024-25"
FINE_BANDS = PROCESSED_DATA_DIR / VINTAGE / "hmrc_vat_population_below_threshold_fine.csv"
OUT = RESULTS_DIR / "below_threshold_fine_bands.txt"


def load_fine_bands(path: Path = FINE_BANDS) -> pd.DataFrame:
    """Positive-turnover rows of the Table 5a2 extract."""
    df = pd.read_csv(path)
    return df[df["Lower_£"].notna()].reset_index(drop=True)


def compare(firms: pd.DataFrame, bands: pd.DataFrame) -> pd.DataFrame:
    """HMRC count, model registered count and ratio by (lower, upper] band."""
    reg = firms[firms["vat_registered"].astype(bool)]
    t = reg["annual_turnover_k"].to_numpy(dtype=float) * 1000.0
    w = reg["weight"].to_numpy(dtype=float)
    lo, hi = bands["Lower_£"].to_numpy(float), bands["Upper_£"].to_numpy(float)
    model = [float(w[(t > a) & (t <= b)].sum()) for a, b in zip(lo, hi)]
    out = pd.DataFrame({"lo": lo, "hi": hi, "hmrc": bands["Traders"].astype(float),
                        "model": model})
    out["diff_pct"] = 100.0 * (out["model"] / out["hmrc"] - 1.0)
    return out


def build_text(tab: pd.DataFrame) -> str:
    lines = [
        "REGISTERED TRADERS BELOW THE THRESHOLD, 2024-25 (held-out comparison)",
        "HMRC: Annual UK VAT Statistics, Table 5a2. Model: 2024-25 vintage,",
        "calibrated only to the total for GBP 1 to the threshold.",
        "=" * 66,
        f"{'turnover band (GBP)':<24}{'HMRC':>12}{'model':>12}{'difference':>14}",
        "-" * 66,
    ]
    for r in tab.itertuples():
        band = f"({r.lo:,.0f}, {r.hi:,.0f}]"
        lines.append(f"{band:<24}{r.hmrc:>12,.0f}{r.model:>12,.0f}{r.diff_pct:>+13.1f}%")
    h, m = tab["hmrc"].sum(), tab["model"].sum()
    top = tab.tail(2)
    ht, mt = top["hmrc"].sum(), top["model"].sum()
    lines += [
        "-" * 66,
        f"{'total':<24}{h:>12,.0f}{m:>12,.0f}{100 * (m / h - 1):>+13.1f}%",
        f"{'two bands below':<24}{ht:>12,.0f}{mt:>12,.0f}{100 * (mt / ht - 1):>+13.1f}%",
        "",
        "The generator draws turnover evenly inside each coarse ONS band and",
        "applies one registered share below the threshold, which gives a profile",
        "too flat at the bottom and too high near the threshold.",
        "",
        "script: python -m firm_microsim.analysis.below_threshold_bands",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    firms = pd.read_csv(
        SYNTHETIC_DATA_DIR / f"synthetic_firms_{VINTAGE}.csv",
        usecols=["annual_turnover_k", "weight", "vat_registered"],
    )
    text = build_text(compare(firms, load_fine_bands()))
    OUT.write_text(text)
    print(text)


def cli(argv: list[str] | None = None) -> None:
    """Console entry point."""
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    main()


if __name__ == "__main__":
    cli()
