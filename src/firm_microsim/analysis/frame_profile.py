"""Frame counts the paper quotes for 2023-24: who is registered, and the density near the threshold.

The populations are not in the repository, so the rounded counts in the data
section need a committed artifact to be checked against. All counts are
weighted. Bands are (lower, upper], so a firm at exactly GBP 85,000 is below.

Run:  python -m firm_microsim.analysis.frame_profile
Out:  results/frame_profile.txt
"""

from __future__ import annotations

import argparse

import pandas as pd

from firm_microsim.config import RESULTS_DIR, SYNTHETIC_DATA_DIR

VINTAGE = "2023-24"
THRESHOLD_K = 85.0
BANDS_K = ((0, 85), (85, 150), (150, 300), (300, 500), (500, 1_000), (1_000, 10_000),
           (10_000, float("inf")))
BINS_K = (84, 85, 89, 90)
OUT = RESULTS_DIR / "frame_profile.txt"


def build_text(firms: pd.DataFrame) -> str:
    t, w = firms["annual_turnover_k"], firms["weight"]
    frame, reg = firms["in_frame"].astype(bool), firms["vat_registered"].astype(bool)

    def count(mask) -> float:
        return float(w[mask].sum())

    def line(label: str, lo: float, hi: float) -> str:
        band = frame & (t > lo) & (t <= hi)
        n, r = count(band), count(band & reg)
        return f"{label:<26}{n:>12,.0f}{r:>12,.0f}{100 * r / n:>9.1f}%"

    lines = [
        f"FRAME COUNTS AND DENSITY, {VINTAGE} (weighted)",
        "=" * 60,
        f"frame firms                       {count(frame):>12,.0f}",
        f"frame firms, registered           {count(frame & reg):>12,.0f}",
        f"registered, outside the frame     {count(~frame & reg):>12,.0f}",
        f"all registered                    {count(reg):>12,.0f}",
        "",
        f"{'turnover band (GBP k)':<26}{'frame':>12}{'registered':>12}{'share':>10}",
        "-" * 60,
    ]
    for lo, hi in BANDS_K:
        lines.append(line(f"({lo:,}, {hi:,}]" if hi != float("inf") else f"above {lo:,}", lo, hi))
    lines.append(line("all above the threshold", THRESHOLD_K, float("inf")))
    below = count(frame & (t > 0) & (t <= THRESHOLD_K)) / THRESHOLD_K
    above = count(frame & (t > THRESHOLD_K) & (t <= 150)) / (150 - THRESHOLD_K)
    lines += ["", "Frame firms per GBP 1,000 of turnover",
              f"  GBP 0k to 85k: {below:,.0f}", f"  GBP 85k to 150k: {above:,.0f}"]
    bins = {b: count(frame & (t > b) & (t <= b + 1)) for b in BINS_K}
    lines += [f"  bin GBP {b}k to {b + 1}k: {n:,.0f}" for b, n in bins.items()]
    lines += [f"  step across the threshold, last bin to next: {100 * (bins[85] / bins[84] - 1):+.1f}%",
              "", "script: python -m firm_microsim.analysis.frame_profile"]
    return "\n".join(lines) + "\n"


def main() -> None:
    firms = pd.read_csv(
        SYNTHETIC_DATA_DIR / f"synthetic_firms_{VINTAGE}.csv",
        usecols=["annual_turnover_k", "weight", "in_frame", "vat_registered"],
    )
    text = build_text(firms)
    OUT.write_text(text)
    print(text)


def cli(argv: list[str] | None = None) -> None:
    """Console entry point."""
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    main()


if __name__ == "__main__":
    cli()
