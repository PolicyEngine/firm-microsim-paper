"""Which firms a rise in the threshold releases, under two price conventions.

The static costings hold a released firm's turnover at its VAT-exclusive value,
so a rise from T0 to T1 releases firms with T0 < z <= T1: the tax saving goes to
customers. If customer prices stay fixed instead, a firm that deregisters takes
in (1 + tau) z, and that is its turnover. It can then stay out only when
(1 + tau) z <= T1, and the firms affected are registered ones with
T0 < (1 + tau) z <= T1. This compares the two groups; it does not change a costing.

Run:  python -m firm_microsim.analysis.release_convention
Out:  results/release_convention.txt
"""

from __future__ import annotations

import argparse

import pandas as pd

from firm_microsim.config import RESULTS_DIR, SYNTHETIC_DATA_DIR

VINTAGE = "2023-24"
T0, T1 = 85_000.0, 100_000.0
TAU = 0.20
OUT = RESULTS_DIR / "release_convention.txt"


def release_groups(
    df: pd.DataFrame, t0: float = T0, t1: float = T1, tau: float = TAU,
) -> dict[str, tuple[float, float]]:
    """Weighted firms and liability (£m) per group, in-scope firms only.

    ``df`` holds turnover in £ (``turnover``), liability in £ (``liability``),
    ``weight``, ``vat_scope`` and ``vat_registered``.
    """
    d = df[df["vat_scope"].astype(bool)]
    z = d["turnover"]
    static = (z > t0) & (z <= t1)
    receipts = (1.0 + tau) * z
    fixed = d["vat_registered"].astype(bool) & (receipts > t0) & (receipts <= t1)

    def total(mask: pd.Series) -> tuple[float, float]:
        w = d.loc[mask, "weight"]
        return float(w.sum()), float((w * d.loc[mask, "liability"]).sum()) / 1e6

    return {"static": total(static), "fixed": total(fixed), "both": total(static & fixed)}


def build_text(g: dict[str, tuple[float, float]]) -> str:
    def row(label: str, key: str) -> str:
        firms, liab = g[key]
        return f"{label:<50}{firms:>12,.0f}{liab:>14,.1f}"

    return "\n".join([
        "FIRMS RELEASED BY A RISE FROM GBP 85,000 TO GBP 100,000, TWO PRICE CONVENTIONS",
        f"vintage = {VINTAGE}, unaged, in-scope firms; no costing uses the second row",
        "=" * 78,
        f"{'group':<50}{'firms':>12}{'liability GBPm':>16}",
        "-" * 78,
        row("Static costings: (85,000, 100,000] excl. VAT", "static"),
        row("Fixed customer prices: registered (70,833, 83,333]", "fixed"),
        row("In both groups", "both"),
        "-" * 78,
        "Static costings: a released firm keeps its VAT-exclusive turnover, so the",
        "tax saving goes to customers. Fixed customer prices: a firm that leaves",
        "takes in 1.2 times its VAT-exclusive turnover, and that must not exceed",
        "GBP 100,000. The interval in brackets is turnover excluding VAT.",
        "",
        "script: python -m firm_microsim.analysis.release_convention",
    ]) + "\n"


def main() -> None:
    raw = pd.read_csv(
        SYNTHETIC_DATA_DIR / f"synthetic_firms_{VINTAGE}.csv",
        usecols=["annual_turnover_k", "vat_liability_k", "weight", "vat_scope",
                 "vat_registered"],
    )
    df = raw.assign(turnover=raw["annual_turnover_k"] * 1000.0,
                    liability=raw["vat_liability_k"] * 1000.0)
    text = build_text(release_groups(df))
    OUT.write_text(text)
    print(text)


def cli(argv: list[str] | None = None) -> None:
    """Console entry point."""
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    main()


if __name__ == "__main__":
    cli()
