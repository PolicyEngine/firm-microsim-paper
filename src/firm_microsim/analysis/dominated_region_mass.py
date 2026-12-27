"""Firms near the VAT threshold, by the widths the notch algebra implies.

The dominated region is an interval of RECEIPTS at customer prices: at fixed
prices a registered firm with receipts of £85,000 to £102,000 keeps less than
it would at £85,000 unregistered. The data's turnover (HMRC, ONS) EXCLUDES VAT.
For a registered firm that absorbs the tax, those receipts are VAT-exclusive
turnover of £70,833 to £85,000. The report therefore gives two counts and
labels each:

  * in-scope firms with reported turnover within one width above the threshold
    (£85,000 to £102,000): a density measure, not a count of firms inside the
    dominated region;
  * registered frame firms with reported turnover of £70,833 to £85,000: where
    the dominated receipts interval falls for a registered firm that absorbs
    the tax.

It also reports the primary and secondary widths of the two reduced-rate bands
and the in-scope firms within one width above each step. A band firm remits the
fraction phi = r/tau of its net VAT, so with omega = tau/(1+tau) the widths are
T* phi omega / (1 - phi omega) at the threshold and T1 tau (1 - phi) at the
band top.

Run:  firm-microsim-dominated-region
Out:  results/dominated_region_mass.txt
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

# Reuse the authoritative model code so definitions never drift.
from firm_microsim.bunching.model import (
    BIN_WIDTH,
    BunchingEstimator,
)
from firm_microsim.config import RESULTS_DIR, SYNTHETIC_DATA_DIR
from firm_microsim.dynamic.model import (
    TAPER_TOP,
    TAU_MAX,
    T_STAR,
    VAT_FRACTION,
    dominated_region_width,
)

VINTAGE = "2023-24"          # the £85k baseline used by the paper
RESULTS = RESULTS_DIR / "dominated_region_mass.txt"

# Statutory label and the fraction phi = r/tau of net VAT remitted in the band.
RATE_VARIANTS = [
    ("20% (baseline notch)", 1.0),
    ("15% band", 0.75),
    ("10% band", 0.50),
]


def primary_width(phi: float, T: float = T_STAR) -> float:
    """Dominated width (£) at a threshold where the wedge becomes ``phi omega``."""
    return dominated_region_width(T, wedge=phi * VAT_FRACTION)


def secondary_width(phi: float, T1: float = TAPER_TOP) -> float:
    """Dominated width (£) at the band top, where the wedge rises from
    ``phi omega`` to ``omega``: ``T1 omega (1-phi)/(1-omega) = T1 tau (1-phi)``."""
    return T1 * VAT_FRACTION * (1.0 - phi) / (1.0 - VAT_FRACTION)


def mass_in_band(centres, density, lo, hi, bin_width=BIN_WIDTH):
    """Integrate a binned density over [lo, hi) -> weighted firm count.

    Each bin spans (centre - bin_width/2, centre + bin_width/2], on the
    estimator's threshold-aligned edges; its contribution is its
    density times its overlap with the band, so partial bins at the band edges
    count fractionally.
    """
    left = centres - bin_width / 2.0
    right = centres + bin_width / 2.0
    overlap = np.clip(np.minimum(right, hi) - np.maximum(left, lo), 0.0, None)
    return float(np.sum(density * overlap / bin_width))


def mass_in_band_exact(turnover, weight, lo, hi):
    """Weighted firm count with turnover in (lo, hi], exact microdata masks.

    A firm at exactly the threshold has not exceeded it (VATA 1994 Sch. 1
    para 1(1)), so it is not counted above it.
    """
    m = (turnover > lo) & (turnover <= hi)
    return float(np.sum(weight[m]))


def load_counts_frame(vintage: str = VINTAGE) -> pd.DataFrame:
    """Turnover (£), weight and flags for every synthetic firm."""
    df = pd.read_csv(
        SYNTHETIC_DATA_DIR / f"synthetic_firms_{vintage}.csv",
        usecols=["annual_turnover_k", "weight", "vat_scope", "vat_registered", "in_frame"],
    )
    out = pd.DataFrame({"turnover": df["annual_turnover_k"] * 1000.0, "weight": df["weight"]})
    for c in ("vat_scope", "vat_registered", "in_frame"):
        out[c] = df[c].astype(bool)
    return out


def band_counts(df: pd.DataFrame) -> dict:
    """The two baseline counts and the reduced-rate counts, from the microdata."""
    scope = df[df["vat_scope"]]
    t, w = scope["turnover"].to_numpy(), scope["weight"].to_numpy()
    rows = []
    for label, phi in RATE_VARIANTS:
        a, b = primary_width(phi), secondary_width(phi)
        rows.append({
            "label": label, "phi": phi, "a": a, "b": b,
            "jump": phi * VAT_FRACTION * T_STAR,
            "jump_b": (1.0 - phi) * VAT_FRACTION * TAPER_TOP,
            "obs": mass_in_band_exact(t, w, T_STAR, T_STAR + a),
            "obs_b": mass_in_band_exact(t, w, TAPER_TOP, TAPER_TOP + b) if b else 0.0,
        })
    reg = df[df["vat_registered"] & df["in_frame"]]
    frame = df[df["in_frame"]]
    lo = T_STAR / (1.0 + TAU_MAX)
    return {
        "rows": rows,
        "absorb_lo": lo,
        "absorb_registered": mass_in_band_exact(
            reg["turnover"].to_numpy(), reg["weight"].to_numpy(), lo, T_STAR),
        "absorb_frame": mass_in_band_exact(
            frame["turnover"].to_numpy(), frame["weight"].to_numpy(), lo, T_STAR),
    }


def main() -> None:
    counts = band_counts(load_counts_frame())
    rows, base = counts["rows"], counts["rows"][0]

    # Smooth counterfactual density on the in-scope firms, for context.
    res = BunchingEstimator(VINTAGE, scope_only=True).estimate()
    cf = {
        r["label"]: mass_in_band(
            res["centres"], res["f_cf"], T_STAR / 1000.0, (T_STAR + r["a"]) / 1000.0)
        for r in rows
    }
    frame_res = BunchingEstimator(VINTAGE).estimate()

    lines: list[str] = []
    W = lines.append
    W("=" * 78)
    W("FIRMS NEAR THE THRESHOLD, BY DOMINATED-REGION WIDTH")
    W(f"vintage = {VINTAGE}   T* = GBP {T_STAR:,.0f}   standard rate = {TAU_MAX:.2f}   "
      f"VAT fraction = {VAT_FRACTION:.4f}")
    W("=" * 78)
    W("")
    W("Dominated region, in RECEIPTS at customer prices:")
    W(f"  a = T* omega/(1-omega) = tau T* = GBP {base['a']:,.0f}, "
      f"from GBP {T_STAR:,.0f} to GBP {T_STAR + base['a']:,.0f}")
    W(f"  jump in net revenue at T*: omega T* = GBP {base['jump']:,.0f}; "
      f"at a 40% value-added share GBP {0.4 * base['jump']:,.0f}")
    W("")
    W("The data's turnover excludes VAT, so neither count below is a count of")
    W("firms inside the dominated region.")
    W("")
    W("BASELINE COUNTS")
    W(f"  (1) in-scope firms within one width above the threshold, reported "
      f"turnover (GBP {T_STAR:,.0f}, GBP {T_STAR + base['a']:,.0f}]: {base['obs']:,.0f}")
    W(f"  (2) registered frame firms with reported turnover "
      f"(GBP {counts['absorb_lo']:,.0f}, GBP {T_STAR:,.0f}]: {counts['absorb_registered']:,.0f}")
    W(f"      all frame firms in the same interval: {counts['absorb_frame']:,.0f}")
    W("")
    W("ONE WIDTH ABOVE THE THRESHOLD, BY RATE (in-scope firms, reported turnover)")
    W("  OBS = weighted firms in the interval; CF = the bunching estimator's")
    W("  polynomial counterfactual integrated over the same interval.")
    hdr = f"{'rate / band':<22}{'width a (GBP)':>14}{'interval (GBP k)':>20}{'OBS':>12}{'CF':>12}"
    W(hdr)
    W("-" * len(hdr))
    for r in rows:
        band = f"({T_STAR/1000:.0f}, {(T_STAR + r['a'])/1000:.3f}]"
        W(f"{r['label']:<22}{r['a']:>14,.0f}{band:>20}{r['obs']:>12,.0f}{cf[r['label']]:>12,.0f}")
    W("-" * len(hdr))
    W("")
    W(f"SECOND STEP at the reduced-rate band top (T1 = GBP {TAPER_TOP:,.0f}):")
    W("  the wedge rises from phi omega to omega; width T1 tau (1 - phi).")
    for r in rows[1:]:
        total, width = r["obs"] + r["obs_b"], r["a"] + r["b"]
        W(f"  {r['label']}  jumps GBP {r['jump']:,.0f} at T* and GBP {r['jump_b']:,.0f} at T1")
        W(f"  {r['label']}  secondary ({TAPER_TOP/1000:.0f}, {(TAPER_TOP + r['b'])/1000:.3f}] "
          f"width GBP {r['b']:,.0f}  OBS = {r['obs_b']:,.0f}")
        W(f"            total width GBP {width:,.0f} (baseline {base['a']:,.0f}, "
          f"{100*(width/base['a']-1):+.1f}%)")
        W(f"            primary OBS {r['obs']:,.0f} + secondary OBS {r['obs_b']:,.0f}"
          f" = TOTAL {total:,.0f}  (baseline {base['obs']:,.0f},"
          f" {100*(total/base['obs']-1):+.1f}%)")
    W("")
    W("REDUCED-FORM BUNCHING on the IN-SCOPE density (context only; the paper's")
    W("  bunching headline runs on the full ONS-frame density):")
    W(f"  frame-density headline: E = {frame_res['E']:,.0f} (gross), "
      f"E_net = {frame_res['E_net']:,.0f}, Delta_R = {frame_res['Delta_R']:,.0f}, "
      f"y_R = GBP {frame_res['y_R']*1000:,.0f}"
      + (" [censored]" if frame_res['y_R_censored'] else ""))
    W(f"  in-scope excess mass below T*  E       = {res['E']:,.0f} firms")
    W(f"  missing mass above T*      Delta_R = {res['Delta_R']:,.0f} firms")
    W(f"  marginal buncher           y_R     = GBP {res['y_R']*1000:,.0f}"
      + (" [censored at search cap]" if res['y_R_censored'] else ""))
    W("")
    W("script: firm-microsim-dominated-region")
    text = "\n".join(lines)

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(text + "\n")
    print(text)
    print(f"\n[written] {RESULTS}")


def cli(argv: list[str] | None = None) -> None:
    """Console entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    main()


if __name__ == "__main__":
    cli()
