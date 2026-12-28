"""Placebo test for the £85k VAT bunching estimate.

Referee worry
-------------
The synthetic generator draws within-band turnover *smoothly* and has NO firm
location-choice. The density step at £85k that the bunching estimator reads as
"bunching" is produced by the calibration: the HMRC turnover-band targets are
coarse — one count for everything in ``£1_to_Threshold`` (<= £85k) and one for
``£Threshold_to_£150k`` (£85k-£150k). Those two bands have very different
average per-£1k densities (7,981 vs 4,697 firms per £1k in 2023-24), so the
weight optimiser produces a mechanical step at exactly £85k. The calibration
also carries OBR near-threshold shape rows, which change at the threshold too.
If so, the estimator is just reading back the calibration targets, not
behaviour.

The test
--------
Build a PLACEBO population calibrated to the SAME aggregate mass but with the
near-threshold density step REMOVED (a smooth interpolation across £85k that has
no step), run the SAME estimator, and report b and E.

  * placebo b -> 0  => the spike is MECHANICAL (inherited from the target).
  * placebo b ~ 0.060 => the spike is an estimator/DGP artefact independent of
    the target.

Two placebo constructions:

  A. REWEIGHT placebo (light, no regeneration). Take the existing synthetic
     firms and rescale their weights so that the density follows one smooth
     log-quadratic profile over the WHOLE estimation range (20k, 140k]. The
     profile is fitted on the wings, more than 20k from the threshold, so the
     step at £85k does not inform it. Every bin is moved to the profile, so
     the placebo has no seam anywhere. Total mass is preserved.

  B. REGENERATE placebo (heavy: one full build per variant, ``--rebuild``).
       B1 drops the OBR near-threshold shape rows only.
       B2 also replaces the two HMRC band counts straddling £85k with a split
          implied by one common per-£1k density.
     B1 against the actual build isolates the OBR rows; B2 against B1 isolates
     the HMRC band step. Results are stored in results/placebo_rebuild.json
     and carried into the report with their provenance, so the light run does
     not need a build.

The ACTUAL population is also run as a control.

Outputs a comparison and writes results/placebo_bunching.txt.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from firm_microsim.bunching.model import (
    BIN_WIDTH,
    _run_estimator,
    bin_density,
    bin_edges,
    bin_index,
    in_range_mask,
)
from firm_microsim.config import RESULTS_DIR, SYNTHETIC_DATA_DIR, VINTAGES, Config
from firm_microsim.data_loader import load_data

VINTAGE = "2023-24"
T_STAR = float(VINTAGES[VINTAGE]["threshold"])  # 85.0
WING_HALF_WIDTH = 20.0  # the smooth profile is fitted beyond T* +/- this (£k)
REBUILD_JSON = RESULTS_DIR / "placebo_rebuild.json"
_STATS = ("b", "E", "E_net", "b_llat", "y_R", "y_R_censored")


def load_firms(vintage: str) -> pd.DataFrame:
    path = SYNTHETIC_DATA_DIR / f"synthetic_firms_{vintage}.csv"
    df = pd.read_csv(path, usecols=["annual_turnover_k", "weight"])
    df = df[in_range_mask(df["annual_turnover_k"].to_numpy(), T_STAR)]
    return df.reset_index(drop=True)


def estimate(turnover: np.ndarray, weight: np.ndarray, label: str) -> dict:
    r = _run_estimator(turnover, weight, T_STAR)
    print(
        f"  {label:<28s} b={r['b']:+.4f}  E={r['E']:>10,.0f}  "
        f"E_net={r['E_net']:>+10,.0f}  b_llat={r['b_llat']:+.3f}  "
        f"y_R={r['y_R']:.2f}" + (" [censored]" if r["y_R_censored"] else "")
    )
    return r


def smooth_profile(
    turnover: np.ndarray, weight: np.ndarray, t_star: float = T_STAR,
    half: float = WING_HALF_WIDTH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log-quadratic density fitted on the wings ``|centre - t_star| > half``.

    Returns ``(centres, observed density, fitted density)`` on the estimator's
    threshold-aligned £1k bins over the whole estimation range.
    """
    centres, density = bin_density(turnover, weight, t_star)
    wing = (np.abs(centres - t_star) > half) & (density > 0)
    coef = np.polyfit(centres[wing], np.log(density[wing]), deg=2)
    return centres, density, np.exp(np.polyval(coef, centres))


def seam_free_weights(
    turnover: np.ndarray, weight: np.ndarray, t_star: float = T_STAR,
) -> np.ndarray:
    """Placebo A weights: every bin of the estimation range is rescaled to
    :func:`smooth_profile`, and total mass is preserved.

    An earlier version moved only the bins within 20k of the threshold, which
    left steps of about 16% and 20% where that window met the wings.
    """
    centres, density, smooth = smooth_profile(turnover, weight, t_star)
    factor = np.ones_like(density)
    nz = density > 0
    factor[nz] = smooth[nz] / density[nz]
    idx = np.clip(bin_index(turnover, bin_edges(t_star)), 0, len(centres) - 1)
    new_weight = weight * factor[idx]
    return new_weight * (weight.sum() / new_weight.sum())


def largest_adjacent_step(turnover: np.ndarray, weight: np.ndarray) -> float:
    """Largest relative change in density between neighbouring £1k bins."""
    _, d = bin_density(turnover, weight, T_STAR)
    return float(np.max(np.abs(d[1:] / d[:-1] - 1.0)))


def build_regenerate_placebo(smooth_hmrc_bands: bool) -> dict:
    """Placebo B: remove target structure near £85k and re-run the generator.

    Both variants drop the OBR near-threshold shape rows. With
    ``smooth_hmrc_bands`` the two counts straddling the threshold
    (``£1_to_Threshold`` and ``£Threshold_to_£150k``) are also replaced by a
    split implied by a SINGLE common per-£1k density over £1-£150k, which
    removes the step in the HMRC target while preserving its total. One full
    generator and calibration run.
    """
    import logging

    import importlib
    import sys

    # The package __init__ binds the *function* `generate` to the name
    # `firm_microsim.generate`; the actual submodule is in sys.modules.
    gen_mod = importlib.import_module("firm_microsim.generate")
    if not hasattr(gen_mod, "load_data"):
        gen_mod = sys.modules["firm_microsim.generate"]
    run_generate = gen_mod.generate
    from firm_microsim.config import Config

    logging.getLogger("firm_microsim").setLevel(logging.ERROR)

    # generate.py does `from .data_loader import ... load_data` into its own
    # namespace, so patch the name as referenced inside the generate module.
    orig_loader_in_gen = gen_mod.load_data

    def patched_load(config):
        data = orig_loader_in_gen(config)
        if smooth_hmrc_bands:
            combined = (data.hmrc_bands["£1_to_Threshold"]
                        + data.hmrc_bands["£Threshold_to_£150k"])
            # Single common density over £1-£150k; threshold at 85.
            dens = combined / 150.0
            data.hmrc_bands = dict(data.hmrc_bands)
            data.hmrc_bands["£1_to_Threshold"] = dens * T_STAR
            data.hmrc_bands["£Threshold_to_£150k"] = dens * (150.0 - T_STAR)
        data.near_threshold_bins = None
        return data

    gen_mod.load_data = patched_load
    try:
        cfg = Config.for_vintage(VINTAGE)
        df = run_generate(cfg, write=False)
    finally:
        gen_mod.load_data = orig_loader_in_gen

    df = df[in_range_mask(df["annual_turnover_k"].to_numpy(), T_STAR)]
    df = df.reset_index(drop=True)
    r = estimate(
        df["annual_turnover_k"].to_numpy(),
        df["weight"].to_numpy(),
        "PLACEBO B2 (OBR, HMRC)" if smooth_hmrc_bands else "PLACEBO B1 (OBR only)",
    )
    return r


def rebuild_placebo_b() -> None:
    """Run both placebo-B builds and store their statistics."""
    rows = []
    for label, smooth in (("PLACEBO B1 (OBR only)", False), ("PLACEBO B2 (OBR, HMRC)", True)):
        r = build_regenerate_placebo(smooth)
        rows.append({"label": label, **{k: (bool(r[k]) if k == "y_R_censored" else float(r[k]))
                                        for k in _STATS}})
    REBUILD_JSON.write_text(json.dumps(
        {"provenance": "rebuilt with this version of the code, on HMRC release "
                       + VINTAGES[VINTAGE]["hmrc_release"], "rows": rows}, indent=2) + "\n")


def main(rebuild: bool = False) -> None:
    print("=" * 78)
    print(f"  PLACEBO BUNCHING TEST  (vintage {VINTAGE}, threshold £{T_STAR:.0f}k)")
    print("=" * 78)

    df = load_firms(VINTAGE)
    t = df["annual_turnover_k"].to_numpy()
    w = df["weight"].to_numpy()

    # --- Control: actual population --------------------------------------
    r_actual = estimate(t, w, "ACTUAL (control)")

    # --- Placebo A: reweight to smooth density across £85k ----------------
    w_placebo = seam_free_weights(t, w)
    r_pa = estimate(t, w_placebo, "PLACEBO A (seam-free)")

    # Diagnostic: density step just below vs just above £85k, before/after,
    # on the estimator's convention (a firm at exactly T* is below it).
    def step(turnover, weight):
        below = (turnover > T_STAR - 5) & (turnover <= T_STAR)
        above = (turnover > T_STAR) & (turnover <= T_STAR + 5)
        db = weight[below].sum() / (5.0 / BIN_WIDTH)
        da = weight[above].sum() / (5.0 / BIN_WIDTH)
        return db, da, (db - da) / da

    db0, da0, st0 = step(t, w)
    db1, da1, st1 = step(t, w_placebo)
    print()
    print("  Density step at £85k (firms per £1k, (80,85] vs (85,90]):")
    print(f"    ACTUAL  : below={db0:,.0f}  above={da0:,.0f}  step={st0:+.1%}")
    print(f"    PLACEBO A: below={db1:,.0f}  above={da1:,.0f}  step={st1:+.1%}")
    print()

    seam0, seam1 = largest_adjacent_step(t, w), largest_adjacent_step(t, w_placebo)

    # --- Placebo B: stored build results (rebuilt only on request) --------
    if rebuild:
        rebuild_placebo_b()
    stored = json.loads(REBUILD_JSON.read_text()) if REBUILD_JSON.exists() else None

    # --- Write results ----------------------------------------------------
    bands = load_data(Config.for_vintage(VINTAGE)).hmrc_bands
    below, above = bands["£1_to_Threshold"], bands["£Threshold_to_£150k"]
    lines = []
    lines.append("PLACEBO BUNCHING TEST — £85k UK VAT threshold (vintage 2023-24)")
    lines.append("=" * 70)
    lines.append("")
    lines.append("Method")
    lines.append("------")
    lines.append(
        "The HMRC turnover-band targets are coarse: one count for <= £85k\n"
        f"(£1_to_Threshold = {below:,.0f}) and one for £85k-£150k\n"
        f"(£Threshold_to_£150k = {above:,.0f}). Their average per-£1k densities differ\n"
        f"({below / T_STAR:,.0f} vs {above / (150.0 - T_STAR):,.0f} firms/£1k), so the calibration target ITSELF contains a\n"
        "density step at exactly £85k. The generator has no firm location-choice,\n"
        "so any density discontinuity is inherited from this target.\n"
    )
    lines.append(
        "PLACEBO A (seam-free reweight): rescale the existing synthetic firms'\n"
        "weights so the per-£1k density follows one smooth log-quadratic profile\n"
        "over the whole estimation range (20k,140k], fitted on the wings\n"
        "(|y-85|>20k). Every bin is moved to the profile, so there is no seam.\n"
        "Total mass is preserved. No regeneration.\n"
    )
    lines.append(
        "PLACEBO B (regenerate): full generator + calibration with target\n"
        "structure near £85k removed. B1 drops the OBR near-threshold shape rows\n"
        "only. B2 also replaces the two HMRC band counts straddling £85k with a\n"
        "split implied by one common per-£1k density. A row that made both\n"
        "changes and has no B1 beside it does not separate the two sources.\n"
    )
    lines.append("")
    lines.append("Results")
    lines.append("-------")
    hdr = (f"{'population':<26s} {'b':>9s} {'E':>12s} {'E_net':>12s} "
           f"{'b_llat':>8s} {'y_R':>7s}")
    lines.append(hdr)
    lines.append("-" * len(hdr))
    table = [("ACTUAL (control)", r_actual), ("PLACEBO A (seam-free)", r_pa)]
    if stored:
        table += [(row["label"], row) for row in stored["rows"]]
    for label, r in table:
        lines.append(
            f"{label:<26s} {r['b']:>+9.4f} {r['E']:>12,.0f} "
            f"{r['E_net']:>+12,.0f} {r['b_llat']:>+8.3f} {r['y_R']:>7.2f}"
            + (" censored" if r["y_R_censored"] else "")
        )
    if stored:
        lines.append(f"Placebo B: {stored['provenance']}.")
    lines.append("")
    lines.append(
        f"Density step at £85k ((80,85] vs (85,90] per £1k):\n"
        f"  ACTUAL   below={db0:,.0f} above={da0:,.0f} step={st0:+.1%}\n"
        f"  PLACEBO A below={db1:,.0f} above={da1:,.0f} step={st1:+.1%}\n"
        f"Largest change between neighbouring £1k bins: actual {seam0:.1%}, "
        f"Placebo A {seam1:.1%}.\n"
    )

    out = RESULTS_DIR / "placebo_bunching.txt"
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}")


def cli(argv: list[str] | None = None) -> None:
    """Console entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild", action="store_true",
        help="run the two placebo-B builds first (two full population builds)",
    )
    main(rebuild=parser.parse_args(argv).rebuild)


if __name__ == "__main__":
    cli()
