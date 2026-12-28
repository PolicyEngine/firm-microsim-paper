#!/usr/bin/env python3
"""Recompute the paper's static VAT accounting with policyengine-uk's firm rules.

The synthetic firms with turnover of GBP50,000 to GBP150,000 are given to the
VAT rules of policyengine-uk, an independent encoding of the VAT Act 1994, and
the two sides are compared firm by firm and in weighted totals: registration,
deregistration, taxable turnover, input VAT, net VAT and the static cost of
moving the threshold. The paper side is the package's own code
(``StaticVATModel``), not a copy of it.

This checks rule logic only. Both sides use the same synthetic firms and
weights, so agreement says nothing about the data or about the costings.

The engine's firm rules are an unmerged draft (PolicyEngine/policyengine-uk
PR #3738), read at a pinned commit. To run it from public repositories:

    git clone https://github.com/PolicyEngine/policyengine-uk
    git -C policyengine-uk fetch origin ecc84552e501601a71647f4ce5f1bd5ed25678cb
    git -C policyengine-uk checkout --detach ecc84552e501601a71647f4ce5f1bd5ed25678cb
    git clone https://github.com/PolicyEngine/policyengine-core
    git -C policyengine-core fetch origin dfe6c1fa4843f69d5cdd52f9ffbc09c47c9ca5a0
    git -C policyengine-core checkout --detach dfe6c1fa4843f69d5cdd52f9ffbc09c47c9ca5a0
    (cd policyengine-uk && uv sync)
    policyengine-uk/.venv/bin/python scripts/engine_crosscheck.py \\
        --pe-uk-path policyengine-uk --core-path policyengine-core

The two populations must be in ``--data-dir`` first (``make reproduce``, or the
two ``firm-microsim`` builds). It is not part of ``make reproduce`` and its
dependencies are not in this repository's lock file.

Writes results/engine_crosscheck.txt and results/engine_crosscheck_provenance.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

PE_UK_COMMIT = "ecc84552e501601a71647f4ce5f1bd5ed25678cb"
PE_UK_PR = 3738
CORE_COMMIT = "dfe6c1fa4843f69d5cdd52f9ffbc09c47c9ca5a0"  # pinned in PE_UK_COMMIT's pyproject

WINDOW_K = (50.0, 150.0)  # firms loaded, GBP thousand at the data year
DATA_YEAR = {"2023-24": 2023, "2024-25": 2024}
THRESHOLD = "gov.hmrc.vat.registration.threshold"
DEREG_THRESHOLD = "gov.hmrc.vat.registration.deregistration_threshold"

TOL_FIRM = 2.0  # GBP a firm: the engine stores money in single precision
TOL_BASE = 1e-4  # share of the weighted total
TOL_COST_M = 0.5  # GBP million, each costing row

OUTPUTS = (
    "firm_vat_registered",
    "firm_vat_taxable_turnover",
    "firm_recoverable_input_vat",
    "firm_vat",
)


def git(path: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(path), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def check_pin(path: Path, commit: str, package: str) -> None:
    """Stop unless ``path`` is a clean checkout of ``commit``."""
    head = git(path, "rev-parse", "HEAD")
    if head != commit:
        raise SystemExit(f"{package} checkout is at {head}, not the pinned {commit}")
    if changed := git(path, "status", "--porcelain", "--untracked-files=no"):
        raise SystemExit(f"{package} checkout has local changes:\n{changed}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------
# Paper side
# --------------------------------------------------------------------------
def load_models(data_dir: Path) -> tuple[dict, dict]:
    """The paper's static model for each vintage, whole and cut to the window.

    The cut model is the paper's class with ``firms`` limited to in-frame rows
    in the window, plus the input column, which the class does not read.
    """
    from firm_microsim.static import model as static

    static.SYNTHETIC_DATA_DIR = data_dir
    full, cut = {}, {}
    for vintage in DATA_YEAR:
        whole = static.StaticVATModel(vintage)
        extra = pd.read_csv(
            data_dir / f"synthetic_firms_{vintage}.csv",
            usecols=["annual_input_k", "in_frame"],
        )
        keep = (
            extra["in_frame"].astype(bool)
            & whole.firms["annual_turnover_k"].between(*WINDOW_K)
        ).to_numpy()
        part = static.StaticVATModel.__new__(static.StaticVATModel)
        part.vintage, part.data_threshold = vintage, whole.data_threshold
        part.firms = whole.firms[keep].reset_index(drop=True)
        part.firms["annual_input_k"] = extra["annual_input_k"].to_numpy()[keep]
        full[vintage], cut[vintage] = whole, part
    return full, cut


class Case:
    """One vintage aged to one year, with the paper's status flags."""

    def __init__(self, model, growth: float) -> None:
        self.model = model
        self.aged = model._aged(growth)
        self.y = self.aged["turnover"].to_numpy()
        self.liab = self.aged["liab"].to_numpy()
        self.w = self.aged["weight"].to_numpy()
        self.scope = self.aged["scope"].to_numpy()
        self.voluntary = self.aged["voluntary"].to_numpy()
        self.mandatory = self.aged["mandatory"].to_numpy()
        self.registered0 = self.voluntary | self.mandatory
        self.input_vat = 0.20 * model.firms["annual_input_k"].to_numpy() * 1000.0 * growth

    def paper(self, threshold: float, gap: float, **kw) -> np.ndarray:
        return self.model._registered(self.aged, threshold, gap=gap, **kw).to_numpy()

    def flags(self, mapping: str) -> tuple[np.ndarray, np.ndarray]:
        """(voluntarily registered, liable last year) under a mapping.

        ``headline``: the paper's convention. A data-year voluntary registrant
        keeps the flag only until its aged turnover exceeds the data-year
        threshold; every data-year registrant above that counts as having been
        liable. ``kept``: the voluntary flag stays whatever the turnover, the
        paper's fixed-preference sensitivity.
        """
        if mapping == "headline":
            below = self.y <= self.model.data_threshold
            return self.voluntary & below, self.registered0 & ~below
        if mapping == "kept":
            return self.voluntary, self.registered0
        raise ValueError(mapping)


# --------------------------------------------------------------------------
# Engine side
# --------------------------------------------------------------------------
class Engine:
    """policyengine-uk's firm VAT rules, run on firms in chunks.

    Building the tax system takes far longer than the firm rules, so one
    simulation of ``chunk`` firms serves every run: each run writes the firms'
    inputs and the two thresholds for its year, clears what was calculated and
    calculates again. The last chunk is filled up with firms without supplies.
    """

    def __init__(self, chunk: int) -> None:
        from policyengine_uk import Simulation
        from policyengine_uk.data import UKSingleYearDataset

        self.chunk, self.runs, self.start = chunk, 0, time.time()
        # The dataset class needs a household; one adult who plays no part.
        self.sim = Simulation(
            dataset=UKSingleYearDataset(
                person=pd.DataFrame(
                    {"person_id": [1], "person_benunit_id": [1],
                     "person_household_id": [1], "age": [40],
                     "employment_income": [0.0]}
                ),
                benunit=pd.DataFrame({"benunit_id": [1]}),
                household=pd.DataFrame(
                    {"household_id": [1], "household_weight": [1.0], "region": "LONDON",
                     "rent": 0.0, "tenure_type": "OWNED_OUTRIGHT", "council_tax": 0.0}
                ),
                fiscal_year=min(DATA_YEAR.values()),
                firm=pd.DataFrame({"firm_id": np.arange(chunk)}),
            )
        )
        self.own: dict[int, tuple[float, float]] = {}
        self.read_back = (0.0, 0.0)
        print(f"[{time.time() - self.start:6.0f}s] engine built", flush=True)

    def _thresholds(self, year: int) -> tuple[float, float]:
        p = self.sim.tax_benefit_system.parameters(str(year)).gov.hmrc.vat
        if abs(float(p.standard_rate) - 0.20) > 1e-9:
            raise SystemExit(f"standard rate is {p.standard_rate}, not 20%")
        return (float(p.registration.threshold), float(p.registration.deregistration_threshold))

    def _set_thresholds(self, year: int, values: tuple[float, float]) -> None:
        system = self.sim.tax_benefit_system
        for path, value in zip((THRESHOLD, DEREG_THRESHOLD), values):
            system.parameters.get_child(path).update(period=f"year:{year}:1", value=float(value))
        system.reset_parameter_caches()

    def run(self, year, case, flags, thresholds=None, rows=None) -> dict[str, np.ndarray]:
        """Engine outputs for ``rows`` of ``case`` (all by default).

        ``thresholds`` is (registration, deregistration) in GBP; None uses the
        engine's own values for the year.
        """
        self.own.setdefault(year, self._thresholds(year))
        wanted = tuple(map(float, thresholds or self.own[year]))
        if self._thresholds(year) != wanted:
            self._set_thresholds(year, wanted)
        self.read_back = self._thresholds(year)
        if self.read_back != wanted:
            raise SystemExit(f"the engine did not take the thresholds: {self.read_back}")

        voluntary, liable = flags
        rows = np.arange(len(case.y)) if rows is None else rows
        parts = {name: [] for name in OUTPUTS}
        for lo in range(0, len(rows), self.chunk):
            r = rows[lo : lo + self.chunk]
            scope = case.scope[r]
            inputs = {
                "firm_standard_rated_supplies": np.where(scope, case.y[r], 0.0),
                "firm_exempt_supplies": np.where(scope, 0.0, case.y[r]),
                "firm_input_vat": case.input_vat[r],
                "firm_vat_voluntarily_registered": voluntary[r] & scope,
                "firm_liable_to_be_vat_registered_last_year": liable[r] & scope,
            }
            for name, value in inputs.items():
                full = np.zeros(self.chunk, dtype=value.dtype)
                full[: len(r)] = value
                self.sim.set_input(name, year, full)
            self.sim.reset_calculations()
            got = {name: np.asarray(self.sim.calculate(name, year)) for name in OUTPUTS}
            # The run read these firms, and only the rules under test are active.
            supplies = inputs["firm_standard_rated_supplies"].astype(np.float32)
            if not np.array_equal(got["firm_vat_taxable_turnover"][: len(r)], supplies):
                raise SystemExit("the engine's taxable turnover is not the supplies given")
            for name in ("firm_uses_flat_rate_scheme", "firm_import_vat",
                         "firm_vat_bad_debt_relief"):
                if np.any(np.asarray(self.sim.calculate(name, year))):
                    raise SystemExit(f"{name} is active; the check assumes it is not")
            for name in OUTPUTS:
                parts[name].append(got[name][: len(r)].copy())
        self.runs += 1
        print(f"[{time.time() - self.start:6.0f}s] engine {year} "
              f"{self.read_back} {len(rows):,} firms", flush=True)
        return {k: (np.concatenate(v) if v else np.array([])).astype(
                    bool if k == "firm_vat_registered" else float)
                for k, v in parts.items()}


# --------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------
CAUSES = {
    "at_registration_threshold": "turnover exactly at the registration threshold",
    "at_deregistration_threshold": "turnover exactly at the deregistration threshold",
    "at_data_year_threshold": "voluntary, turnover exactly at the data-year threshold",
    "single_precision": "within the engine's single-precision rounding of a threshold",
    "unexplained": "UNEXPLAINED",
}


def causes(case, differ, threshold, dereg) -> dict[str, int]:
    """Firms whose registration differs, by the named cause."""
    y = case.y[differ]
    stored = y.astype(np.float32).astype(float)
    rounding = ((stored > threshold) != (y > threshold)) | ((stored > dereg) != (y > dereg))
    at_t, at_d = y == threshold, y == dereg
    at_0 = case.voluntary[differ] & (y == case.model.data_threshold) & ~at_t & ~at_d
    counts = {
        "at_registration_threshold": at_t,
        "at_deregistration_threshold": at_d & ~at_t,
        "at_data_year_threshold": at_0,
        "single_precision": rounding & ~at_t & ~at_d & ~at_0,
    }
    known = np.logical_or.reduce(list(counts.values()))
    counts["unexplained"] = ~known
    return {name: int(mask.sum()) for name, mask in counts.items()}


def compare(case, paper_reg, engine, threshold, dereg) -> dict:
    """Firm-by-firm registration and VAT for one threshold."""
    reg = engine["firm_vat_registered"]
    differ = paper_reg != reg
    both = paper_reg & reg
    gap = np.abs(engine["firm_vat"] - np.where(paper_reg, case.liab, 0.0))[~differ]
    return {
        "firms_compared": int(len(reg)),
        "registration_differs": int(differ.sum()),
        "causes": causes(case, differ, threshold, dereg),
        "max_vat_gap_gbp": float(gap.max(initial=0.0)),
        "firms_over_tolerance": int((gap > TOL_FIRM).sum()),
        "registered_both": int(both.sum()),
    }


def revenue_m(case, vat) -> float:
    return float((case.w * vat).sum() / 1e6)


def edge_probe(model, engine: Engine) -> list[dict]:
    """Four made-up firms at the thresholds' edges, on both sides.

    The synthetic data hold almost no firm exactly at a threshold, so this
    shows which inequality each side uses. Thresholds GBP90,000 and GBP88,000.
    """
    rows = [("at the registration threshold, not registered before", 90_000.0, False),
            ("GBP1 above it, not registered before", 90_001.0, False),
            ("at the deregistration threshold, liable before", 88_000.0, True),
            ("GBP1 above it, liable before", 88_001.0, True)]
    probe = type(model).__new__(type(model))
    probe.vintage, probe.data_threshold = "2023-24", 85_000.0
    turnover = np.array([r[1] for r in rows])
    liable = np.array([r[2] for r in rows])
    probe.firms = pd.DataFrame({
        "annual_turnover_k": turnover / 1000.0, "vat_liability_k": 0.2 * turnover / 1000.0,
        "weight": 1.0, "vat_scope": True, "vat_registered": liable,
        "voluntary": False, "mandatory": liable, "annual_input_k": 0.0})
    case = Case(probe, 1.0)
    ours = case.paper(90_000.0, 2_000.0)
    theirs = engine.run(2024, case, case.flags("headline"))["firm_vat_registered"]
    return [{"firm": r[0], "turnover": r[1], "paper": bool(a), "engine": bool(b)}
            for r, a, b in zip(rows, ours, theirs)]


def run_checks(full: dict, cut: dict, engine: Engine) -> dict:
    from firm_microsim.static.model import (
        DEREGISTRATION_GAP as GAP, FISCAL_YEARS, SWEEP_THRESHOLDS)

    res: dict = {"window_k": list(WINDOW_K), "data_year": {}, "raise_to_100k": {},
                 "sweep": [], "anchor": []}
    seen = []  # every firm-level comparison

    def pair(year, case, flags, threshold, dereg, paper_reg, own=False):
        out = engine.run(year, case, flags, None if own else (threshold, dereg))
        if engine.read_back != (threshold, dereg):
            raise SystemExit(f"engine thresholds {engine.read_back} for {year}, "
                             f"expected {(threshold, dereg)}")
        seen.append({"year": year, "threshold": threshold, "deregistration": dereg,
                     **compare(case, paper_reg, out, threshold, dereg)})
        return out

    # Checks 1-3: the data year, with the engine's own thresholds.
    base = {}
    for vintage, year in DATA_YEAR.items():
        case = Case(cut[vintage], 1.0)
        t0 = cut[vintage].data_threshold
        flags = case.flags("headline")
        paper_reg = case.paper(t0, GAP)
        stored = cut[vintage].firms
        out = pair(year, case, flags, t0, t0 - GAP, paper_reg, own=True)
        flag_reg = (pd.Series(case.registered0) & case.scope).to_numpy()
        above = case.scope & (case.y > t0)
        reg = out["firm_vat_registered"]
        both = reg & paper_reg
        res["data_year"][vintage] = {
            "engine_year": year, "threshold": t0, "firms_loaded": int(len(stored)),
            "firms_in_scope": int(case.scope.sum()),
            "registered_flag_vs_paper_rule": int((flag_reg != paper_reg).sum()),
            "registered_weighted": {"paper": float(case.w[paper_reg].sum()),
                                    "engine": float(case.w[reg].sum())},
            "taxable_turnover_m": {
                "paper": float((case.w * case.y)[case.scope].sum() / 1e6),
                "engine": float((case.w * out["firm_vat_taxable_turnover"]).sum() / 1e6),
                "max_gap_gbp": float(np.abs(
                    out["firm_vat_taxable_turnover"] - np.where(case.scope, case.y, 0)).max()),
                "out_of_scope": float((case.w * case.y)[~case.scope].sum() / 1e6)},
            "input_vat_registered_m": {
                "paper": float((case.w * case.input_vat)[both].sum() / 1e6),
                "engine": float((case.w * out["firm_recoverable_input_vat"])[both].sum() / 1e6),
                "max_gap_gbp": float(np.abs(
                    out["firm_recoverable_input_vat"] - case.input_vat)[both].max())},
            "net_vat_registered_m": {
                "paper": revenue_m(case, np.where(paper_reg, case.liab, 0.0)),
                "engine": revenue_m(case, out["firm_vat"])},
            "net_vat_above_threshold_m": {
                "paper": revenue_m(case, np.where(above, case.liab, 0.0)),
                "engine": revenue_m(case, np.where(case.y > t0, out["firm_vat"], 0.0))},
        }
        base[vintage] = (case, flags, out, paper_reg)

    # Check 4: raise to GBP100,000 on the 2023-24 vintage, unaged.
    case, flags, before, paper_before = base["2023-24"]
    whole = full["2023-24"]
    df = whole._aged(1.0)
    for label, gap in (("whole_band", 0.0), ("statutory_gap", GAP)):
        paper_reg = case.paper(100_000.0, gap)
        out = pair(2023, case, flags, 100_000.0, 100_000.0 - gap, paper_reg)
        res["raise_to_100k"][label] = {
            "paper_all_firms_m": (whole._revenue(df, 100_000.0, gap=gap)
                                  - whole._revenue(df, whole.data_threshold)) / 1e6,
            "paper_m": revenue_m(case, case.liab * (paper_reg.astype(int) - paper_before)),
            "engine_m": revenue_m(case, out["firm_vat"] - before["firm_vat"]),
            **released(case, paper_before, paper_reg, before, out)}

    # Check 5: the sweep on the 2024-25 vintage, 2025-26, against GBP90,000.
    part = cut["2024-25"]
    case = Case(part, part._growth("2025-26"))
    flags = case.flags("headline")
    paper_all = full["2024-25"].threshold_sweep(year="2025-26")
    t0 = part.data_threshold
    paper_before = case.paper(t0, GAP)
    before = pair(2025, case, flags, t0, t0 - GAP, paper_before, own=True)
    for t, row in zip(SWEEP_THRESHOLDS, paper_all["revenue_change_m"]):
        paper_reg = case.paper(float(t), GAP)
        out = before if t == t0 else pair(2025, case, flags, float(t), t - GAP, paper_reg)
        new = paper_reg & ~paper_before
        res["sweep"].append({
            "threshold": t, "paper_all_firms_m": float(row),
            "paper_m": revenue_m(case, case.liab * (paper_reg.astype(int) - paper_before)),
            "engine_m": revenue_m(case, out["firm_vat"] - before["firm_vat"]),
            "newly_registered_value_effect_m": -revenue_m(case, np.where(new, case.y, 0.0)) / 30,
            **released(case, paper_before, paper_reg, before, out)})

    # Check 6: the anchor, each year, under three status mappings.
    part = cut["2023-24"]
    headline = full["2023-24"].anchor_reform()["policyengine_impact_m"]
    kept = full["2023-24"].anchor_reform(retain_voluntary=True)["policyengine_impact_m"]
    # ASSUMPTION: liability before the data year is not observed. ``statutory``
    # takes no registrant at or below the data-year threshold to have ever been
    # liable; ``statutory_all`` takes every one of them to have been. One year
    # of data cannot say which is right, so both are run.
    start = {"statutory": part.firms["mandatory"].to_numpy(),
             "statutory_all": (part.firms["mandatory"] | part.firms["voluntary"]).to_numpy()}
    was_liable = {(name, side): flag for name, flag in start.items()
                  for side in ("baseline", "policy")}
    for i, fy in enumerate(FISCAL_YEARS):
        year = int(fy["year"][:4])
        case = Case(part, part._growth(fy["year"]))
        flags = case.flags("headline")
        line = {"year": fy["year"], "baseline": fy["baseline"], "policy": fy["policy"],
                "paper_headline_all_firms_m": float(headline[i]),
                "paper_kept_all_firms_m": float(kept[i])}
        totals = {}
        for side in ("baseline", "policy"):
            t = float(fy[side])
            d = t - GAP
            paper_reg = case.paper(t, GAP)
            out = pair(year, case, flags, t, d, paper_reg, own=side == "policy")
            totals["paper", side] = paper_reg
            totals["headline", side] = out
            variants = {"kept": case.flags("kept"),
                        # Paras 1 and 4 followed year by year from each start.
                        **{name: (flags[0], was_liable[name, side]) for name in start}}
            for name, (vol, liable) in variants.items():
                rows = np.flatnonzero(
                    case.scope & ((vol != flags[0]) | (liable != flags[1])))
                got = engine.run(year, case, (vol, liable), (t, d), rows)
                vat = out["firm_vat"].copy()
                vat[rows] = got["firm_vat"]
                reg = out["firm_vat_registered"].copy()
                reg[rows] = got["firm_vat_registered"]
                totals[name, side] = {"firm_vat": vat, "firm_vat_registered": reg}
            seen[-1]["kept_vs_paper"] = int(
                (totals["kept", side]["firm_vat_registered"]
                 != case.paper(t, GAP, retain_voluntary=True)).sum())
            # Paragraphs 1 and 4, year by year: liable above the threshold, or
            # still liable from last year above the deregistration threshold.
            for name in start:
                now = case.scope & ((case.y > t) | (was_liable[name, side] & (case.y > d)))
                status = totals[name, side]["firm_vat_registered"]
                off = status != (now | (flags[0] & case.scope))
                seen[-1][f"{name}_path"] = causes(case, off, t, d)
                was_liable[name, side] = now
        for name in ("headline", "kept", *start):
            line[f"engine_{name}_m"] = revenue_m(
                case, totals[name, "policy"]["firm_vat"] - totals[name, "baseline"]["firm_vat"])
        # Statutory less headline, by the firm's status at the data year.
        extra = sum(sign * (totals["statutory", side]["firm_vat"]
                            - totals["headline", side]["firm_vat"])
                    for sign, side in ((1, "policy"), (-1, "baseline")))
        line["statutory_less_headline_voluntary_m"] = revenue_m(case, extra * case.voluntary)
        line["statutory_less_headline_mandatory_m"] = revenue_m(case, extra * case.mandatory)
        line["paper_m"] = revenue_m(
            case, case.liab * (totals["paper", "policy"].astype(int) - totals["paper", "baseline"]))
        line.update(released(case, totals["paper", "baseline"], totals["paper", "policy"],
                             totals["headline", "baseline"], totals["headline", "policy"]))
        line["statutory_released_firms"] = float(case.w[
            totals["statutory", "baseline"]["firm_vat_registered"]
            & ~totals["statutory", "policy"]["firm_vat_registered"]].sum())
        res["anchor"].append(line)
    res["comparisons"] = seen
    res["edge_probe"] = edge_probe(full["2023-24"], engine)
    return res


def released(case, paper_before, paper_after, before, after) -> dict:
    """Deregistration: weighted firms leaving the register on each side."""
    ours = paper_before & ~paper_after
    theirs = before["firm_vat_registered"] & ~after["firm_vat_registered"]
    return {"released_paper": float(case.w[ours].sum()),
            "released_engine": float(case.w[theirs].sum()),
            "released_differs": int((ours != theirs).sum())}


def verdicts(res: dict) -> dict[str, dict]:
    """The six checks of the plan, each with its pass rule."""
    data = [c for c in res["comparisons"]]
    first = {v: d for v, d in res["data_year"].items()}
    unexplained = sum(c["causes"]["unexplained"] for c in data)
    over = sum(c["firms_over_tolerance"] for c in data)
    worst_base = max(
        abs(d["net_vat_above_threshold_m"]["engine"] / d["net_vat_above_threshold_m"]["paper"] - 1)
        for d in first.values())

    def cost(rows, paper, engine):
        return max(abs(r[paper] - r[engine]) for r in rows)

    raise_gap = cost(res["raise_to_100k"].values(), "paper_all_firms_m", "engine_m")
    sweep_gap = cost(res["sweep"], "paper_all_firms_m", "engine_m")
    anchor_gap = cost(res["anchor"], "paper_headline_all_firms_m", "engine_headline_m")
    kept_gap = cost(res["anchor"], "paper_kept_all_firms_m", "engine_kept_m")
    differ = sum(c["registration_differs"] for c in data)
    checks = {
        "1 registration": (unexplained == 0,
            f"{differ} firm-level differences in {len(data)} comparisons, {unexplained} unexplained"),
        "2 net VAT by firm": (over == 0,
            f"largest gap GBP{max(c['max_vat_gap_gbp'] for c in data):.4f}, tolerance GBP{TOL_FIRM:.0f}"),
        "3 net VAT above the threshold": (worst_base <= TOL_BASE,
            f"largest relative gap {worst_base:.7%}, tolerance {TOL_BASE:.2%}"),
        "4 raise to GBP100,000": (raise_gap <= TOL_COST_M,
            f"largest gap GBP{raise_gap:.4f}m, tolerance GBP{TOL_COST_M}m"),
        "5 threshold sweep": (sweep_gap <= TOL_COST_M,
            f"largest gap GBP{sweep_gap:.4f}m over {len(res['sweep'])} rows"),
        "6 anchor, paper's status convention": (max(anchor_gap, kept_gap) <= TOL_COST_M,
            f"largest gap GBP{anchor_gap:.4f}m (headline), GBP{kept_gap:.4f}m (voluntary kept)"),
    }
    return {k: {"pass": bool(ok), "detail": text} for k, (ok, text) in checks.items()}


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def report(res: dict, prov: dict) -> str:
    out: list[str] = []
    W = out.append
    rule = "-" * 78
    W("ENGINE CROSS-CHECK: STATIC VAT ACCOUNTING RECOMPUTED BY POLICYENGINE-UK")
    W("=" * 78)
    W(f"Engine : policyengine-uk {PE_UK_COMMIT}")
    W(f"         (PR #{PE_UK_PR}, an unmerged draft on {prov['date']})")
    W(f"Core   : policyengine-core {CORE_COMMIT}")
    W("Firms  : in-frame synthetic firms with data-year turnover of GBP50,000 to GBP150,000")
    for vintage, d in prov["populations"].items():
        W(f"         {vintage}: {d['firms_loaded']:,} rows, file SHA-256 {d['sha256'][:16]}...")
    W("Money in GBP million, weighted, unless a line says otherwise.")
    W("")
    W("What this does not show")
    W(rule)
    for line in (
        "- It checks rule logic. It does not validate the data or the costings: both",
        "  sides use the same synthetic firms, inputs and weights.",
        "- It says nothing about behaviour, or about HMRC's costing.",
        "- The engine's firm rules are an unmerged draft.",
        "- The taper and the reduced-rate band are not law and are not checked.",
        "- The flat rate scheme, partial exemption, margin schemes, zero and reduced",
        "  rates and imports are not exercised: the synthetic firms have no such inputs.",
        "- Only the firms above are loaded, so the paper's full VAT base is not recomputed.",
    ):
        W(line)
    W("")
    W("Checks")
    W(rule)
    for name, v in prov["checks"].items():
        W(f"  {'PASS' if v['pass'] else 'FAIL'}  {name}: {v['detail']}")
    W("")
    W("Data year, engine's own thresholds")
    W(rule)
    for vintage, d in res["data_year"].items():
        W(f"  {vintage}, threshold GBP{d['threshold']:,.0f}"
          f" ({d['firms_in_scope']:,} of {d['firms_loaded']:,} rows in scope)")
        r = d["registered_weighted"]
        W(f"    {'registered firms (weighted)':<40}{r['paper']:>16,.1f}{r['engine']:>16,.1f}")
        for key, label in (("taxable_turnover_m", "taxable turnover"),
                           ("input_vat_registered_m", "input VAT, registered firms"),
                           ("net_vat_registered_m", "net VAT, registered firms"),
                           ("net_vat_above_threshold_m", "net VAT, above the threshold")):
            r = d[key]
            W(f"    {label:<40}{r['paper']:>16,.3f}{r['engine']:>16,.3f}")
    W("    (columns: paper, engine)")
    W("")
    W("Raise to GBP100,000, 2023-24 vintage, unaged")
    W(rule)
    W(f"  {'':<34}{'paper':>10}{'engine':>10}{'firms leaving: paper':>23}")
    for key, label in (("whole_band", "deregistration at GBP100,000"),
                       ("statutory_gap", "deregistration at GBP98,000")):
        r = res["raise_to_100k"][key]
        W(f"  {label:<34}{r['paper_all_firms_m']:>10.1f}{r['engine_m']:>10.1f}"
          f"{r['released_paper']:>14,.0f} / {r['released_engine']:,.0f} engine")
    W("")
    W("Threshold sweep, 2024-25 vintage, 2025-26, against GBP90,000")
    W(rule)
    W(f"  {'threshold':>10}{'paper':>12}{'engine':>12}{'leaving: paper':>16}{'engine':>10}")
    for r in res["sweep"]:
        W(f"  {r['threshold']:>10,}{r['paper_all_firms_m']:>12.3f}{r['engine_m']:>12.3f}"
          f"{r['released_paper']:>16,.0f}{r['released_engine']:>10,.0f}")
    W("")
    W("Anchor: GBP90,000 against the counterfactual path, 2023-24 vintage")
    W(rule)
    W(f"  {'':<9}{'headline':>20}{'voluntary kept':>20}{'every firm free':>20}")
    W(f"  {'':<49}{'to leave has left':>20}")
    W(f"  {'year':<9}{'paper':>10}{'engine':>10}{'paper':>10}{'engine':>10}{'engine':>20}")
    for r in res["anchor"]:
        W(f"  {r['year']:<9}{r['paper_headline_all_firms_m']:>10.1f}{r['engine_headline_m']:>10.1f}"
          f"{r['paper_kept_all_firms_m']:>10.1f}{r['engine_kept_m']:>10.1f}"
          f"{r['engine_statutory_m']:>20.1f}")
    W("  Firms leaving (weighted), headline: " + ", ".join(
        f"{r['released_paper']:,.0f}" for r in res["anchor"]))
    W("  Firms leaving (weighted), last column: " + ", ".join(
        f"{r['statutory_released_firms']:,.0f}" for r in res["anchor"]))
    for key, text in (("voluntary", "voluntary at the data year"),
                      ("mandatory", "above the threshold at the data year")):
        W(f"  Last column less headline, firms {text}: " + ", ".join(
            f"{r[f'statutory_less_headline_{key}_m']:+.1f}" for r in res["anchor"]))
    W("  The last column is one end of a range, not the Act applied to the data (see below).")
    W("")
    W("  Every firm free to leave has left, under both histories before the data year:")
    W(f"  {'year':<9}{'none ever liable':>20}{'all had been liable':>22}")
    for r in res["anchor"]:
        W(f"  {r['year']:<9}{r['engine_statutory_m']:>20.1f}{r['engine_statutory_all_m']:>22.1f}")
    W("  'None' and 'all' refer to registrants at or below the threshold at the data year.")
    W("")
    W("Differences and what the law says (VATA 1994; Sch. = Schedule 1)")
    W(rule)
    total = {c: sum(x["causes"][c] for x in res["comparisons"]) for c in CAUSES}
    W("  Made-up firms at the edges, thresholds GBP90,000 and GBP88,000: registered?")
    for r in res["edge_probe"]:
        W(f"    {r['firm']:<54}paper {'yes' if r['paper'] else 'no':<5}"
          f"engine {'yes' if r['engine'] else 'no'}")
    for name, text in CAUSES.items():
        W(f"  {total[name]:>3} firm-level registration differences: {text}")
    agree = all(r["paper"] == r["engine"] for r in res["edge_probe"])
    W("  Inequality. " + ("Both sides follow the law" if agree else "The law supports the engine")
      + ": a trader must register when")
    for line in (
        "    supplies have 'exceeded' the threshold (Sch. para 1(1)(a)) and ceases to be",
        "    liable when they 'will not exceed' the lower one (para 4(1)). A firm exactly at",
        "    either amount is not held registered, and one that registered by choice there",
        "    was never liable.",
        "  Single precision. Not a legal difference. The engine stores money in 32 bits.",
        "  Firms free to leave in an earlier year. A REAL DISAGREEMENT, in the anchor from",
        "    2025-26 on. Most firms the paper holds between GBP88,000 and GBP90,000 in 2025-26",
        "    had supplies of GBP88,000 or less in 2024-25. A liable trader ceased to be liable",
        "    then (para 4(1)); one registered by choice (para 9) was not liable. Either could",
        "    cancel on request (para 13(1), subject to 13(4) and (6)), and once off the",
        "    register must return only when supplies exceed GBP90,000 (para 1(1)). The paper",
        "    counts these firms as leaving in 2024-25 and as registered again in 2025-26.",
        "    The last column follows paras 1 and 4 year by year and takes every firm free",
        "    to leave to have left. Cancellation is on request, so for this group it is one",
        "    end of a range. The headline is the other end: all of them on the register.",
        "    ASSUMPTION that one year of data cannot test: no registrant at or below the",
        "    data-year threshold had ever been liable. The second table also gives the",
        "    opposite case. Past liability does not explain the gap to the headline in",
        "    2025-26; whether firms that left are back on the register does.",
        "    The first four columns feed the engine the paper's convention, so their",
        "    agreement does not test that convention.",
        "  Menu row. The raise to GBP100,000 moves the deregistration threshold to",
        "    GBP100,000 too. The Act sets the two amounts separately (paras 1 and 4); by",
        "    order they have been GBP2,000 apart since April 2010. The second row keeps",
        "    that gap. It is a convention of the reform, not a reading of current law.",
        "",
        "Conventions both sides share, which this check cannot test",
        rule,
        "  Release. A firm that may leave is taken to leave. In law cancellation is on",
        "    request (para 13(1)); how many firms would ask is not modelled.",
        "  Timing. One year's turnover stands in for the rolling 12-month test, the 30-day",
        "    test and the forward look of paras 1 and 4.",
        "  Out-of-scope firms are entered as making exempt supplies only (s.4(2), s.31).",
        "    The engine then gives them no taxable turnover and does not register them.",
        "  Input VAT is credited to registered firms only (ss.24 to 26). The engine also",
        "    reports what an unregistered firm could recover; that figure is not compared.",
        "  Value of supplies of a firm newly brought in by a cut. Both sides charge 20% on",
        "    top of its turnover. Its turnover carried no VAT, so if customer prices do not",
        "    change the value is the receipts less VAT (s.19(2)) and the VAT is one sixth.",
    ):
        W(line)
    W("    Effect of that on the cut rows, not included above: " + ", ".join(
        f"{r['threshold'] // 1000}k {r['newly_registered_value_effect_m']:+.1f}"
        for r in res["sweep"] if r["threshold"] < 90_000))
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pe-uk-path", type=Path, required=True,
                        help="policyengine-uk checkout at the pinned commit")
    parser.add_argument("--core-path", type=Path, required=True,
                        help="policyengine-core checkout at the pinned commit")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "synthetic")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--chunk", type=int, default=250_000, help="firms calculated at a time")
    parser.add_argument("--population", default="as built by this checkout",
                        help="one line saying which build the populations come from")
    args = parser.parse_args(argv)

    paths = {"policyengine_uk": args.pe_uk_path.resolve(),
             "policyengine_core": args.core_path.resolve()}
    check_pin(paths["policyengine_uk"], PE_UK_COMMIT, "policyengine-uk")
    check_pin(paths["policyengine_core"], CORE_COMMIT, "policyengine-core")
    sys.path[:0] = [str(paths["policyengine_uk"]), str(paths["policyengine_core"]),
                    str(ROOT / "src")]

    full, cut = load_models(args.data_dir.resolve())
    check_window(full, cut)

    import policyengine_core
    import policyengine_uk

    for module in (policyengine_uk, policyengine_core):
        if paths[module.__name__] not in Path(module.__file__).resolve().parents:
            raise SystemExit(f"{module.__name__} was not imported from its checkout")

    engine = Engine(args.chunk)
    res = run_checks(full, cut, engine)
    prov = {
        "date": dt.date.today().isoformat(),
        "engine": {"repository": "PolicyEngine/policyengine-uk", "commit": PE_UK_COMMIT,
                   "pull_request": PE_UK_PR, "status": "unmerged draft"},
        "core": {"repository": "PolicyEngine/policyengine-core", "commit": CORE_COMMIT},
        "python": sys.version.split()[0],
        "numpy": importlib.metadata.version("numpy"),
        "paper_static_model_sha256": sha256(ROOT / "src/firm_microsim/static/model.py"),
        "population_note": args.population,
        "populations": {
            v: {"file": f"synthetic_firms_{v}.csv",
                "sha256": sha256(args.data_dir / f"synthetic_firms_{v}.csv"),
                "firms_loaded": len(cut[v].firms)} for v in DATA_YEAR},
        "engine_runs": engine.runs,
        "scope": "rule logic only; not a validation of the data or the costings",
        "checks": verdicts(res),
        "results": res,
    }
    text = report(res, prov)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "engine_crosscheck.txt").write_text(text)
    (args.out_dir / "engine_crosscheck_provenance.json").write_text(
        json.dumps(prov, indent=2) + "\n")
    print(text)
    return 0 if all(c["pass"] for c in prov["checks"].values()) else 1


def check_window(full: dict, cut: dict) -> None:
    """Stop if a firm outside the window changes status in any costing."""
    from firm_microsim.static.model import FISCAL_YEARS, SWEEP_THRESHOLDS

    def change(model, growth, a, b, **kw):
        df = model._aged(growth)
        return (model._revenue(df, b, **kw) - model._revenue(df, a)) / 1e6

    moves = [("2023-24", 1.0, 85_000.0, 100_000.0, {"gap": 0.0})]
    sweep = full["2024-25"]._growth("2025-26")
    moves += [("2024-25", sweep, 90_000.0, float(t), {}) for t in SWEEP_THRESHOLDS]
    moves += [("2023-24", full["2023-24"]._growth(f["year"]), float(f["baseline"]),
               float(f["policy"]), {}) for f in FISCAL_YEARS]
    for vintage, growth, a, b, kw in moves:
        whole, part = (change(m[vintage], growth, a, b, **kw) for m in (full, cut))
        if abs(whole - part) > 1e-3:
            raise SystemExit(f"{vintage}: {a:,.0f} to {b:,.0f} moves firms outside the "
                             f"window ({whole:.4f} against {part:.4f})")


if __name__ == "__main__":
    raise SystemExit(main())
