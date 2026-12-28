#!/usr/bin/env python3
"""Claim manifest: every headline number the manuscript quotes, traced to its
artifact (issue #40).

``python scripts/claims.py``          rewrites ``results/claims.json`` from the
                                      checked ``results/*.txt`` artifacts.
``python scripts/claims.py --check``  rebuilds the claims in memory (writing
                                      nothing), fails if they differ from the
                                      committed ``results/claims.json``, and
                                      asserts that each claim's rendering occurs
                                      in the named source file as a delimited
                                      token (not inside a longer number),
                                      exiting 1 on any miss.

Each claim records the artifact file (in ``results/``, or a path from the root
for an extracted official table), the regex or label that finds the value, the
extracted value, the rendering the manuscript must contain, and the .tex file
that must contain it. ``carried_forward`` is empty unless the artifact was not
rerun for this version of the code, and then gives the reason. ``tests/test_claims_manifest.py`` runs the check in CI.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO
CLAIMS_JSON = Path("results") / "claims.json"
MINUS = "\N{MINUS SIGN}"
REVISION_BANDS = (
    ("Negative_or_Zero", r"Negative or \pounds0"),
    ("£1_to_Threshold", r"\pounds1 to \pounds85{,}000"),
    ("£Threshold_to_£150k", r"\pounds85{,}000 to \pounds150{,}000"),
    ("£150k_to_£300k", r"\pounds150{,}000 to \pounds300{,}000"),
    ("£300k_to_£500k", r"\pounds300{,}000 to \pounds500{,}000"),
    ("£500k_to_£1m", r"\pounds500{,}000 to \pounds1m"),
    ("£1m_to_£10m", r"\pounds1m to \pounds10m"),
    ("Greater_than_£10m", r"Over \pounds10m"),
    ("Unknown", "Unknown turnover"),
)


def _read(name: str) -> str:
    """An artifact: a bare name is in ``results/``, a path is from the root."""
    return (ROOT / name if "/" in name else ROOT / "results" / name).read_text()


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def _tex_int(x: float) -> str:
    return f"{x:,.0f}".replace(",", "{,}")


def _pounds(x: float) -> str:
    return f"\\pounds{_tex_int(x)}"


def _signed(x: float, fmt: str = ",.0f") -> str:
    """``$+1{,}234$`` / ``$-1{,}234$``: the sign comes from the value."""
    body = format(abs(x), fmt).replace(",", "{,}")
    return f"${'+' if x > 0 else '-'}{body}$" if x != 0 else f"${body}$"


def _signed_pounds(x: float) -> str:
    """``$-\\pounds1{,}234$m``."""
    return f"${'-' if x < 0 else '+'}\\pounds{_tex_int(abs(x))}$m"


def _plain(x: float) -> str:
    """Signed whole number with a minus sign, as in the README."""
    return f"{'+' if x > 0 else MINUS if x < 0 else ''}{abs(x):,.0f}"


def _minus(s: str) -> str:
    """A whole number from a table, with a typeset minus if negative."""
    x = _num(s)
    return f"${'-' if x < 0 else ''}{_tex_int(abs(x))}$" if x < 0 else _tex_int(x)


def _one(pattern: str, text: str, flags: int = re.M) -> re.Match:
    m = re.search(pattern, text, flags)
    if m is None:
        raise ValueError(f"pattern not found in artifact: {pattern}")
    return m


class Manifest(list):
    """The claims, with the checks each one must pass when it is added."""

    def add(self, key, artifact, pattern, value, tex, tex_file, note="",
            allow_short=False, allow_zero=False, carried=""):
        if not tex_file.startswith(("paper/", "README")):
            tex_file = "paper/" + tex_file
        if any(c["key"] == key for c in self):
            raise ValueError(f"claim {key} is listed twice")
        if not allow_short and len(re.findall(r"\d", tex)) < 3:
            raise ValueError(f"claim {key}: rendering {tex!r} has fewer than three "
                             "digits; pass allow_short=True if intended")
        vals = value if isinstance(value, list) else [value]
        if not allow_zero and any(_num(str(v)) == 0 for v in vals):
            raise ValueError(f"claim {key}: extracted value is zero; "
                             "pass allow_zero=True if intended")
        self.append({
            "key": key, "artifact": artifact, "pattern": pattern, "value": value,
            "tex": tex, "tex_file": tex_file, "note": note,
            # Non-empty: the artifact was not rerun for this version, and why.
            "carried_forward": carried,
        })


def _calibration(c: Manifest) -> None:
    art = "calibration_accuracy.txt"
    cal = _read(art)
    blocks = {v: cal.split(f"Vintage {v}")[1].split("Vintage")[0] for v in ("2023-24", "2024-25")}
    for v, tag in (("2023-24", "2324"), ("2024-25", "2425")):
        m = _one(r"effective sample size: ([\d,]+) \(([\d.]+)% of rows\)", blocks[v])
        c.add(f"ess_{tag}", art, m.re.pattern, [m.group(1), m.group(2)],
              m.group(1).replace(",", "{,}"), "Sections/data.tex")
        m = _one(r"max: [\d.]+ / [\d.]+ / [\d.]+ / [\d.]+ / ([\d.]+)", blocks[v])
        c.add(f"maxw_{tag}", art, m.re.pattern, m.group(1), _tex_int(_num(m.group(1))),
              "Sections/data.tex")

    def scores(lab: str) -> list[str]:
        """Unit-weight and calibrated score for each vintage."""
        out = []
        for v in ("2023-24", "2024-25"):
            m = _one(re.escape(lab) + r"\s+([\d.]+)%\s+[\d.]+%\s+([\d.]+)%", blocks[v])
            out += [m.group(2), m.group(1)]
        return out

    for key, lab, tex_lab, readme_lab in (
        ("hmrc_bands", "HMRC Turnover Bands", "HMRC turnover bands (registered)",
         "HMRC turnover bands (registered rows; hold by construction)"),
        ("ons_pop", "ONS Population", "ONS enterprise total (frame)", "ONS population (frame rows)"),
        ("employment", "Employment Bands", "ONS employment bands (frame)", "Employment bands (frame rows)"),
        ("sector", "Sector Distribution", "HMRC sector counts (registered)",
         "Sector distribution (registered rows)"),
        ("liab", "VAT Liability by Band", "HMRC net liability by band (registered)",
         "VAT liability by band (6 calibrated bands, registered rows)"),
        ("overall", "Overall (5 calibrated dims)", "Overall (mean of five)",
         "Overall (mean of the five)"),
    ):
        v = scores(lab)
        c.add(f"caltable_{key}", art, lab, v,
              f"{tex_lab} & " + " & ".join(f"{x}\\%" for x in v) + r" \\", "Appendix/a_data.tex",
              note="before and after, 2023-24 then 2024-25", allow_zero=True)
        c.add(f"readme_{key}", art, lab, v,
              f"| {readme_lab} | " + " | ".join(f"{x}%" for x in v) + " |", "README.md",
              allow_zero=True)
        if key in ("sector", "liab"):
            for year, tag, (a, b) in (("2023--24", "2324", v[:2]), ("2024--25", "2425", v[2:])):
                c.add(f"{key}_rise_{tag}", art, lab, [a, b], f"from {a}\\% to {b}\\%", "Sections/data.tex")
    m = _one(r"model, registered firms: ([\d.]+) \(turnover £([\d,]+)bn", blocks["2023-24"])
    c.add("model_input_ratio", art, m.re.pattern, m.group(1), f"weighted ratio of {m.group(1)}",
          "Sections/data.tex")
    c.add("model_registered_turnover", art, m.re.pattern, m.group(2),
          f"\\pounds{_num(m.group(2)) / 1000:.1f} trillion", "Sections/data.tex", allow_short=True)


def _frame(c: Manifest) -> None:
    """Rounded 2023-24 frame counts and densities in the data section."""
    art, tex = "frame_profile.txt", "Sections/data.tex"
    text = _read(art)

    def grab(key, pattern, render, flags=dict(allow_short=True)):
        m = _one(pattern, text)
        c.add(key, art, pattern, m.group(1), render(_num(m.group(1))), tex, **flags)

    for key, label, row in (
        ("frame_firms", "frame firms", "ONS frame: enterprises with VAT or PAYE"),
        ("frame_registered", "frame firms, registered", "\\quad of which in the VAT net and registered"),
        ("frame_outside", "registered, outside the frame", "Traders with negative or zero turnover, outside the frame"),
        ("frame_all_registered", "all registered", "All registered traders"),
    ):
        grab(key, rf"(?m)^{label}\s+([\d,]+)$", lambda v, row=row: f"{row} & {v / 1e6:.2f}m &")
    share = r"\s+[\d,]+\s+[\d,]+\s+([\d.]+)%"
    grab("frame_share_below", r"\(0, 85\]" + share, lambda v: f"About {v:.0f}\\% of")
    grab("frame_share_rest", r"\(0, 85\]" + share, lambda v: f"other {100 - round(v)}\\% make taxable sales")
    grab("frame_share_low", r"\(150, 300\]" + share, lambda v: f"from {v:.0f}\\% in the")
    grab("frame_share_high", r"\(1,000, 10,000\]" + share, lambda v: f"to {v:.0f}\\% in the")
    near = [_one(rf"{p}: ([\d,]+)", text).group(1) for p in (
        "GBP 0k to 85k", "GBP 85k to 150k", "bin GBP 84k to 85k", "bin GBP 85k to 86k",
        "bin GBP 89k to 90k", "bin GBP 90k to 91k")]
    r = [f"${_tex_int(round(_num(v), -2))}$" for v in near]
    c.add("frame_density", art, "firms per GBP 1,000", near[:2], f"from about {r[0]} to {r[1]} over the same bands", tex)
    c.add("frame_bin_below", art, "bin 84k to 85k", near[2], f"about {r[2]} firms in the", tex)
    c.add("frame_bin_above", art, "bin 85k to 86k", near[3], f"and {r[3]} in the next", tex)
    c.add("frame_bins_90", art, "bins 89k and 90k", near[4:], f"from about {r[4]} to {r[5]} firms per", tex)
    grab("frame_step", r"last bin to next: ([+-][\d.]+)%", lambda v: f"in the model is about ${v:.0f}\\%$")


def _official(c: Manifest) -> None:
    """HMRC figures the text quotes, read from the extracted tables."""
    def row(path: str, year: str) -> dict:
        return next(r for r in csv.DictReader(io.StringIO(_read(path)))
                    if r["Financial_Year"] == year)

    io_tax, frs = "data/processed/2024-25/hmrc_input_output_tax.csv", "data/processed/2024-25/hmrc_frs.csv"
    r = row(io_tax, "2023-24")
    i, o = _num(r["Input_Tax_£m"]) / 1000, _num(r["Output_Tax_£m"]) / 1000
    c.add("table9_input", io_tax, "2023-24 input tax", i, f"\\pounds{i:.1f}bn", "Sections/data.tex")
    c.add("table9_output", io_tax, "2023-24 output tax", o, f"\\pounds{o:.1f}bn", "Sections/data.tex")
    c.add("table9_ratio", io_tax, "input over output", round(i / o, 4), f"a ratio of {i / o:.2f}",
          "Sections/data.tex")
    r = list(row(frs, "2023-24").values())
    c.add("table7_eligible", frs, "2023-24 eligible", r[1], _tex_int(_num(r[1])), "Sections/data.tex")
    c.add("table7_users", frs, "2023-24 users", r[2], _tex_int(_num(r[2])), "Sections/data.tex")

    art = "below_threshold_fine_bands.txt"
    fine = re.findall(r"^\(([\d,]+), ([\d,]+)\]\s+([\d,]+)\s+([\d,]+)\s+[+-][\d.]+%$", _read(art), re.M)
    if len(fine) != 9:
        raise ValueError(f"expected nine bands in {art}, found {len(fine)}")
    for lo, hi, hmrc, model in fine:
        lo_n, h, m = _num(lo), _num(hmrc), _num(model)
        label = f"{_pounds(lo_n or 1)}--{_pounds(_num(hi))}"
        c.add(f"fine_{hi.replace(',', '')}", art, f"({lo}, {hi}]", [h, m],
              f"{label} & {_tex_int(h)} & {_tex_int(round(m, -2))} & {m / h:.2f} \\\\", "Appendix/a_data.tex")
    m = _one(r"two bands below\s+[\d,]+\s+[\d,]+\s+([+-][\d.]+)%", _read(art))
    c.add("fine_two_bands", art, m.re.pattern, m.group(1), f"about {float(m.group(1)):.0f}\\% more registered traders",
          "Sections/data.tex", allow_short=True)

    prov = "data/processed/archive/2023-24_provisional_2024-11/hmrc_vat_population_by_turnover_band.csv"
    rev = "data/processed/2023-24/hmrc_vat_population_by_turnover_band.csv"
    lp, lr = (p.replace("population", "liability") for p in (prov, rev))
    a, b, la, lb = row(prov, "2023-24"), row(rev, "2023-24"), row(lp, "2023-24"), row(lr, "2023-24")
    for k, (col, lab) in enumerate(REVISION_BANDS):
        c.add(f"revision_{k}", rev, col,
              [a[col], b[col], la.get(col) or "", lb.get(col) or ""],
              f"{lab} & {_tex_int(_num(a[col]))} & {_tex_int(_num(b[col]))} & "
              + (f"{_minus(la[col])} & {_minus(lb[col])}" if la.get(col) else "--- & ---") + r" \\",
              "Appendix/a_data.tex", allow_zero=True, note="provisional and December 2025 release")
    below, above = _num(b["£1_to_Threshold"]) / 85, _num(b["£Threshold_to_£150k"]) / 65
    c.add("hmrc_density_intro", rev, "traders per GBP 1,000, each side of GBP 85,000", [round(below), round(above)],
          f"about {_tex_int(round(below, -2))} VAT traders", "Sections/intro.tex")
    c.add("hmrc_density_data", rev, "traders per GBP 1,000, each side of GBP 85,000", [round(below), round(above)],
          f"about ${_tex_int(round(below, -2))}$ against ${_tex_int(round(above, -2))}$", "Sections/data.tex")
    mean = 1e6 * _num(lb["£1_to_Threshold"]) / _num(b["£1_to_Threshold"])
    c.add("voluntary_mean", rev, "net VAT per trader, GBP 1 to threshold", round(mean),
          f"about\n{_pounds(round(mean, -1))} each", "Sections/data.tex")


def _static(c: Manifest) -> None:
    art, tex = "static_sweep.txt", "Sections/static.tex"
    sw = _read(art)
    head = [float(a[1]) for a in re.findall(r"^(20\d\d-\d\d)\s+-?[\d.]+\s+(-?[\d.]+)$", sw, re.M)]
    never = [_num(x) for x in re.findall(r"never-liable ([+-][\d,.]+)m$", sw, re.M)]
    ret = [float(x) for x in re.findall(r"retention-adjusted ([+-][\d.]+)m", sw)]
    nogap = [float(x) for x in re.findall(r"whole-band release ([+-][\d.]+)m", sw)]
    fixed = [float(x) for x in re.findall(r"fixed-preference ([+-][\d.]+)m", sw)]
    for key, lab, vals in (
        ("anchor_headline", "Firms that could leave in 2024--25 are back on the register in 2025--26", head),
        ("anchor_never_liable", "Unregistered firms never become liable", never),
        ("anchor_retention", r"43\% of released liability retained", ret),
        ("anchor_nogap", "No deregistration threshold", nogap),
        ("anchor_fixed", "Voluntary registrants all stay", fixed),
    ):
        if len(vals) != 5:
            raise ValueError(f"{key}: expected five years, found {len(vals)}")
        c.add(key, art, lab, vals, f"{lab} & " + " & ".join(_signed(round(v)) for v in vals) + r" \\",
              tex, allow_zero=True)
    c.add("anchor_never_2526", art, "never-liable 2025-26", never[1],
          f"figure falls to {_signed_pounds(never[1])}", tex)
    for f, tex_v in ((tex, f"gives {_signed_pounds(head[1])}. The second"),
                     # The introduction states costs, without a sign.
                     ("Sections/intro.tex", f"The cost is \\pounds{abs(head[1]):.0f}m if"),
                     ("Sections/conclusion.tex", f"{_signed_pounds(head[1])} if back")):
        c.add(f"anchor_2526_{f.split('/')[1][:-4]}", art, "2025-26", head[1], tex_v, f)
    low, high = fixed[1], nogap[1]
    for f, words in (("Sections/intro.tex", "\\pounds{}m and \\pounds{}m"),
                     (tex, "$-\\pounds{}$m and $-\\pounds{}$m"),
                     ("Sections/conclusion.tex", "$-\\pounds{}$m to $-\\pounds{}$m across conventions")):
        c.add(f"anchor_range_{f.split('/')[1][:-4]}", art, "fixed-preference and whole-band 2025-26",
              [low, high], words.format(f"{abs(low):.0f}", f"{abs(high):.0f}"), f)
    c.add("anchor_fixed_2526", art, "fixed-preference 2025-26", fixed[1], f"only {_signed_pounds(fixed[1])}", tex,
          allow_short=True)
    m = _one(r"2024-25: released ([\d,]+) firms", sw)
    c.add("anchor_released_firms", art, m.re.pattern, m.group(1), f"about {_tex_int(round(_num(m.group(1)), -3))} firms", tex)
    m = _one(r"2025-26: released [\d,]+ firms; voluntary-at-data-year ([\d.]+)m, "
             r"mandatory-at-data-year ([\d.]+)m, not-registered-at-data-year ([\d.]+)m", sw)
    parts = [float(x) for x in m.groups()]
    c.add("anchor_voluntary_share", art, m.re.pattern, parts, f"{100 * parts[0] / sum(parts):.0f}\\% belongs", tex,
          allow_short=True, allow_zero=True)
    readme = "/".join(_plain(round(v)) for v in head), "/".join(_plain(round(v)) for v in ret)
    c.add("readme_anchor", art, "anchor table", head, readme[0], "README.md")
    c.add("readme_anchor_retention", art, "retention-adjusted", ret, readme[1], "README.md")

    base = float(_one(r"Total VAT revenue at GBP 90k, 2025-26: ([\d.]+)bn", sw).group(1))
    c.add("base_2526", art, "revenue at GBP 90k, 2025-26", base, f"\\pounds{base}bn", tex)
    m = _one(r"Total VAT revenue at GBP 90k, 2026-27: ([\d.]+)bn", sw)
    c.add("base_2627", art, m.re.pattern, m.group(1), f"\\pounds{m.group(1)}bn in 2026--27", tex)
    for v, tag in (("2023-24", "2324"), ("2024-25", "2425")):
        m = _one(v + r": in-scope base .*?= ([\d.]+)bn", sw)
        c.add(f"ubase_{tag}", art, m.re.pattern, m.group(1), f"\\pounds{m.group(1)}bn", tex)
    m = _one(r"2023-24: .*remittance = ([\d.]+)bn", sw)
    c.add("voluntary_model", art, m.re.pattern, m.group(1), f"\\pounds{m.group(1)}bn in 2023--24", tex)

    cuts = {int(t): (_num(a), _num(b), _num(d), _num(e)) for t, a, b, d, e in re.findall(
        r"^  GBP (\d+)k: never-liable ([+-][\d,.]+)m \(([+-][\d,.]+)k firms\), "
        r"certain-liability ([+-][\d,.]+)m \(([+-][\d,.]+)k firms\)$", sw, re.M)}
    gaps = [b - a for t, (a, _, b, _) in cuts.items() if t > 90]
    if max(gaps) - min(gaps) > 0.2:
        raise ValueError("the unregistered group's part of the increases varies by row")
    c.add("sweep_raise_gap", art, "certain-liability less never-liable, rows above GBP 90k", gaps,
          f"about \\pounds{abs(gaps[0]):.0f}m less", tex, allow_short=True)
    rows = re.findall(r"^\s+([\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)$", sw.split("Threshold sweep")[1], re.M)
    if len(rows) != 11 or not cuts:
        raise ValueError("the sweep table or its two-ended rows are incomplete")
    for t, rev, firms in rows:
        t, rev, firms = int(float(t)), float(rev), float(firms)
        if t == 90:
            continue
        pct = rev / (base * 1000.0) * 100.0
        if t < 90:
            low_rev, low_firms, up_rev, up_firms = cuts[t]
            if (low_rev, low_firms) != (0.0, 0.0) or abs(up_rev - rev) > 0.06 or abs(up_firms - firms) > 0.06:
                raise ValueError(f"sweep row {t}k: the range in the text no longer holds")
            cells = [f"$0$ to {_signed(rev, ',.1f')}", f"$0$ to {_signed(pct, '.2f')}", f"$0$ to {_signed(firms, '.1f')}"]
        else:
            cells = [_signed(rev, ",.1f"), _signed(pct, ".2f"), _signed(firms, ".1f")]
        c.add(f"sweep_{t}k", art, "sweep table row (revenue, %, firms)", [rev, firms],
              f"{_pounds(t * 1000)} & " + " & ".join(cells) + r" \\", tex)
        if t == 70:
            c.add("sweep_70k_text", art, "GBP 70k", rev, f"\\pounds0 to\n\\pounds{rev:.0f}m", tex)
            c.add("sweep_70k_conclusion", art, "GBP 70k", rev, f"\\pounds0 to $+\\pounds{rev:.0f}$m",
                  "Sections/conclusion.tex")
        if t == 120:
            c.add("sweep_120k_text", art, "GBP 120k", rev,
                  f"\\pounds{abs(rev) / 1000:.2f}bn, or {abs(pct):.2f}\\% of the base", tex)
            c.add("sweep_120k_conclusion", art, "GBP 120k", rev, _signed_pounds(rev), "Sections/conclusion.tex")


def _menu(c: Manifest) -> None:
    art, tex, end = "reform_menu_common_base.txt", "Sections/static.tex", "Sections/conclusion.tex"
    menu = _read(art)
    cost = {}
    for key, label, row in (
        ("raise100k", "Raise threshold to GBP100,000", r"Raise threshold to \pounds100{,}000 & Level"),
        ("taper", "Linear taper [85k,127.5k]",
         r"Linear taper, \pounds85{,}000--\pounds127{,}500 & Shape (marginal rate 0\% to 100\%)"),
        ("taper_flat50", "Constant 50% taper [85k,127.5k]",
         r"Constant taper, \pounds85{,}000--\pounds127{,}500 & Shape (marginal rate 50\%)"),
        ("rate10", "10% relief band [85k,105k]", r"10\% band, \pounds85{,}000--\pounds105{,}000 & Relief ($\phi=0.5$)"),
        ("rate15", "15% relief band [85k,105k]", r"15\% band, \pounds85{,}000--\pounds105{,}000 & Relief ($\phi=0.75$)"),
    ):
        val = int(_one(re.escape(label) + r"\s+\S.*?(-?\d+)\s*$", menu).group(1))
        cost[key] = val
        c.add(f"menu_{key}", art, label, val, f"{row} & {_signed(val)} " + r"\\", tex)
        c.add(f"menu_{key}_text", art, label, val, f"{_pounds(abs(val))}m", tex)
        c.add(f"menu_{key}_conclusion", art, label, val, _signed_pounds(val), end)
    share = 100 * (1 - cost["taper_flat50"] / cost["taper"])
    c.add("taper_gap", art, "constant against linear taper", [cost["taper"], cost["taper_flat50"]],
          f"constant taper costs {share:.0f}\\% less", tex, allow_short=True)
    m = _one(r"SMOOTH counterfactual\s+:\s+(-[\d.]+) m\s+firms (-[\d.]+)", menu)
    smooth, firms = float(m.group(1)), float(m.group(2))
    c.add("smooth_release", art, m.re.pattern, [smooth, firms],
          f"\\pounds{abs(smooth):.0f}m and {_tex_int(abs(firms) * 1000)} firms", tex)
    direct = float(_one(r"DIRECT band-sum .*?:\s+(-[\d.]+) m", menu).group(1))
    c.add("smooth_release_pct", art, "direct and smooth", [direct, smooth],
          f"{100 * (1 - smooth / direct):.0f}\\% less", tex, allow_short=True)
    c.add("smooth_conclusion", art, m.re.pattern, smooth, f"\\pounds{abs(smooth):.0f}m", end)
    for key, lab, dp in (("released_100k", "Raise-to-100k band (85k,100k]", -2),
                         ("firms_relief_band", "Relief band (85k,105k]", -3),
                         ("firms_taper_band", "Taper band (85k,127.5k]", -2)):
        m = _one(re.escape(lab) + r": ([\d,]+) firms", menu)
        c.add(key, art, m.re.pattern, m.group(1), f"bout {_tex_int(round(_num(m.group(1)), dp))} in-scope",
              tex)
    m = _one(r"VAT base \(>85k\)\s+: GBP ([\d.]+) bn", menu)
    c.add("menu_base", art, m.re.pattern, m.group(1), f"base \\pounds{float(m.group(1)):.1f}bn", tex)


def _dynamic(c: Manifest) -> None:
    art, tex = "dynamic_reform_results.txt", "Sections/behavioural.tex"
    dyn = _read(art)
    m = _one(r"taper top=£([\d,]+)", dyn)
    c.add("taper_top", art, m.re.pattern, m.group(1), _pounds(_num(m.group(1))), "Sections/model.tex")
    for key, label, row in (
        ("raise100k", "Raise threshold to £100k", r"Raise threshold to \pounds100{,}000"),
        ("rate10", "10% relief band", r"10\% band, \pounds85{,}000--\pounds105{,}000"),
        ("rate15", "15% relief band", r"15\% band, \pounds85{,}000--\pounds105{,}000"),
    ):
        ln = next(line for line in dyn.splitlines() if line.strip().startswith(label))
        vals = [int(x) for x in re.findall(r"£\s*([+-]?\d+)m", ln)]
        firms = _one(r"m\s+([\d,]+)\s+[+-]", ln).group(1)
        c.add(f"dyn_{key}", art, label, [*vals, firms],
              f"{row} & " + " & ".join(_signed(v) for v in vals)
              + f" & ${firms.replace(',', '{,}')}$ " + r"\\", tex)
        if key == "rate10":
            c.add("dyn_offset_e017", art, label, [vals[0], vals[2]],
                  f"about \\pounds{vals[2] - vals[0]}m of the \\pounds{abs(vals[0])}m", tex)
            c.add("dyn_offset_e032", art, label, [vals[0], vals[3]],
                  f"about \\pounds{vals[3] - vals[0]}m at $e=0.32$", tex)
    m = _one(r"e=0\.17\s+released firm \+([\d.]+)%\s+10% band firm \+([\d.]+)%\s+15% band firm \+([\d.]+)%", dyn)
    rel, r10, r15 = (float(x) for x in m.groups())
    c.add("factor_released", art, m.re.pattern, rel, f"{rel - 1e-9:.1f}\\% at $e=0.17$", tex)
    c.add("factor_10", art, m.re.pattern, r10, f"raise turnover by {r10:.1f}\\% at $e=0.17$", tex)
    c.add("factor_15", art, m.re.pattern, r15, f"band by {r15:.1f}\\%", tex, allow_short=True)
    nh = {e: [1000 * float(x) for x in re.findall(r"n_H\(delta=[\d.]+\)=£\s*([\d.]+)k", line)]
          for e, line in re.findall(r"^  e=([\d.]+)\s+(n_H.*)$", dyn, re.M)}
    if sorted(nh) != ["0.05", "0.17", "0.32"] or any(len(v) != 3 for v in nh.values()):
        raise ValueError("the marginal-buncher grid changed shape")
    for k, tag in ((0, "d0"), (2, "d06")):
        for e in nh:
            c.add(f"nH_{tag}_e{e[2:]}", art, f"n_H, e={e}", nh[e][k], _pounds(nh[e][k]), tex)


def _bunching(c: Manifest) -> None:
    art, tex, app = "bunching_inference.txt", "Sections/bunching.tex", "Appendix/a_inference.tex"
    bun = _read(art)
    for v, tag in (("2023-24", "2324"), ("2024-25", "2425")):
        m = _one(rf"Vintage {v}.*?E = ([\d,]+) \(gross\) \| E_net = (-?[\d,]+) \| "
                 rf"Delta_R = ([\d,]+) \| b_llat = (-?[\d.]+)", bun, re.S)
        c.add(f"E_{tag}", art, "headline E", m.group(1), m.group(1).replace(",", "{,}"), tex)
        bl = float(m.group(4))
        c.add(f"bllat_{tag}", art, "headline b_llat", m.group(4),
              f"{bl:.3f}" if bl >= 0 else f"-{abs(bl):.3f}", tex)
        c.add(f"boot_row_{tag}", art, "headline row", [m.group(1), m.group(2), m.group(3), m.group(4)],
              f"${m.group(1).replace(',', '{,}')}$ & {_signed(_num(m.group(2)))} & "
              f"${m.group(3).replace(',', '{,}')}$ & ${bl:.3f}$", app, allow_zero=True)
        if tag == "2324":
            c.add("Enet_2324", art, "headline E_net", m.group(2), _signed(_num(m.group(2))), tex)
    grid = bun.split("Vintage 2023-24")[1].split("Vintage")[0]
    cells = re.findall(r"^\s+\d\s+[\d.]+\s+-?[\d.]+\s+(-?[\d.]+)\s+([\d.]+)\s+(-?[\d.]+)\s", grid, re.M)
    es, bs = [float(x[1]) for x in cells], [float(x[0]) for x in cells]
    neg = sum(float(x[2]) < 0 for x in cells)
    rng = [_tex_int(round(f(es), -2)) for f in (min, max)]
    for f, tag in ((tex, "text"), (app, "appendix")):
        c.add(f"grid_E_{tag}", art, "grid E range", [min(es), max(es)],
              f"$E$ ranges from about {rng[0]} to about {rng[1]} firms", f)
        c.add(f"grid_neg_{tag}", art, "grid negative net cells", [neg, len(cells)],
              f"negative in {neg} of the {len(cells)} cells", f, allow_short=True)
        dp = 1 if tag == "text" else 2
        c.add(f"grid_b_{tag}", art, "grid b_llat range", [min(bs), max(bs)],
              f"runs from about {_signed(min(bs), f'.{dp}f')} to {'' if dp == 1 else 'about '}{_signed(max(bs), f'.{dp}f')}",
              f, allow_short=True)

    art = "placebo_bunching.txt"
    pla = _read(art)
    row = r"\s+([+-][\d.]+)\s+([\d,]+)\s+([+-][\d,]+)\s+([+-][\d.]+)"
    m = _one(r"^PLACEBO A \(seam-free\)" + row, pla)
    gross, net, b = _num(m.group(2)), _num(m.group(3)), float(m.group(4))
    if max(abs(gross), abs(net)) > 5 or abs(b) >= 0.001:
        raise ValueError("placebo A no longer returns zero; update the prose claim")
    c.add("placebo_a", art, m.re.pattern, [gross, net, b],
          r"an excess of zero, gross and net, and $b_{\mathrm{LLAT}}=0.000$", tex, allow_zero=True)
    carried = "" if "rebuilt with this version" in pla else _one(r"Placebo B: (.*)\.$", pla).group(1)
    for m in re.finditer(r"^PLACEBO (B\d?) \([^)]*\)" + row, pla, re.M):
        c.add(f"placebo_{m.group(1).lower()}", art, "PLACEBO " + m.group(1), [m.group(3), m.group(4), m.group(5)],
              f"$E={m.group(3).replace(',', '{,}')}$, a net excess of {_signed(_num(m.group(4)))} and "
              f"$b_{{\\mathrm{{LLAT}}}}={float(m.group(5)):.3f}$", tex, allow_zero=True, carried=carried)
    art = "recovery_bunching.txt"
    rec = _read(art)
    pcts = [float(x) for x in re.findall(r"^\s+[\d,]+\s+[\d,]+\s+([\d.]+)%", rec, re.M)]
    net = [float(x) for x in re.findall(r"^\s+[\d,]+\s+[\d,]+\s+[\d.]+%.*?([\d.]+)%\s+[+-][\d.]+$", rec, re.M)]
    if max(net) - min(net) >= 1.5:
        raise ValueError("net recovery varies across injections; update the prose claim")
    if max(pcts) - min(pcts) >= 1.5 or abs(sum(pcts) - sum(net)) >= 1.5:
        raise ValueError("gross and net recovery differ; update the prose claim")
    c.add("recovery_pct", art, "gross and net recovery columns", [*pcts, *net],
          f"returns about {sum(net) / len(net):.0f}\\% of each", tex)


def _region(c: Manifest) -> None:
    art, tex = "dominated_region_mass.txt", "Sections/model.tex"
    dom = _read(art)
    m = _one(r"a = T\* omega/\(1-omega\) = tau T\* = GBP ([\d,]+), from GBP [\d,]+ to GBP ([\d,]+)", dom)
    width = _num(m.group(1))
    for f in (tex, "Sections/intro.tex", "Sections/conclusion.tex", "frontmatter.tex"):
        c.add(f"width_{f.split('/')[-1][:-4]}", art, m.re.pattern, width, _pounds(width), f)
    c.add("region_top", art, m.re.pattern, m.group(2), _pounds(_num(m.group(2))), tex)
    m = _one(r"omega T\* = GBP ([\d,]+); at a 40% value-added share GBP ([\d,]+)", dom)
    jump = _num(m.group(1))
    c.add("jump", art, m.re.pattern, jump, _pounds(jump), tex)
    c.add("jump_40", art, m.re.pattern, m.group(2), _pounds(_num(m.group(2))), tex)
    m = _one(r"\(1\) in-scope firms within one width .*?: ([\d,]+)$", dom)
    n1 = round(_num(m.group(1)), -2)
    c.add("count_within_width", art, m.re.pattern, m.group(1), f"bout {_tex_int(n1)} in-scope firms", tex)
    c.add("count_within_width_conclusion", art, m.re.pattern, m.group(1), _tex_int(n1), "Sections/conclusion.tex")
    m = _one(r"\(2\) registered frame firms .*?\(GBP ([\d,]+), GBP [\d,]+\]: ([\d,]+)$", dom)
    c.add("count_absorb", art, m.re.pattern, m.group(2), f"bout {_tex_int(round(_num(m.group(2)), -2))} registered frame firms", tex)
    c.add("count_absorb_edge", art, m.re.pattern, m.group(1), _pounds(_num(m.group(1))), tex)

    val = {}
    for lab in ("15% band", "10% band"):
        a = _one(r"^" + re.escape(lab) + r"\s+([\d,]+)\s+\([\d., ]+\]\s+([\d,]+)", dom)
        j = _one(re.escape(lab) + r"\s+jumps GBP ([\d,]+) at T\* and GBP ([\d,]+) at T1", dom)
        b = _one(re.escape(lab) + r"\s+secondary \([^\]]+\] width GBP ([\d,]+)\s+OBS = ([\d,]+)", dom)
        rest = dom.split(lab + "  secondary")[1]
        w = _one(r"total width GBP ([\d,]+) \(baseline [\d,]+, ([+-][\d.]+)%\)", rest)
        t = _one(r"= TOTAL ([\d,]+)\s+\(baseline [\d,]+, ([+-][\d.]+)%\)", rest)
        val[lab] = dict(j=_num(j.group(1)), j2=_num(j.group(2)), a=_num(a.group(1)), a2=_num(b.group(1)),
                        w=_num(w.group(1)), wp=float(w.group(2)), n=_num(a.group(2)), n2=_num(b.group(2)),
                        t=_num(t.group(1)), tp=float(t.group(2)))
    x, y = val["15% band"], val["10% band"]

    def n(v: float) -> str:
        return _tex_int(round(v, -2))

    for key, lab, base, k, f in (
        ("jump1", r"Jump at \pounds85{,}000, no purchases", _pounds(jump), "j", _pounds),
        ("jump2", r"Jump at \pounds105{,}000, no purchases", "---", "j2", _pounds),
        ("width1", r"Width above \pounds85{,}000", _pounds(width), "a", _pounds),
        ("width2", r"Width above \pounds105{,}000", "---", "a2", _pounds),
        ("width_total", "Total width", _pounds(width), "w", _pounds),
        ("firms1", "Firms within the first width", _tex_int(n1), "n", n),
        ("firms2", "Firms within the second width", "---", "n2", n),
        ("firms_total", "Firms within both", _tex_int(n1), "t", n),
    ):
        c.add(f"region_{key}", art, lab, [x[k], y[k]], f"{lab} & {base} & {f(x[k])} & {f(y[k])} " + r"\\", tex)
    c.add("region_firms_pct", art, "TOTAL (baseline ...)", [x["tp"], y["tp"]],
          f"Change from baseline & & ${x['tp']:+.1f}\\%$ & ${y['tp']:+.1f}\\%$", tex)
    c.add("region_width_pct", art, "total width (baseline ...)", [x["wp"], y["wp"]],
          f"by {x['wp']:.1f}\\% for the 15\\% band and {y['wp']:.1f}\\% for the 10\\% band", tex)


def _conventions(c: Manifest) -> None:
    """Static results under other conventions: the release groups and the
    figures that only the rules-engine cross-check computes."""
    tex = "Sections/static.tex"
    art = "release_convention.txt"
    rel = _read(art)
    row = {}
    for key, lab in (("static", "Static costings"), ("fixed", "Fixed customer prices"), ("both", "In both groups")):
        m = _one(re.escape(lab) + r".*?\s([\d,]+)\s+([\d,.]+)$", rel)
        row[key] = _num(m.group(1)), _num(m.group(2))
    if row["both"] != (0.0, 0.0):
        raise ValueError("a firm is in both release groups; the text says that none is")
    c.add("release_fixed", art, "Fixed customer prices", list(row["fixed"]),
          f"{_tex_int(round(row['fixed'][0], -2))}\nregistered firms with \\pounds{row['fixed'][1]:.0f}m of liability", tex)
    c.add("release_static", art, "Static costings", list(row["static"]),
          f"against {_tex_int(round(row['static'][0], -2))} firms and \\pounds{row['static'][1]:.0f}m", tex)

    art = "engine_crosscheck.txt"
    eng = _read(art)
    if "FAIL" in eng:
        raise ValueError("the committed rules-engine cross-check has a failed check")
    act = [float(x) for x in re.findall(r"^  20\d\d-\d\d(?:\s+-?[\d.]+){4}\s+(-?[\d.]+)$", eng, re.M)]
    if len(act) != 5:
        raise ValueError(f"every free firm out: expected five years, found {len(act)}")
    lab = "Every firm free to leave has left and stayed out"
    # The text gives a range over the conventions; this row must lie in it.
    outer = re.findall(r"2025-26: (?:whole-band release|fixed-preference) ([+-][\d.]+)m", _read("static_sweep.txt"))
    if len(outer) != 2 or not min(map(float, outer)) <= act[1] <= max(map(float, outer)):
        raise ValueError("the range of conventions for 2025-26 in the text no longer holds")
    c.add("anchor_act", art, "last anchor column", act,
          f"{lab} & " + " & ".join(_signed(round(v)) for v in act) + r" \\", tex)
    for f, words in ((tex, f"gives {_signed_pounds(act[1])}. Cancellation"),
                     ("Sections/intro.tex", f"\\pounds{abs(act[1]):.0f}m if they"),
                     ("Sections/conclusion.tex", f"{_signed_pounds(act[1])} if they stay out")):
        c.add(f"anchor_act_2526_{f.split('/')[1][:-4]}", art, "last anchor column, 2025-26", act[1], words, f)
    years = {}
    for key, lab_ in (("first", "headline"), ("second", "last column")):
        n = _one(rf"Firms leaving \(weighted\), {lab_}: (.+)$", eng).group(1)
        years[key] = [_num(x) for x in re.split(r",\s", n)]
        if len(years[key]) != 5:
            raise ValueError(f"firms leaving, {lab_}: expected five years")
        c.add(f"anchor_mean_leaving_{key}", art, f"Firms leaving (weighted), {lab_}", years[key],
              f"{_tex_int(round(sum(years[key]) / 5, -3))}"
              + (" a year in the first row" if key == "first" else " in the second"), tex, allow_zero=True)
    # Past liability: the same path if every registrant had been liable before the data year.
    block = eng.split("under both histories before the data year:")[1]
    both = [(float(a), float(b)) for a, b in re.findall(r"^  20\d\d-\d\d\s+(-?[\d.]+)\s+(-?[\d.]+)$", block, re.M)]
    if [a for a, _ in both] != act:
        raise ValueError("the table row no longer rests on 'none ever liable'; the text says that it does")
    # The report prints one decimal; the unrounded values decide the last digit.
    exact = json.loads(_read("engine_crosscheck_provenance.json"))["results"]["anchor"]
    if any(abs(r["engine_statutory_all_m"] - b) > 0.051 for r, (_, b) in zip(exact, both)):
        raise ValueError("the cross-check report and its provenance file disagree")
    liable = [round(r["engine_statutory_all_m"], 3) for r in exact]
    if [round(a) for a, b in zip(act, liable) if round(a) != round(b)] != [round(act[2])]:
        raise ValueError("past liability moves a year other than 2026-27; the text says only that one")
    c.add("anchor_past_liability", art, "both histories, 2026-27", [act[2], liable[2]],
          f"2026--27: {_signed_pounds(act[2])} if no firm", tex)
    c.add("anchor_past_liability_all", art, "all had been liable, 2026-27", liable[2],
          f"{_signed_pounds(liable[2])} if all had been", tex)
    ret = float(_one(r"2025-26: headline -[\d.]+m -> retention-adjusted (-[\d.]+)m", _read("static_sweep.txt")).group(1))
    head = float(_one(r"2025-26: headline (-[\d.]+)m -> retention", _read("static_sweep.txt")).group(1))
    kept = act[1] * ret / head
    c.add("anchor_act_retention", art, "last anchor column, 2025-26, at the retention row's share", [act[1], ret, head],
          f"into\n{_signed_pounds(kept)}", tex)
    m = _one(r"^  deregistration at GBP98,000\s+-([\d.]+)", eng)
    c.add("raise_with_gap", art, m.re.pattern, m.group(1),
          f"costs \\pounds{float(m.group(1)):.0f}m.)", tex)
    m = _one(r"Effect of that on the cut rows, not included above: 70k -([\d.]+)", eng)
    c.add("cut_70k_value", art, m.re.pattern, m.group(1),
          f"would be \\pounds{float(m.group(1)):.0f}m lower", tex, allow_short=True)


def _seeds(c: Manifest) -> None:
    art, tex = "seed_sensitivity.txt", "Appendix/a_inference.tex"
    m = _one(r"half-range across seeds: E ±(\d+) \| b_llat ±([\d.]+) \| raise ±£([\d.]+)m .*?\| base ±£([\d.]+)bn",
             _read(art))
    why = "three full population builds, not rerun for this version" if "Not rerun" in _read(art) else ""
    runs = re.findall(r"^seed .*?\s([\d,]+)\s+(-?[\d.]+)\s+[\d.]+\s+[\d.]+\s+[\d.]+$", _read(art), re.M)
    es, bs = [_num(e) for e, _ in runs], [float(b) for _, b in runs]
    if len(runs) != 3 or es[0] != max(es) or bs[0] != max(bs):
        raise ValueError("the paper's seed no longer has the highest E and b of the three; update the prose")
    b3 = f"{bs[0]:.2f}, {bs[1]:.2f} and {bs[2]:.2f}"
    c.add("seed_list", art, "columns E and b_llat", [*es, *bs],
          f"{b3}, and $E$ of {_tex_int(es[0])}, {_tex_int(es[1])} and {_tex_int(es[2])} firms",
          "Sections/bunching.tex", carried=why)
    c.add("seed_list_intro", art, "column b_llat", bs, f"{b3} for three seeds", "Sections/intro.tex", carried=why)
    c.add("seed_list_conclusion", art, "column b_llat", bs, f"{b3} for three seeds", "Sections/conclusion.tex",
          carried=why)
    cost = _one(r"raise ±£([\d.]+)m \| taper ±£([\d.]+)m", _read(art))
    c.add("seed_costs_text", art, cost.re.pattern, [cost.group(1), cost.group(2)],
          f"\\pounds{cost.group(1)}m on the cost of a \\pounds100{{,}}000 threshold and \\pounds{cost.group(2)}m on the linear taper",
          "Sections/bunching.tex", carried=why)
    c.add("seed_taper", art, cost.re.pattern, cost.group(2), f"\\pm\\pounds{cost.group(2)}$m", tex, allow_short=True, carried=why)
    c.add("seed_E", art, m.re.pattern, m.group(1), f"\\pm{m.group(1)}", tex, carried=why)
    c.add("seed_b", art, m.re.pattern, m.group(2), f"\\pm{m.group(2)}", tex, carried=why)
    c.add("seed_raise", art, m.re.pattern, m.group(3), f"\\pm\\pounds{m.group(3)}$m", tex, allow_short=True, carried=why)
    c.add("seed_base", art, m.re.pattern, m.group(4), f"\\pm\\pounds{m.group(4)}$bn", tex, carried=why)


def build_claims() -> list[dict]:
    c = Manifest()
    for part in (_calibration, _frame, _official, _static, _menu, _dynamic, _bunching, _region, _conventions, _seeds):
        part(c)
    return list(c)


def _token_pattern(tex: str) -> re.Pattern:
    """Whitespace-insensitive pattern for ``tex`` that may not sit inside a
    longer number: no digit (or ``{,}``-grouped digit) immediately before a
    leading digit, and no digit/decimal continuation after a trailing one."""
    parts = [re.escape(p) for p in tex.split()]
    pat = r"\s+".join(parts)
    if tex[:1].isdigit():
        pat = r"(?<![\d.])(?<!\{,\})" + pat
    if tex[-1:].isdigit():
        pat = pat + r"(?!\d|\.\d|\{,\}\d)"
    return re.compile(pat)


def check(claims: list[dict]) -> list[str]:
    misses = []
    for c in claims:
        text = (ROOT / c["tex_file"]).read_text()
        if not _token_pattern(c["tex"]).search(text):
            misses.append(f"{c['key']}: '{c['tex']}' not found in {c['tex_file']} (artifact {c['artifact']})")
    return misses


def main(argv=None) -> int:
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--root", type=Path, default=REPO,
                    help="repository root holding results/, paper/ and README.md")
    args = ap.parse_args(argv)
    ROOT = args.root.resolve()
    claims = build_claims()
    rendered = json.dumps(claims, indent=2) + "\n"
    out = ROOT / CLAIMS_JSON
    if not args.check:
        out.write_text(rendered)
        print(f"wrote {CLAIMS_JSON} ({len(claims)} claims)")
        return 0
    status = 0
    if not out.exists() or out.read_text() != rendered:
        print(f"STALE {CLAIMS_JSON} differs from the artifacts; run scripts/claims.py")
        status = 1
    misses = check(claims)
    for m in misses:
        print("MISS", m)
    print(f"{len(claims) - len(misses)}/{len(claims)} claims found in the manuscript")
    return 1 if misses else status


if __name__ == "__main__":
    sys.exit(main())
