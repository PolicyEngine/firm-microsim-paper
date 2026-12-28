# firm-microsim-paper

Synthetic firm-level microsimulation of the UK VAT registration threshold.

This repository builds an open, firm-level synthetic population of UK businesses
— calibrated to official ONS and HMRC aggregates — that resolves the turnover
distribution at the individual-firm level around the VAT registration threshold,
where published statistics only report coarse bands. It supports static
revenue costings and turnover responses for assumed elasticities. It also runs a bunching
estimator as a test of the data. No synthetic firm chooses its turnover, so the excess it finds
is not independent evidence of how firms behave. For 2023-24 it comes at least largely
from the calibration targets.

## Layout

```
firm-microsim-paper/
├── data/                 # official inputs + generated output (see data/README.md)
│   ├── raw/              # pristine ONS + HMRC source workbooks
│   ├── processed/        # derived band tables, by vintage (2023-24, 2024-25)
│   └── synthetic/        # generated synthetic population (regenerated, not committed)
├── src/firm_microsim/    # installable package
│   ├── config.py         # vintage, VAT threshold, paths, hyperparameters
│   ├── generate.py       # synthetic-population generator
│   ├── static/           # static threshold-reform results
│   ├── bunching/         # reduced-form bunching estimator
│   ├── notch/            # structural notch diagnostics
│   ├── dynamic/          # conditional behavioural costing
│   └── analysis/         # paper table and diagnostic scripts
├── pyproject.toml        # package metadata, dependencies, console scripts
├── paper/                # Quarto/LaTeX manuscript sources and checked PDF
├── results/              # generated figures + calibration_accuracy.txt
└── requirements.txt
```

## Method (data generation)

A two-stage synthetic-population pipeline, parameterised by a single VAT
threshold:

1. **Draw base firms** from the ONS business structure — sample continuous
   turnover strictly inside each published band, sector-conditional employment,
   and intermediate inputs. These within-band values are explicit modelling
   assumptions, not recovered administrative microdata.
2. **Calibrate firm weights** by multi-objective optimisation (Adam, symmetric
   relative-error loss) on **two declared universes** (issue #37):
   - the **ONS VAT/PAYE enterprise frame** (~2.72M enterprises): the population
     total, the employment-band totals and the OBR near-threshold shape;
   - the **HMRC VAT-registered subset** (~2.18M traders of known turnover in 2023-24,
     December 2025 release; the published total is 2.32M, including 141,300 of
     unknown turnover): trader counts by
     turnover band and by trade sector, and net VAT liability by band. Each
     frame firm enters these rows with a *registration propensity* — the HMRC
     count in its turnover band divided by the frame's mass in that band
     (0.89 below the threshold; 0.51–0.94 above it, the remainder being
     PAYE-only or exempt-sector enterprises outside the VAT net; the open ONS
     "5000+" band is drawn log-uniform on [£5m, £50m), issue #40). HMRC
     negative/zero-turnover traders are appended before calibration as an
     out-of-frame stratum.

   VAT **scope** and **registration** flags are then assigned by seeded weighted
   selection per band so registered totals match HMRC to within one weight.

The result is ~2.94M firm rows (2.72M frame draws plus 0.22M appended traders)
weighted to ~2.72M frame enterprises, of which ~2.18M are VAT-registered
(2023-24; the 2024-25 population has ~3.00M rows and ~2.78M frame enterprises).
Because the population is calibrated **to** the HMRC aggregates, agreement
with them is an internal consistency check, not external validation.

The official target surface is also being mirrored into PolicyEngine Ledger and
Microcosm. This repository keeps the paper's archived CSV inputs and generator for
reproducibility, and includes a Microcosm/Ledger comparison command so the pinned
migration snapshot can be audited without silently changing the published paper
population.

## Data vintages — single version, one-line switch

The pipeline is **single-version**: there is one `VAT_THRESHOLD`, not separate
85k/90k scripts. Two coherent official-data vintages are available and selected
with a single switch (see `data/README.md`):

| Vintage | Data | Threshold | Role |
| --- | --- | --- | --- |
| `2023-24` (default) | ONS 2024 + HMRC 2023-24 (revised, December 2025) | £85,000 | Paper baseline |
| `2024-25` | ONS 2026 + HMRC 2024-25 | £90,000 | Latest gov data |

## Usage

Install the package in editable mode, then run the package entry points:

```bash
uv sync --extra dev --locked
uv run python -m pytest

uv run firm-microsim          # ALL DATA: every vintage + calibration report + figures
uv run firm-microsim-static   # ALL STATIC RESULTS: threshold-reform figures
```

`firm-microsim` with no arguments runs the full data build — it
generates `synthetic_firms_<vintage>.csv` for every vintage, writes
`results/calibration_accuracy.txt`, and renders the descriptive figures. Single
steps are still available:

```bash
uv run firm-microsim --vintage 2024-25      # one vintage only (£90k)
uv run firm-microsim --threshold 88 --seed 7 --output my_run.csv
uv run firm-microsim-report                 # calibration report only
uv run firm-microsim-figures                # descriptive figures only
uv run firm-microsim-microcosm-ledger       # Microcosm/Ledger comparison
```

```python
import firm_microsim
df = firm_microsim.generate()                      # baseline
df = firm_microsim.generate(vintage="2024-25")     # latest
df, report = firm_microsim.generate(return_report=True)
```

The full build writes `data/synthetic/synthetic_firms_2023-24.csv` and
`data/synthetic/synthetic_firms_2024-25.csv`; a single-vintage call without
`--output` writes `data/synthetic/synthetic_firms.csv`. Columns:
(`sic_code, annual_turnover_k, annual_input_k, vat_liability_k, employment,
weight, vat_scope, vat_registered, in_frame`). `in_frame` marks ONS-frame
enterprises; `vat_scope` marks firms in the VAT net (registered above the
threshold, registrable below it); `vat_registered` marks HMRC-count-matched
traders. Static and behavioural costings use in-scope firms only.

### Reproducing the paper's results

```bash
make sync              # install the locked environment
make reproduce         # rebuild both vintages (seed 42) and the checked artifacts
make results           # the same without the two builds, from data/synthetic/ on disk
make reproduce-heavy   # reproduce, plus seed sensitivity and the placebo rebuild
make rebase            # after changing a data source in config.py
```

`make reproduce` runs the ONS and HMRC extracts, builds both synthetic vintages
with seed 42, regenerates the `results/*.txt` and `results/*.png` artifacts the
paper reads, copies the figures into `paper/figures/` and runs
`scripts/claims.py --check` against the manuscript. It takes about five minutes
on a recent laptop with free memory. It does not regenerate these:

- the OBR chart `paper/figures/obr_vat_bunching_85k.png` and
  `data/processed/obr_vat_bunching.csv` (run
  `uv run python scripts/plot_obr_bunching.py`; `figures-sync` reports
  `no results/obr_vat_bunching_85k.png` for this figure, which is expected);
- the Microcosm/Ledger comparison `results/populace_ledger_comparison.txt` and
  `results/populace_ledger_provenance.json` (see
  [Microcosm/Ledger migration check](#microcosmledger-migration-check));
- `results/seed_sensitivity.txt` (three full builds) and the placebo runs that
  rebuild a population, which `make reproduce-heavy` adds;
- the rules-engine cross-check (`make crosscheck PE_UK=... PE_CORE=...`, two pinned checkouts).

The Microcosm/Ledger comparison is carried over from June 2026 and was not rerun on the
current sources. `results/claims.json` marks any number in the paper that is carried
forward from an earlier build; at present there is none.

The Paper workflow in CI renders the PDF. `make paper` builds it locally with
latexmk or [tectonic](https://tectonic-typesetting.github.io/), and
`make check-pdf` checks that pound signs print.

The processed ONS tables are rebuilt from the raw workbooks by
`scripts/etl_ons_tables.py` (Table 8 for turnover sizebands, Table 3 for
employment sizebands, both counting enterprises), and the HMRC tables by
`scripts/etl_hmrc_tables.py`. `--check` fails if a checked CSV differs from the
extract.

## Paper

The manuscript is rendered with Quarto, while preserving the existing LaTeX
section files and template:

```bash
cd paper
quarto render index.qmd --to pdf
```

The PolicyBench-style web paper is generated from the same LaTeX sections and
rendered with PolicyEngine design tokens:

```bash
cd paper
python3 build_site.py
```

The deployable static site is written to `paper/site/`. Quarto writes PDF render
artifacts to `paper/out/`; the checked-in submission PDF is `paper/main.pdf`.
The legacy direct-LaTeX entrypoint `paper/main.tex` remains available for
debugging and uses the same shared frontmatter/body inputs.

The Vercel deployment is <https://firm-microsim-paper.vercel.app/>. It may lag
behind the checked-in paper.

## VAT base

VAT is 20% of the VAT-exclusive price, so at fixed customer prices a registered
firm owes 1/6 of its receipts (VATA 1994 s.19(2)). The notch model uses that
fraction: the dominated region at £85,000 is £17,000 wide and the costed tapers
end at £127,500. Versions before December 2026 applied 20% to receipts, which
gave £21,250 and £141,667.

## Rules-engine cross-check

`make crosscheck` recomputes the static VAT accounting with the firm VAT rules of
[policyengine-uk](https://github.com/PolicyEngine/policyengine-uk), a separate
encoding of the VAT Act 1994, for the synthetic firms with turnover of £50,000 to
£150,000. It writes `results/engine_crosscheck.txt`. Those rules are an unmerged
draft, read at commit `ecc8455`, the head of draft pull request 3738 (a stack whose
title is about court fees), so the check is not part of `make reproduce`. It
tests rule logic only. Both sides use the same synthetic firms and weights.

## Citation and licensing

Code in this repository is released under the [MIT License](LICENSE). Cite the
paper and software using [`CITATION.cff`](CITATION.cff). The archived ONS, HMRC,
and OBR source files remain subject to their original public-sector terms; the
MIT licence does not relicense third-party data. A submission release should be
tagged and archived with a DOI, which can then be added to `CITATION.cff` and
the manuscript without changing the computational results.

## Calibration fit

The population is calibrated to **five** official ONS + HMRC target groups. The
validator scores each target as `max(0, 1 - |synthetic - target| / |target|)`
and averages within the group, HMRC dimensions on VAT-registered rows and ONS
dimensions on frame rows. "Before" is the score with every weight equal to one.
Three of the five dimensions hold before any optimisation, so the sector counts
and liability by band are the ones that show what the calibration does. The
scores measure fit to targets. They do not show that the rows resemble real
firms. Reproduce with `uv run firm-microsim-report`.

| Dimension | 2023-24 before | 2023-24 after | 2024-25 before | 2024-25 after |
| --- | --- | --- | --- | --- |
| HMRC turnover bands (registered rows; hold by construction) | 100.0% | 100.0% | 100.0% | 100.0% |
| ONS population (frame rows) | 100.0% | 99.8% | 100.0% | 99.8% |
| Employment bands (frame rows) | 99.7% | 99.8% | 99.4% | 99.8% |
| Sector distribution (registered rows) | 67.2% | 93.5% | 66.2% | 92.3% |
| VAT liability by band (6 calibrated bands, registered rows) | 51.9% | 97.5% | 55.0% | 97.8% |
| Overall (mean of the five) | 83.8% | 98.1% | 84.1% | 97.9% |

**VAT liability by *sector*** is **not** a calibration target — it is reported as
an informational diagnostic only, and neither is the **below-threshold
(£1-to-Threshold) liability band**: its HMRC total is remitted by voluntary
registrants (input-reclaim traders averaging ~£2,250 net) whom the
standard-rate-on-value-added liability model does not represent, so calibrating
it against the whole below-threshold population distorts near-threshold
weights (see the paper's data section). The model draws per-firm input
shares (mean value-added share ≈ 40%) and sets net liability
`v = 0.20 × (turnover − input)` — the standard rate applied to value added — but
does not yet calibrate the **input/output tax structure by sector**, so
per-sector net liability is structurally unhittable and is gated off via
`Config.calibrate_vat_liability_sector = False`. Restoring it after input/output
calibration is tracked in issues
[#1](https://github.com/PolicyEngine/firm-microsim-paper/issues/1) and
[#2](https://github.com/PolicyEngine/firm-microsim-paper/issues/2). An earlier
build set `v = turnover − input` (no 0.20 factor); the correction and its
consequences are documented in
[#15](https://github.com/PolicyEngine/firm-microsim-paper/issues/15) and the
paper's Section 5.

## Fast iteration builds

`uv run firm-microsim --fast` runs the full pipeline on a stratified sample (~20% of
rows: 30% inside the £15k–£150k analysis window, 5% outside, per-stratum
floors), carrying the thinned mass as base weights so every calibration target
remains a true total. A vintage builds in ~15 seconds instead of one to three
minutes per vintage on a recent laptop (`make reproduce` takes about five
minutes);
headline aggregates reproduce the full build within ~0.3% and local bunching
statistics within ~5%. Use for development only — release artifacts are
full-size. Generator-seed sensitivity of the full build is recorded in
`results/seed_sensitivity.txt` (2023-24, seeds 42, 7 and 99: E 9,827, 9,079 and 8,576;
b_LLAT 0.42, 0.21 and 0.10; half-range £1.9m on the £100k threshold and £1.7m on
the linear taper; reproduce with
`uv run python scripts/seed_sensitivity.py`).

## Microcosm/Ledger migration check

`firm-microsim-microcosm-ledger` reports the current migration comparison. The
checked reference run used the 2024-25 Ledger target surface from
[PolicyEngine/ledger#67](https://github.com/PolicyEngine/ledger/pull/67)
at `cd98b5cb7b1604fbf7750689a429bbc356e5603a` and Microcosm's experimental UK
firm generator from
[PolicyEngine/microcosm#223](https://github.com/PolicyEngine/microcosm/pull/223)
at `fa20daf75ff023e5e88731a140f456f58e0b864e`. Both upstream PRs merged on
June 30, 2026: Ledger at merge commit
`ac643afa0c1d45fc4abd0268dc5aa7c843440b38`, and Microcosm at merge commit
`8271d767244161631253ad1d9ad792a82e2b96b4`. The reference population uses
1,000 calibration iterations:

```bash
uv run firm-microsim-microcosm-ledger \
  --output results/populace_ledger_comparison.txt \
  --json-output results/populace_ledger_provenance.json
```

When `populace-build` is installed from the Microcosm source tree, the same command
can recompute the table and paper-CSV parity from Ledger consumer facts:

```bash
uv run firm-microsim-microcosm-ledger \
  --facts-jsonl /path/to/uk_firm_consumer_facts.jsonl \
  --iterations 1000 \
  --output results/populace_ledger_comparison.txt \
  --json-output results/populace_ledger_provenance.json
```

The current reference comparison shows exact parity between the Ledger-backed
targets and the paper's processed 2024-25 numeric inputs (`data/processed/2024-25/`, with the ONS 2025
edition; the 2024-25 vintage now takes its ONS tables from the 2026 edition, which this check does not cover): six normalized source
tables checked, zero mismatches, max numeric difference 0. It does **not** exactly
replicate the paper's generated synthetic population: Microcosm's shared optimizer
landed at 93.8% overall accuracy under its own validator versus the paper's
then-90.5% (2024-25 scores 97.9% on the current two-universe build,
`results/calibration_accuracy.txt`), but that overall pair is **not
like-for-like**: HMRC turnover-band accuracy uses different band sets, and sector
distribution reflects different calibration-target definitions. The directly
comparable rows are ONS population, employment bands, and VAT liability by
turnover band. **Note:** the pinned Microcosm snapshot predates this repo's
net-liability correction (issue #15) and inherits the same `v = turnover − input`
mis-scaling; the target-parity result is unaffected (it concerns input tables,
not generated rows), but the Microcosm generator needs the same fix upstream. The
Microcosm/Ledger path remains a migration check rather than a silent replacement
for the paper's archived generator/results.

## Figures

Figures follow the project house style: single clean panels (no embedded titles,
source notes, or logos — captions and side-by-side layouts are composed in
LaTeX), teal palette, saved as snake_case PNGs to `results/` at 300 dpi. They are
produced by the in-package `firm_microsim.figures` module and generated for
**both vintages** (two full sets, suffixed `_85k` / `_90k`):

```bash
uv run firm-microsim-figures   # regenerate every figure, both vintages
```

`results/` then contains:

| Figure | 85k (2023-24) | 90k (2024-25) | Source |
| --- | --- | --- | --- |
| All UK firms by turnover band | `firms_by_turnover_band_85k.png` | `firms_by_turnover_band_90k.png` | ONS |
| VAT-registered firms by turnover band | `vat_firms_by_turnover_band_85k.png` | `vat_firms_by_turnover_band_90k.png` | HMRC |
| Full-range turnover distribution | `turnover_distribution_85k.png` | `turnover_distribution_90k.png` | synthetic |

The turnover-distribution figures require the matching synthetic CSV
(`data/synthetic/synthetic_firms_<vintage>.csv`); generate it first with
`uv run firm-microsim --vintage <vintage> --output synthetic_firms_<vintage>.csv`.

> **Note on ONS counts:** firm-count figures sum the per-SIC rows only — the ONS
> band tables include a `Total` summary row that must be excluded, or every firm
> is counted twice (a bug present in earlier drafts that doubled the ONS panel).

## Static threshold reform results

The `firm_microsim.static` module costs VAT-threshold reforms mechanically (turnover held
fixed; only registration status changes), reproducing the paper's static
results. Run:

```bash
uv run firm-microsim-static   # -> results/{vat_threshold_revenue_impact,revenue_impact_2025_26,firms_impact_2025_26}.png
```

- `vat_threshold_revenue_impact.png` — the £85k→£90k increase against HMRC's
  published costing, by fiscal year, on the £85k / 2023-24 vintage. Each year
  takes the difference in revenue between the £90k policy and the counterfactual
  threshold path (85/85/87/89/92k, the author's reconstruction), and releases
  in-scope firms only below the £88k deregistration threshold. Each year is taken on
  its own, so firms that could leave in 2024-25 are back on the register in 2025-26:
  −250/−236/−199/−65/+124 £m, against HMRC's −150/−185/−125/−50/+65. If every firm
  free to leave has left and stayed out, the figures are −250/−371/−217/−65/+103
  (not drawn; `results/engine_crosscheck.txt`). The data do not show which is closer.
  Across all conventions the 2025-26 figure runs from −41 to −383. With 43% of
  the liability released in the first case retained, the figures are −142/−135/−114/−37/+124. The conventions
  are the author's, so this is a consistency check and not a validation. See
  `results/static_sweep.txt` for the other conventions.
- `revenue_impact_2025_26.png` / `firms_impact_2025_26.png` — the forward static
  sweep of registration thresholds (£70k–£120k) vs the current £90k baseline,
  **on the £90k / 2024-25 vintage**. The cut side shows the upper end of a range
  that starts at zero: it assumes that every unregistered frame firm below the
  threshold makes taxable supplies, which no official source confirms.

**Two vintages, two exercises, one convention.** The April 2024 increase uses the
£85k vintage. The drawn series releases only in-scope firms above £85k and up
to the new £88k deregistration threshold. Because turnover is aged forward, that
band is populated mainly by firms whose data-year turnover was *below* £85k and
which nominal growth carries into it: 83% of the 2025-26 released liability
belongs to firms that were voluntary registrants at the data year. The forward
sweep uses the current £90k vintage
and is likewise a direct mechanical reclassification of in-scope firms
(`StaticVATModel.threshold_sweep`); voluntary registrants below the data-year
threshold stay registered, firms aged across it are released by a rise unless
protected by the £2k deregistration gap, and out-of-scope enterprises never
remit. `results/static_sweep.txt` decomposes each anchor year's release. In both exercises turnover **and** liability are aged to the
fiscal year by the same nominal-growth factor (relative to each vintage's own
data year), so band membership is evaluated on aged turnover — the fiscal-drag
convention. `results/static_sweep.txt` holds the machine-readable table.
