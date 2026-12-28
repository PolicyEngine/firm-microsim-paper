# Data

This directory holds all input data for the `firm_microsim` package and paper.
It separates pristine official source files (`raw/`) from small machine-readable
derived tables (`processed/`) and from generated model output (`synthetic/`).

## Directory layout

```
data/
├── raw/                <- pristine official source files, copied verbatim, never edited
│   ├── ons/            <- ONS UK Business workbooks (.xlsx): 2024, 2025 and 2026 editions
│   └── hmrc/           <- HMRC Annual UK VAT Statistics 2024-25 (.ods), which also holds 2023-24
├── processed/          <- small derived CSV band tables
│   ├── 2023-24/        <- HMRC 2023-24 (revised, December 2025) and ONS 2024 edition
│   ├── 2024-25/        <- HMRC 2024-25 and ONS 2025 edition
│   ├── ons_2026/       <- ONS 2026 edition, used by the 2024-25 vintage
│   └── archive/        <- HMRC 2023-24 as first published (provisional, November 2024)
├── synthetic/          <- generated synthetic firm population (NOT committed; see below)
└── README.md           <- this file
```

## Data vintages

The project keeps **two coherent official-data vintages** side by side. Each is a
self-contained set of the same six processed tables; they differ only in the data
year and the VAT registration threshold they embed:

| Vintage | ONS edition (turnover reference year) | HMRC edition | VAT threshold | Role |
| --- | --- | --- | --- | --- |
| `2023-24` | UK Business 2024 (FY2022/23) | 2023-24 figures as revised in the release of 3 Dec 2025 | **£85,000** (frozen since Apr 2017) | Paper baseline: bunching, notch model, reform menu |
| `2024-25` | UK Business 2026 (FY2024/25) | Annual VAT 2024-25, release of 3 Dec 2025 | **£90,000** (raised 1 Apr 2024) | £90,000 threshold; robustness |

Switching vintage in the generator is a one-liner — `firm-microsim --vintage
2024-25`, or `Config.for_vintage("2024-25")`, or set `DATA_VINTAGE` —
which selects the matching source tables **and** the right threshold
automatically. The default is `2023-24`.

> Do not mix vintages (e.g. a £85k-era ONS distribution with £90k-era VAT bands).
> Pick one threshold regime end-to-end; the bunching/notch design lives entirely
> at the threshold.

**ONS reference year.** Each ONS edition's turnover refers mainly to the
financial year before its publication year (note 4 of each workbook): the 2024
edition to FY2022/23, the 2025 edition to FY2023/24 and the 2026 edition to
FY2024/25. The `2024-25` vintage uses the 2026 edition, so its frame and its HMRC
tables refer to the same year, with the £90,000 threshold in force. Until December
2026 it used the 2025 edition. The `2023-24` vintage keeps the 2024 edition, whose
turnover is one year older than its HMRC tables. In late 2025 ONS changed the tool
that assigns SIC codes (note 8 of the 2026 workbook), so sector counts in the 2026
edition are not fully comparable with earlier ones.

| UK enterprises by turnover, £000 | 2025 edition | 2026 edition |
| --- | --: | --: |
| 0–49 | 387,285 | 384,010 |
| 50–99 | 525,225 | 515,275 |
| 100–249 | 873,705 | 884,940 |
| 250–499 | 390,055 | 413,180 |
| 500–999 | 244,225 | 266,715 |
| 1,000–4,999 | 232,795 | 240,305 |
| 5,000 or more | 81,325 | 82,555 |
| Total | 2,734,615 | 2,786,980 |

**HMRC 2023-24 exists in two versions.** The release first published on 6 November
2024 labels 2023-24 "Provisional" (2,178,950 traders, none of unknown turnover).
The release of 3 December 2025 revises it to 2,319,000 traders, including 141,300
of unknown turnover. The `2023-24` vintage uses the revised figures, in
`2023-24/`. The provisional tables, which the paper used until December 2026, are
kept in `archive/2023-24_provisional_2024-11/`. They came from a conversion of
HMRC's file to `.xls`, which is no longer in the repository.

HMRC published a newer release, for 2025-26, on 16 December 2026. It is not in
this repository, and whether it revises 2023-24 or 2024-25 again has not been
checked. "Revised" here always means the December 2025 release.

| Turnover band | Traders, provisional | Traders, revised | Net VAT £m, provisional | Net VAT £m, revised |
| --- | --: | --: | --: | --: |
| Negative or £0 | 216,500 | 216,100 | −2,640 | −2,510 |
| £1 to £85,000 | 678,350 | 671,100 | 1,460 | 1,510 |
| £85,000 to £150,000 | 305,320 | 306,300 | 2,430 | 2,460 |
| £150,000 to £300,000 | 334,470 | 336,500 | 4,590 | 4,660 |
| £300,000 to £500,000 | 184,080 | 185,300 | 3,900 | 3,960 |
| £500,000 to £1m | 180,500 | 181,600 | 6,170 | 6,230 |
| £1m to £10m | 235,060 | 235,900 | 27,520 | 27,660 |
| Over £10m | 44,680 | 44,700 | 129,960 | 128,200 |
| Unknown | 0 | 141,300 | not published | not published |
| Published total | 2,178,950 | 2,319,000 | 173,380 | 172,200 |

### Changing a source

Each vintage in `src/firm_microsim/config.py` (`VINTAGES`) names its HMRC release
(`hmrc_release`) and its ONS edition (`ons_edition`). The loader finds the CSVs
from those keys, so a rebase changes one key.

- **2023-24 on the provisional HMRC figures**:
  `Config.for_vintage("2023-24", hmrc_release="2024-11")`.
- **2024-25 on the ONS 2025 edition**:
  `Config.for_vintage("2024-25", ons_edition="2025")`.
- **A new release or edition**: add the workbook under `raw/`, add it to the
  extract script (`RELEASES` and `EXTRACTS`, or `EDITIONS`) and to `HMRC_SOURCES`
  or `ONS_SOURCES` in `config.py`, set the vintage's key and run `make rebase`.

HMRC's sector table counts traders of unknown turnover and its band rows do not.
The generator scales the sector rows to the total of the known bands, which
allocates the Unknown traders in proportion. This applies to 2024-25 (159,300
traders) and to the revised 2023-24 figures (141,300).

## Official sources

| Source | Publication | Vintage | URL |
| --- | --- | --- | --- |
| ONS | UK Business: Activity, Size and Location, 2024 | 2023-24 | https://www.ons.gov.uk/businessindustryandtrade/business/activitysizeandlocation/datasets/ukbusinessactivitysizeandlocation |
| ONS | UK Business: Activity, Size and Location, 2026 | 2024-25 | https://www.ons.gov.uk/businessindustryandtrade/business/activitysizeandlocation/datasets/ukbusinessactivitysizeandlocation |
| HMRC | Annual UK VAT Statistics 2024 to 2025 (revised 2023-24 column) | 2023-24 | https://www.gov.uk/government/statistics/value-added-tax-vat-annual-statistics |
| HMRC | Annual UK VAT Statistics 2024 to 2025 | 2024-25 | https://www.gov.uk/government/statistics/value-added-tax-vat-annual-statistics |

The raw workbooks are the authoritative inputs. Everything in `processed/` is a
faithful extract of tables inside those workbooks (no modelling applied; band
re-aggregation and totals are noted under each table below), kept as
CSV so the package can read them without an Excel engine. Two scripts
produce them, and `--check` verifies the committed CSVs against the workbooks:

- `scripts/etl_ons_tables.py`: the two ONS tables per edition. It checks each
  workbook's edition, turnover year and SHA-256 and writes `ONS_SOURCES.json`.
- `scripts/etl_hmrc_tables.py`: the HMRC tables for 2024-25 and for the revised
  2023-24 figures, both from the 2024-25 workbook. Each output directory has a
  `HMRC_SOURCES.json` with the workbook, its SHA-256, the release date, the sheet
  behind each CSV, the published totals and the suppressed cells.

The provisional 2023-24 HMRC tables in `archive/` are manual extracts from the
earlier release and have no script.

### Statistical units and universes

Both ONS tables count **enterprises** (Table 8: turnover sizebands; Table 3:
employment sizebands), so their per-SIC totals agree to ONS disclosure rounding.
An earlier 2023-24 employment CSV reproduced Table 18 — **local units**, i.e.
individual sites (3,173,660 against 2,724,775 enterprises) — and was replaced in
issue #37. The generator treats the ONS frame as the modelled population and the
HMRC trader tables as its VAT-registered subset (see the top-level README).

### 2024-25 band re-aggregation note

The HMRC 2024-25 release **splits** the old `£1m–£10m` turnover band into three
(£1m–£1.35m, £1.35m–£1.6m, £1.6m–£10m). To keep the `2024-25/` tables
schema-identical to `2023-24/` (so the generator reads both unchanged), those
three sub-bands are **summed back** into a single `£1m_to_£10m` column. The
`£1_to_Threshold` / `£Threshold_to_£150k` columns in the 2024-25 tables use the
**£90k** threshold.

---

## `raw/`

### `raw/ons/ukbusinessworkbook{2024,2025new,2026}.xlsx`

ONS "UK Business: Activity, Size and Location" workbooks, one per edition. The
2024 edition feeds the `2023-24` vintage and the 2026 edition the `2024-25`
vintage. The 2025 edition stays for comparison. The `ons_*` CSVs are extracted
from their size-band tables (counts of enterprises by SIC division and by
turnover band / employment band). Sheets, band labels and SIC rows are the same
in the 2025 and 2026 editions.

### `raw/hmrc/Annual_UK_VAT_Statistics_2024-25.ods`

HMRC "Annual UK VAT Statistics" 2024 to 2025, published 3 December 2025. It holds
the VAT trader population and net VAT liability by annual turnover band, by trade
sector and by financial year back to 2004-05. Both vintages' `hmrc_*` CSVs are
extracts of it (see the re-aggregation note above for the £1m+ bands).

The archived provisional tables came from `Annual_UK_VAT_Statistics_2023-24.xls`
(sha256 `7de85d149d1e23aeb79f4f9764f59630753283c086adf2cc88726a29a3d7c784`), a
format conversion of the published `.ods` that was removed in December 2026 and
remains in the git history. It was cell-identical in Tables 2, 4a/4b and 5a/5b to both
published versions, which gov.uk no longer serves (both asset URLs now return
the 2024-25 file); archived copies on the Wayback Machine:

| Published 2023-24 file | sha256 |
| --- | --- |
| Original, 6 Nov 2024 (`.ods`) | `630a741db1a231d9a7d674bbc266df471dfae763736c79faa6fa9eb7d813781b` |
| Reissue, 23 Apr 2025 (`.ods`; these tables unchanged) | `96fb80936050f90fc8059ba0bf33ac9f470890584a775284df46c98de849a63a` |

sha256 of the raw files as committed:

| File | sha256 |
| --- | --- |
| `raw/hmrc/Annual_UK_VAT_Statistics_2024-25.ods` | `03593a96d41bc91a7471a96ec2253efa34b21ed080484bb21a4b876391c93f06` |
| `raw/ons/ukbusinessworkbook2024.xlsx` | `c61def5fbfa460efa892af0744d4cc269243c4990170a1f596b20ccda144b7bf` |
| `raw/ons/ukbusinessworkbook2025new.xlsx` | `5e51666eb97e6170051154aa09181fc785558712fa66816d2590aef998a09b6b` |
| `raw/ons/ukbusinessworkbook2026.xlsx` | `f9816fb1fcbe1019ab70b3f5fab7604d6c7d4fbce34b4b1aeb34e9969d3f6d0a` |

---

## `processed/`

The **same six files** below exist under each vintage directory
(`processed/2023-24/` and `processed/2024-25/`) with **identical schemas** — only
the data year, the embedded VAT threshold, and the sector value-column header
(`2023-24` vs `2024-25`) differ. `ons_2026/` holds only the two ONS files and the
archive only the four HMRC files. `config.py` says which directory each vintage
reads. Paths shown below are relative to one of these directories.

All counts are rounded by the publishers, which is why some columns sum
slightly off the printed totals. ONS counts are control-rounded to base 5 for
disclosure. The provisional HMRC 2023-24 release rounds to the nearest 10; the
December 2025 release rounds to the nearest 10 below 10,000 and to the nearest 100 at or
above it (counts and £ million alike). Negative liability cells are net
repayment positions.

### `ons_firm_turnover.csv`

Count of enterprises by SIC division and **turnover band (£ thousands)**, from
**Table 8** (United Kingdom columns) of the ONS UK Business workbook for the
vintage.

- Columns: `SIC Code`, `Description`, then one count column per turnover band,
  then `Total`.
- Turnover bands (units: £ thousand annual turnover):
  - `0-49`
  - `50-99`
  - `100-249`
  - `250-499`
  - `500-999`
  - `1000-4999`
  - `5000+`
- Rows: one per SIC division (SIC codes 01–99), with a final `Total` row.

### `ons_firm_employment.csv`

Count of enterprises by SIC division and **employment size band (number of
employees)**, from **Table 3** (United Kingdom columns) of the ONS UK Business
workbook for the vintage.

- Columns: `SIC Code`, `Description`, then one count column per employment band,
  then `Total`.
- Employment bands (units: number of employees):
  - `0-4`
  - `5-9`
  - `10-19`
  - `20-49`
  - `50-99`
  - `100-249`
  - `250+`
- Rows: one per SIC division (SIC codes 01–99), with a final `Total` row.

### `hmrc_vat_population_by_turnover_band.csv`

Number of VAT-registered traders by **annual turnover band**, from HMRC Annual
VAT Statistics. The scripted files have a single row for their data year. The
archived provisional file has one row per financial year (2004-05 to 2023-24).

- Columns: `Financial_Year`, then one count column per turnover band, then
  `Total`.
- Turnover bands:
  - `Negative_or_Zero`
  - `£1_to_Threshold` (£1 up to the VAT registration threshold)
  - `£Threshold_to_£150k`
  - `£150k_to_£300k`
  - `£300k_to_£500k`
  - `£500k_to_£1m`
  - `£1m_to_£10m`
  - `Greater_than_£10m`
  - `Unknown`
- Note: the band edges are defined relative to the VAT registration
  **threshold** in force for that year (the threshold has been £85,000 for
  recent years and rose to £90,000 in 2024-25), so the `£1_to_Threshold` and
  `£Threshold_to_£150k` boundaries are year-dependent.
- `Total`: the sum of the rounded bands: 2,318,800 in `2023-24/` (published
  2,319,000) and 2,330,500 in `2024-25/` (published 2,330,400). The archived
  provisional file has the published total (2,178,950, band sum 2,178,960).

### `hmrc_vat_liability_by_turnover_band.csv`

Net VAT declared/liability (£ million) by **annual turnover band**, from HMRC
Annual VAT Statistics, with the same year coverage as the population table.

- Columns: `Financial_Year`, then one £m column per turnover band, then `Total`.
- Turnover bands (same definitions as the population table, minus `Unknown`):
  - `Negative_or_Zero`
  - `£1_to_Threshold`
  - `£Threshold_to_£150k`
  - `£150k_to_£300k`
  - `£300k_to_£500k`
  - `£500k_to_£1m`
  - `£1m_to_£10m`
  - `Greater_than_£10m`
- Values are in £ million and may be negative (net repayment positions, e.g. the
  `Negative_or_Zero` band).
- `Total`: the sum of the rounded bands: £172,170m in `2023-24/` (published
  £172,200m) and £177,170m in `2024-25/` (published £177,100m). The archived
  provisional file has the published total (£173,380m, band sum £173,390m).

### `hmrc_vat_population_by_sector.csv`

Number of VAT-registered traders by **trade sector** for the vintage's year
(`2023-24` or `2024-25`), from HMRC Annual VAT Statistics.

- Columns: `Trade_Sector` (5-digit HMRC trade-sector code, e.g. `00001`),
  `Trade_Sub_Sector` (sector description), and a single year column named after
  the vintage (`2023-24` or `2024-25`) holding the trader count.
- Rows: one per trade sub-sector (codes 00001–00099). The archived provisional
  file ends with the published `Total` row (2,178,950); the scripted files have
  none.
- HMRC's `Blank/Unknown` sector row is not extracted (210 traders in 2023-24, 360
  in 2024-25; 250 in the provisional 2023-24 release).
- The package reads this value column positionally (last column), so it is
  robust to the year-named header.

### `hmrc_vat_liability_by_sector.csv`

Net VAT declared/liability (£ million) by **trade sector** for the vintage's year
(`2023-24` or `2024-25`), from HMRC Annual VAT Statistics.

- Columns: `Trade_Sector` (5-digit HMRC trade-sector code), `Trade_Sub_Sector`
  (sector description), and a single year column (`2023-24` or `2024-25`) holding
  net VAT liability in £ million.
- Rows: one per trade sub-sector (codes 00001–00099). Values may be negative
  (net repayment sectors).
- Cells HMRC suppressed (`<30` or `SUPP`) are empty, never filled. In `2024-25/`:
  00007 Mining of metal ores, 00037 Sewerage and 00060 Programming and
  broadcasting (`<30`), and 00012 Tobacco (`SUPP`). In `2023-24/`:
  00005 Mining of coal and lignite and 00012 Tobacco (`SUPP`), 00037 and 00060
  (`<30`). Before December 2026 the 2024-25 cells carried 2023-24 values. This
  table feeds only the sector-liability diagnostic, which is not a calibration
  target, so no calibrated population depends on it.

### `hmrc_vat_population_below_threshold_fine.csv`

Registered traders in £10,000 turnover bands up to the threshold, from **Table
5a2**. HMRC publishes it for 2024-25 only, so it exists only in `2024-25/`. It is
a comparison, not a calibration target.

- Columns: `Financial_Year`, `Band` (HMRC's label), `Lower_£`, `Upper_£`,
  `Traders`. The top band is labelled "to threshold"; its upper edge is £90,000,
  the threshold from 1 April 2024.
- The nine bands above zero sum to 683,800, against 683,700 in Table 5a1.

### `hmrc_frs.csv` and `hmrc_input_output_tax.csv`

By-year series from 2004-05 to the directory's data year. `hmrc_frs.csv` (**Table
7**) has the traders eligible for and using the VAT flat rate scheme.
`hmrc_input_output_tax.csv` (**Table 9**) has total input tax, output tax and net
Home VAT liability in £ million. Neither is a calibration target.

---

## `synthetic/`

Holds the **generated** synthetic firm population CSV produced by the
`firm_microsim` package (the model is calibrated to the `processed/` band
tables). This output is **not committed** to the repository — it is regenerated
by running the package. Only `.gitkeep` is tracked so the directory exists on a
fresh clone. See the top-level README / package docs for the generation command.

The synthetic population CSVs are not tracked: `.gitignore` excludes
`data/synthetic/*.csv` (no Git LFS involved), and the pipeline regenerates
them from the committed raw workbooks.

`data/processed/obr_vat_bunching.csv` holds the OBR's £1,000-band business
counts from the Economic and Fiscal Outlook, March 2023, Box 3.3 ("The impact of
the frozen VAT registration threshold"), Chart 3.C, taken from sheet C3.C of the
chapter-3 charts-and-tables workbook (OGL v3.0; workbook sha256
`bbd93969eb77460be10dd5cee5d0442f3484002b222940a1e986a4135abc2fcd`, fetched
2026-11-22). The values equal the workbook cells (rounded to 3 dp), extracted
as documented in `scripts/plot_obr_bunching.py`. Units are thousands of
businesses per £1,000 turnover band; the source does not state its universe or
bin convention (the loader assumes `(lo, lo+1]`). The 2025-26 column is a
projection under a frozen £85,000 threshold, which was not realised (the
threshold rose to £90,000 in April 2024). The 2023-24 calibration interpolates
the 2019-20 outturn and the 2025-26 projection columns
(`src/firm_microsim/data_loader.py`).
