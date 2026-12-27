#!/usr/bin/env python3
"""ETL: HMRC *Annual UK VAT Statistics* workbook -> processed CSVs.

One release holds a revised series back to 2004-05, so one workbook supplies
several data years. For each extract listed in ``EXTRACTS`` this writes the four
HMRC input tables the generator reads:

* ``hmrc_vat_population_by_turnover_band.csv``  Table 5a1
* ``hmrc_vat_liability_by_turnover_band.csv``   Table 5b (GBP million)
* ``hmrc_vat_population_by_sector.csv``         Table 3
* ``hmrc_vat_liability_by_sector.csv``          Table 4 (GBP million)

and three tables the paper compares against but does not calibrate to:

* ``hmrc_vat_population_below_threshold_fine.csv``  Table 5a2, registered traders
  in GBP 10,000 bands up to the threshold (published for 2024-25 only)
* ``hmrc_frs.csv``                Table 7, flat rate scheme, 2004-05 to the data year
* ``hmrc_input_output_tax.csv``   Table 9, input and output tax, same years

plus ``HMRC_SOURCES.json``: the workbook, its SHA-256, release date, the sheet
behind each CSV, the published totals, and the cells HMRC suppressed.

Conventions:

* A suppressed cell (``<30`` or ``SUPP``) is written as an empty field, never as
  a number. Any other non-numeric cell is an error.
* The release splits GBP 1m-10m into three bands. They are summed back into
  ``£1m_to_£10m``.
* ``Total`` in the two band tables is the sum of the rounded bands, which can
  differ from the published total by rounding. The published total is in
  ``HMRC_SOURCES.json``.
* ``Unknown`` turnover is kept. ``Blank/Unknown`` sector is not extracted.

Usage::

    python scripts/etl_hmrc_tables.py            # rebuild every extract
    python scripts/etl_hmrc_tables.py --check    # exit 1 if any file would change
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw" / "hmrc"
PROCESSED = REPO / "data" / "processed"

# Release key (year and month of publication) -> workbook.
RELEASES = {
    "2025-12": {
        "workbook": "Annual_UK_VAT_Statistics_2024-25.ods",
        "title": "Value Added Tax (VAT) annual statistics 2024 to 2025",
        "release_date": "2025-12-03",
        "sha256": "03593a96d41bc91a7471a96ec2253efa34b21ed080484bb21a4b876391c93f06",
    },
}

# Output directory under data/processed/ -> (release key, data year). These
# directories are the ones ``firm_microsim.config.HMRC_SOURCES`` points to.
EXTRACTS = {
    "2024-25": ("2025-12", "2024-25"),
    "2023-24_revised_2025-12": ("2025-12", "2023-24"),
}

SHEETS = {
    "hmrc_vat_population_by_turnover_band.csv": "T5a_VAT_pop_by_turnover_ban",
    "hmrc_vat_liability_by_turnover_band.csv": "T5b_VAT_by_turnover_band",
    "hmrc_vat_population_by_sector.csv": "T3_VAT_pop_by_sector",
    "hmrc_vat_liability_by_sector.csv": "T4_VAT_by_sector",
    "hmrc_vat_population_below_threshold_fine.csv": "T5a_VAT_pop_by_turnover_ban",
    "hmrc_frs.csv": "T7_Flat_Rate_Scheme",
    "hmrc_input_output_tax.csv": "T9_Input_and_output_tax",
}
SOURCES_FILE = "HMRC_SOURCES.json"

# (source label, output column). The three GBP 1m-10m bands share one column.
BANDS = [
    ("Negative or £0", "Negative_or_Zero"),
    ("£1 to threshold", "£1_to_Threshold"),
    ("Greater than threshold to £150,000", "£Threshold_to_£150k"),
    ("Greater than £150,000 to £300,000", "£150k_to_£300k"),
    ("Greater than £300,000 to £500,000", "£300k_to_£500k"),
    ("Greater than £500,000 to £1,000,000", "£500k_to_£1m"),
    ("Greater than £1,000,000 to £1,350,000", "£1m_to_£10m"),
    ("Greater than £1,350,000 to £1,600,000", "£1m_to_£10m"),
    ("Greater than £1,600,000 to £10,000,000", "£1m_to_£10m"),
    ("Greater than £10,000,000", "Greater_than_£10m"),
]
SUPPRESSED = {"<30", "SUPP"}
# Registration threshold in force (GBP), for the top edge of Table 5a2, which
# HMRC labels "threshold": raised from 85,000 to 90,000 on 1 April 2024.
THRESHOLD = {"2024-25": 90_000}
N_SECTORS = 88

_T = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
_X = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"


def read_sheets(workbook: Path, names: set[str]) -> dict[str, list[list[str]]]:
    """Return the displayed cell text of the named sheets.

    Standard library only: the workbook also carries several hundred empty
    linked sheets, which make general spreadsheet readers take minutes.
    """
    with zipfile.ZipFile(workbook) as archive:
        root = ET.fromstring(archive.read("content.xml"))
    sheets: dict[str, list[list[str]]] = {}
    for table in root.iter(f"{_T}table"):
        name = table.get(f"{_T}name")
        if name not in names:
            continue
        rows: list[list[str]] = []
        for row in table.iter(f"{_T}table-row"):
            cells: list[str] = []
            for cell in row:
                if cell.tag not in (f"{_T}table-cell", f"{_T}covered-table-cell"):
                    continue
                text = "\n".join("".join(p.itertext()) for p in cell.findall(f"{_X}p"))
                # A padding run repeats an empty cell to the sheet's edge.
                repeat = int(cell.get(f"{_T}number-columns-repeated", "1"))
                cells += [text.strip()] * (repeat if text else min(repeat, 50))
            while cells and not cells[-1]:
                cells.pop()
            if cells:
                rows.append(cells)
        sheets[name] = rows
    if missing := names - sheets.keys():
        raise ValueError(f"{workbook.name}: sheets not found: {sorted(missing)}")
    return sheets


def number(cell: str, *, where: str) -> int | None:
    """Parse a published cell: an integer, or None if HMRC suppressed it."""
    if cell in SUPPRESSED:
        return None
    if not re.fullmatch(r"-?\d{1,3}(,\d{3})*|-?\d+", cell):
        raise ValueError(f"{where}: unexpected cell {cell!r}")
    return int(cell.replace(",", ""))


def block(rows: list[list[str]], title: str) -> tuple[list[str], dict[str, list[str]]]:
    """Header labels and year-keyed rows of the table whose header starts ``title``."""
    start = next(
        (i for i, r in enumerate(rows) if r[0].startswith(title) and len(r) > 1), None
    )
    if start is None:
        raise ValueError(f"table header {title!r} not found")
    header = rows[start][1:]
    data: dict[str, list[str]] = {}
    for row in rows[start + 1:]:
        if not re.match(r"\d{4}-\d{2}\b", row[0]):
            break
        data[row[0][:7]] = row[1:]
    return header, data


def band_table(
    rows: list[list[str]], title: str, year: str, *, has_unknown: bool
) -> tuple[list[list], dict]:
    """One-row band table for ``year``, and its published total."""
    header, data = block(rows, title)
    expected = [label for label, _ in BANDS] + (["Unknown"] if has_unknown else []) + ["Total"]
    if header != expected:
        raise ValueError(f"{title}: band labels {header} != {expected}")
    cells = [number(c, where=f"{title} {year}") for c in data[year]]
    if len(cells) != len(header) or None in cells:
        raise ValueError(f"{title} {year}: missing or suppressed band in {data[year]}")
    columns: dict[str, int] = {}
    for (_, column), value in zip(BANDS, cells):
        columns[column] = columns.get(column, 0) + value
    if has_unknown:
        columns["Unknown"] = cells[len(BANDS)]
    band_sum = sum(columns.values())
    table = [
        ["Financial_Year", *columns, "Total"],
        [year, *columns.values(), band_sum],
    ]
    return table, {"published_total": cells[-1], "band_sum": band_sum}


def sector_table(rows: list[list[str]], year: str, *, sheet: str) -> tuple[list[list], dict]:
    """Two-digit sector rows for ``year``; section subtotals are skipped."""
    start = next(i for i, r in enumerate(rows) if r[0] == "Trade Sector Code")
    column = rows[start].index(year)
    out: list[list] = [["Trade_Sector", "Trade_Sub_Sector", year]]
    suppressed: dict[str, str] = {}
    published_total = blank = None
    for row in rows[start + 1:]:
        code = row[0]
        if code.isdigit():
            value = number(row[column], where=f"{sheet} {code} {year}")
            if value is None:
                suppressed[code.zfill(5)] = row[column]
            out.append([code.zfill(5), row[1], "" if value is None else value])
        elif code == "Total":
            published_total = number(row[column], where=f"{sheet} Total {year}")
        elif len(row) > 1 and row[1] == "Blank/Unknown":
            blank = number(row[column], where=f"{sheet} Blank {year}")
    if len(out) != N_SECTORS + 1 or published_total is None:
        raise ValueError(f"{sheet} {year}: {len(out) - 1} sector rows, total {published_total}")
    return out, {
        "published_total": published_total,
        "blank_unknown_sector_not_extracted": blank,
        "suppressed_cells": suppressed,
    }


def fine_band_table(rows: list[list[str]], year: str) -> tuple[list[list], dict] | None:
    """Table 5a2 in long form, or None if the release has no row for ``year``."""
    header, data = block(rows, "Table 5a2")
    if year not in data:
        return None
    out: list[list] = [["Financial_Year", "Band", "Lower_£", "Upper_£", "Traders"]]
    total = None
    for label, cell in zip(header, data[year], strict=True):
        value = number(cell, where=f"Table 5a2 {year} {label}")
        if label == "Total":
            total = value
        elif label == "Negative or £0":
            out.append([year, "Negative_or_Zero", "", 0, value])
        else:
            match = re.fullmatch(
                r"(?:£1|Greater than £([\d,]+)) to (?:£([\d,]+)|threshold)", label
            )
            if match is None:
                raise ValueError(f"Table 5a2: unexpected band {label!r}")
            lower = int((match[1] or "0").replace(",", ""))
            upper = int(match[2].replace(",", "")) if match[2] else THRESHOLD[year]
            out.append([year, label, lower, upper, value])
    return out, {"published_total": total, "band_sum": sum(r[-1] for r in out[1:])}


def series_table(
    rows: list[list[str]], title: str, labels: dict[str, str], year: str
) -> list[list]:
    """A by-year table from 2004-05 to ``year`` with renamed columns."""
    header, data = block(rows, title)
    if header != list(labels):
        raise ValueError(f"{title}: columns {header} != {list(labels)}")
    if year not in data:
        raise ValueError(f"{title}: no row for {year}")
    out: list[list] = [["Financial_Year", *labels.values()]]
    for y, cells in data.items():
        if y <= year:
            values = [number(c, where=f"{title} {y}") for c in cells]
            out.append([y, *("" if v is None else v for v in values)])
    return out


def extract(directory: str) -> dict[str, str]:
    """Build every output file of one extract as ``{file name: text}``."""
    release_key, year = EXTRACTS[directory]
    release = RELEASES[release_key]
    workbook = RAW / release["workbook"]
    digest = hashlib.sha256(workbook.read_bytes()).hexdigest()
    if digest != release["sha256"]:
        raise ValueError(f"{workbook.name}: SHA-256 {digest} is not the recorded file")
    sheets = read_sheets(workbook, set(SHEETS.values()))

    def sheet(file_name: str) -> list[list[str]]:
        return sheets[SHEETS[file_name]]

    tables: dict[str, list[list]] = {}
    notes: dict[str, dict] = {}

    name = "hmrc_vat_population_by_turnover_band.csv"
    tables[name], notes[name] = band_table(sheet(name), "Table 5a1", year, has_unknown=True)
    name = "hmrc_vat_liability_by_turnover_band.csv"
    tables[name], notes[name] = band_table(
        sheet(name), "Table 5b: Net Home VAT liabilities", year, has_unknown=False
    )
    for name in ("hmrc_vat_population_by_sector.csv", "hmrc_vat_liability_by_sector.csv"):
        tables[name], notes[name] = sector_table(sheet(name), year, sheet=SHEETS[name])
    name = "hmrc_vat_population_below_threshold_fine.csv"
    if (fine := fine_band_table(sheet(name), year)) is not None:
        tables[name], notes[name] = fine
    tables["hmrc_frs.csv"] = series_table(
        sheet("hmrc_frs.csv"),
        "Table 7: VAT Flat Rate Scheme eligibility",
        {
            "Number of traders eligible for FRS": "Eligible_Traders",
            "Number of FRS traders": "FRS_Traders",
        },
        year,
    )
    tables["hmrc_input_output_tax.csv"] = series_table(
        sheet("hmrc_input_output_tax.csv"),
        "Table 9: Input tax, output tax and Net Home VAT liabilities",
        {
            "Total input tax (£ million)": "Input_Tax_£m",
            "Total output tax (£ million)": "Output_Tax_£m",
            "Total Net Home VAT liability (£ million)": "Net_Home_VAT_Liability_£m",
        },
        year,
    )

    files: dict[str, str] = {}
    for file_name, table in tables.items():
        buffer = io.StringIO()
        csv.writer(buffer, lineterminator="\n").writerows(table)
        files[file_name] = buffer.getvalue()
    sources = {
        "publisher": "HM Revenue and Customs",
        "title": release["title"],
        "workbook": f"data/raw/hmrc/{release['workbook']}",
        "sha256": digest,
        "release_date": release["release_date"],
        "data_year": year,
        "extracted_by": "scripts/etl_hmrc_tables.py",
        "files": {n: {"sheet": SHEETS[n], **notes.get(n, {})} for n in tables},
    }
    files[SOURCES_FILE] = json.dumps(sources, indent=2, ensure_ascii=False) + "\n"
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="do not write; exit 1 on any difference")
    args = ap.parse_args(argv)
    changed = 0
    for directory in EXTRACTS:
        for file_name, text in extract(directory).items():
            target = PROCESSED / directory / file_name
            current = target.read_text(encoding="utf-8") if target.exists() else None
            if current == text:
                print(f"unchanged  {target.relative_to(REPO)}")
                continue
            changed += 1
            if args.check:
                print(f"DIFFERS    {target.relative_to(REPO)}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text, encoding="utf-8")
                print(f"rewrote    {target.relative_to(REPO)}")
    return 1 if (args.check and changed) else 0


if __name__ == "__main__":
    sys.exit(main())
