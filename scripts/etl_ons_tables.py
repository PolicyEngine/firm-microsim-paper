#!/usr/bin/env python3
"""ETL: ONS *UK Business: Activity, Size and Location* workbooks -> processed CSVs.

Rebuilds, for each edition, the two ONS input tables the generator reads:

* ``ons_firm_turnover.csv``   from **Table 8**  — VAT and/or PAYE based
  *enterprises* within region by SIC division and turnover sizeband (£000s),
  United Kingdom columns.
* ``ons_firm_employment.csv`` from **Table 3**  — VAT and/or PAYE based
  *enterprises* within region by SIC division and employment sizeband,
  United Kingdom columns.

Both tables count the same statistical unit (enterprises), so their per-SIC
totals agree to ONS disclosure rounding. Table 18 (local units by employment
sizeband) is NOT used: a local unit is an individual site, and the 2023-24
employment CSV shipped before this script reproduced Table 18 by mistake
(issue #37).

Source layout (2024, 2025 and 2026 editions): row 4 holds the geography header
(``K02000001 United Kingdom`` in column B), row 5 the sizeband labels, rows
6-93 the 88 SIC divisions ``"01 : Description"`` ... ``"99 : ..."`` and row 94
the ``Total`` row. Columns B-I are the UK sizebands plus ``Total``.

Usage::

    python scripts/etl_ons_tables.py            # rebuild every edition
    python scripts/etl_ons_tables.py --check    # exit 1 if any CSV would change
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import openpyxl

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw" / "ons"
PROCESSED = REPO / "data" / "processed"

# Edition -> workbook, output directory under data/processed/ (the ones
# ``firm_microsim.config.ONS_SOURCES`` points to), SHA-256, and the financial
# year the edition's turnover refers to (note 4 of its Notes sheet).
EDITIONS = {
    "2024": {
        "workbook": RAW / "ukbusinessworkbook2024.xlsx",
        "directory": "2023-24",
        "sha256": "c61def5fbfa460efa892af0744d4cc269243c4990170a1f596b20ccda144b7bf",
        "turnover_year": "2022/2023",
    },
    "2025": {
        "workbook": RAW / "ukbusinessworkbook2025new.xlsx",
        "directory": "2024-25",
        "sha256": "5e51666eb97e6170051154aa09181fc785558712fa66816d2590aef998a09b6b",
        "turnover_year": "2023/2024",
    },
    "2026": {
        "workbook": RAW / "ukbusinessworkbook2026.xlsx",
        "directory": "ons_2026",
        "sha256": "f9816fb1fcbe1019ab70b3f5fab7604d6c7d4fbce34b4b1aeb34e9969d3f6d0a",
        "turnover_year": "2024/2025",
    },
}
SOURCES_FILE = "ONS_SOURCES.json"
TABLES = {
    "ons_firm_turnover.csv": ("Table 8", ["0-49", "50-99", "100-249", "250-499", "500-999", "1000-4999", "5000+"]),
    "ons_firm_employment.csv": ("Table 3", ["0-4", "5-9", "10-19", "20-49", "50-99", "100-249", "250+"]),
}
UK_HEADER_ROW = 4
LABEL_ROW = 5
FIRST_DATA_ROW = 6


def sources(edition: str) -> str:
    """Check the workbook is the recorded edition; return its source record."""
    info = EDITIONS[edition]
    workbook = info["workbook"]
    digest = hashlib.sha256(workbook.read_bytes()).hexdigest()
    if digest != info["sha256"]:
        raise ValueError(f"{workbook.name}: SHA-256 {digest} is not the recorded file")
    wb = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    cover = [str(r[0]) for r in wb[wb.sheetnames[0]].iter_rows(values_only=True) if r[0]]
    title = next(c for c in cover if c.startswith("UK Business"))
    published = next(c for c in cover if c.startswith("Date published"))
    if edition not in title:
        raise ValueError(f"{workbook.name}: cover says {title!r}, expected {edition}")
    notes = {str(r[0]): str(r[1]) for r in wb["Notes"].iter_rows(values_only=True) if r[0]}
    if f"financial year {info['turnover_year']}" not in notes["4"]:
        raise ValueError(f"{workbook.name}: note 4 does not give {info['turnover_year']}")
    record = {
        "publisher": "Office for National Statistics",
        "title": title.strip(),
        "workbook": f"data/raw/ons/{workbook.name}",
        "sha256": digest,
        "release_date": published.partition(":")[2].strip(),
        "turnover_financial_year": info["turnover_year"],
        "extracted_by": "scripts/etl_ons_tables.py",
        "files": {name: {"sheet": sheet} for name, (sheet, _) in TABLES.items()},
    }
    return json.dumps(record, indent=2) + "\n"


def extract(workbook: Path, sheet: str, bands: list[str]) -> list[list[str]]:
    wb = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    ws = wb[sheet]
    rows = list(ws.iter_rows(values_only=True))
    uk = str(rows[UK_HEADER_ROW - 1][1])
    if "United Kingdom" not in uk:
        raise ValueError(f"{workbook.name} {sheet}: expected UK header in B4, got {uk!r}")
    labels = [str(v).strip() for v in rows[LABEL_ROW - 1][1:9]]
    if labels != bands + ["Total"]:
        raise ValueError(f"{workbook.name} {sheet}: sizeband labels {labels} != {bands + ['Total']}")
    out = [["SIC Code", "Description"] + bands + ["Total"]]
    for row in rows[FIRST_DATA_ROW - 1:]:
        label = row[0]
        if label is None:
            continue
        label = str(label).strip()
        vals = [int(v) for v in row[1:9]]
        if label == "Total":
            out.append(["", "Total"] + [str(v) for v in vals])
            break
        code, _, desc = label.partition(" : ")
        if not code.isdigit():
            raise ValueError(f"{workbook.name} {sheet}: unexpected row label {label!r}")
        out.append([code.zfill(2), desc.replace(",", ";"), *[str(v) for v in vals]])
    if len(out) != 1 + 88 + 1:
        raise ValueError(f"{workbook.name} {sheet}: expected 88 SIC rows + Total, got {len(out) - 1}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="do not write; exit 1 on any difference")
    args = ap.parse_args(argv)
    changed = 0
    for edition, info in EDITIONS.items():
        files = {SOURCES_FILE: sources(edition)}
        for fname, (sheet, bands) in TABLES.items():
            table = extract(info["workbook"], sheet, bands)
            files[fname] = "\n".join(",".join(r) for r in table) + "\n"
        for fname, text in files.items():
            target = PROCESSED / info["directory"] / fname
            current = target.read_text() if target.exists() else None
            if current == text:
                print(f"unchanged  {target.relative_to(REPO)}")
                continue
            changed += 1
            if args.check:
                print(f"DIFFERS    {target.relative_to(REPO)}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text)
                print(f"rewrote    {target.relative_to(REPO)}")
    return 1 if (args.check and changed) else 0


if __name__ == "__main__":
    sys.exit(main())
