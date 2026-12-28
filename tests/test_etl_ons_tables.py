"""The ONS extract: one record per edition, and the 2026 edition's cells."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw" / "ons"

pytestmark = pytest.mark.skipif(
    not (RAW / "ukbusinessworkbook2026.xlsx").exists(),
    reason="raw ONS workbooks not present in this checkout",
)


@pytest.fixture(scope="module")
def etl():
    spec = importlib.util.spec_from_file_location(
        "etl_ons_tables", REPO / "scripts" / "etl_ons_tables.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("edition", "year"),
    [("2024", "2022/2023"), ("2025", "2023/2024"), ("2026", "2024/2025")],
)
def test_each_edition_states_its_turnover_year(etl, edition, year) -> None:
    record = json.loads(etl.sources(edition))
    assert record["turnover_financial_year"] == year
    assert record["release_date"].endswith(f"September {edition}")


def test_wrong_file_is_rejected(etl, monkeypatch) -> None:
    swapped = {**etl.EDITIONS["2026"], "workbook": etl.EDITIONS["2025"]["workbook"]}
    monkeypatch.setitem(etl.EDITIONS, "2026", swapped)
    with pytest.raises(ValueError, match="is not the recorded file"):
        etl.sources("2026")


def test_2026_uk_totals_equal_the_workbook_cells() -> None:
    """Expected values read off the Total rows of Tables 8 and 3."""
    expected = {
        "ons_firm_turnover.csv":
            [384010, 515275, 884940, 413180, 266715, 240305, 82555, 2786980],
        "ons_firm_employment.csv":
            [2179250, 305115, 160610, 85675, 30150, 14725, 11460, 2786985],
    }
    for name, total in expected.items():
        with open(REPO / "data" / "processed" / "ons_2026" / name) as handle:
            rows = list(csv.reader(handle))
        assert rows[-1][:2] == ["", "Total"]
        assert [int(v) for v in rows[-1][2:]] == total
        # Rounded cells: 88 divisions add up to the total to within rounding.
        assert abs(sum(int(r[-1]) for r in rows[1:-1]) - total[-1]) <= 5 * 88
