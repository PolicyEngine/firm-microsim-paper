"""The scripted HMRC extract reproduces the committed CSVs and the source cells."""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "etl_hmrc_tables.py"
REVISED = "2023-24_revised_2025-12"

pytestmark = pytest.mark.skipif(
    not (REPO / "data/raw/hmrc/Annual_UK_VAT_Statistics_2024-25.ods").exists(),
    reason="raw HMRC workbook not present in this checkout",
)


@pytest.fixture(scope="module")
def etl():
    spec = importlib.util.spec_from_file_location("etl_hmrc_tables", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def extracts(etl):
    return {directory: etl.extract(directory) for directory in etl.EXTRACTS}


def _rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(text.splitlines()))


def test_check_mode_passes() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--check"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_revised_2023_24_bands_equal_the_workbook_cells(extracts) -> None:
    """Expected values read off sheets T5a and T5b, row 2023-24."""
    files = extracts[REVISED]
    traders = _rows(files["hmrc_vat_population_by_turnover_band.csv"])
    assert [list(r.values()) for r in traders] == [[
        "2023-24", "216100", "671100", "306300", "336500", "185300", "181600",
        str(56_600 + 27_500 + 151_800), "44700", "141300", "2318800",
    ]]
    liability = _rows(files["hmrc_vat_liability_by_turnover_band.csv"])
    assert [list(r.values()) for r in liability] == [[
        "2023-24", "-2510", "1510", "2460", "4660", "3960", "6230",
        str(3_020 + 1_840 + 22_800), "128200", "172170",
    ]]
    # The Total column is the band sum; the published totals are recorded.
    sources = json.loads(files["HMRC_SOURCES.json"])["files"]
    assert sources["hmrc_vat_population_by_turnover_band.csv"]["published_total"] == 2_319_000
    assert sources["hmrc_vat_liability_by_turnover_band.csv"]["published_total"] == 172_200


@pytest.mark.parametrize(
    ("directory", "expected"),
    [
        ("2024-25", {"00007": "<30", "00012": "SUPP", "00037": "<30", "00060": "<30"}),
        (REVISED, {"00005": "SUPP", "00012": "SUPP", "00037": "<30", "00060": "<30"}),
    ],
)
def test_suppressed_cells_are_empty_not_filled(extracts, directory, expected) -> None:
    files = extracts[directory]
    rows = _rows(files["hmrc_vat_liability_by_sector.csv"])
    year = json.loads(files["HMRC_SOURCES.json"])["data_year"]
    assert {r["Trade_Sector"] for r in rows if r[year] == ""} == set(expected)
    recorded = json.loads(files["HMRC_SOURCES.json"])["files"]
    assert recorded["hmrc_vat_liability_by_sector.csv"]["suppressed_cells"] == expected
    counts = _rows(files["hmrc_vat_population_by_sector.csv"])
    assert len(counts) == len(rows) == 88
    assert all(r[year] for r in counts)


def test_sector_counts_add_up_to_the_published_total(extracts) -> None:
    """Rounding only: 88 cells, each within 50 of the unrounded count."""
    for files in extracts.values():
        info = json.loads(files["HMRC_SOURCES.json"])
        note = info["files"]["hmrc_vat_population_by_sector.csv"]
        rows = _rows(files["hmrc_vat_population_by_sector.csv"])
        total = sum(int(r[info["data_year"]]) for r in rows)
        total += note["blank_unknown_sector_not_extracted"]
        assert abs(total - note["published_total"]) < 1_000


def test_fine_bands_below_the_threshold(extracts) -> None:
    """Table 5a2: ten bands that add up to the two coarse bands of Table 5a1."""
    name = "hmrc_vat_population_below_threshold_fine.csv"
    rows = _rows(extracts["2024-25"][name])
    counts = [int(r["Traders"]) for r in rows]
    assert counts == [211_400, 158_700, 89_700, 76_300, 68_600, 64_000,
                      59_800, 56_800, 55_300, 54_600]
    assert [int(r["Upper_£"]) for r in rows] == [0, *range(10_000, 100_000, 10_000)]
    assert abs(sum(counts[1:]) - 683_700) <= 500
    # HMRC publishes this table for 2024-25 only.
    assert name not in extracts[REVISED]


def test_flat_rate_and_input_output_series(extracts) -> None:
    frs = _rows(extracts["2024-25"]["hmrc_frs.csv"])
    assert list(frs[-1].values()) == ["2024-25", "1175500", "176100"]
    tax = _rows(extracts["2024-25"]["hmrc_input_output_tax.csv"])
    assert list(tax[-2].values()) == ["2023-24", "737300", "909500", "172200"]
    assert len(frs) == len(tax) == 21


def test_unexpected_cell_is_an_error(etl) -> None:
    assert etl.number("<30", where="t") is None
    assert etl.number("-2,510", where="t") == -2510
    with pytest.raises(ValueError, match="unexpected cell"):
        etl.number("[x]", where="t")
