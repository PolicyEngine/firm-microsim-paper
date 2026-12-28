"""The two ONS input tables count the same statistical unit (issue #37)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from firm_microsim.config import (
    HMRC_SOURCES,
    INPUT_FILES,
    ONS_SOURCES,
    PROCESSED_DATA_DIR,
    VINTAGES,
    Config,
)
from firm_microsim.data_loader import load_data, suppressed_sectors

REPO = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sic_rows(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df[~df["Description"].str.contains("Total", na=False) & df["SIC Code"].notna()]


@pytest.mark.parametrize("edition", sorted(ONS_SOURCES))
def test_employment_and_turnover_tables_agree_to_rounding(edition: str) -> None:
    directory = PROCESSED_DATA_DIR / ONS_SOURCES[edition]
    emp = _sic_rows(directory / "ons_firm_employment.csv")
    turn = _sic_rows(directory / "ons_firm_turnover.csv")
    assert len(emp) == len(turn) == 88
    # ONS rounds cells independently to the nearest 5: per-SIC totals may
    # differ by a few units, never by the local-unit/enterprise gap (~15%).
    diff = (emp["Total"].to_numpy() - turn["Total"].to_numpy())
    assert abs(diff).max() <= 20, "employment table is not on the enterprise unit"
    assert abs(emp["Total"].sum() - turn["Total"].sum()) <= 50


@pytest.mark.skipif(
    not (REPO / "data" / "raw" / "ons" / "ukbusinessworkbook2024.xlsx").exists(),
    reason="raw ONS workbooks not present in this checkout",
)
def test_processed_ons_tables_match_etl() -> None:
    """The checked CSVs are exactly what scripts/etl_ons_tables.py produces."""
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "etl_ons_tables.py"), "--check"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# ---------------------------------------------------------------------------
# Source switch: each vintage names an HMRC release and an ONS edition
# ---------------------------------------------------------------------------
HMRC_KEYS = [k for k in INPUT_FILES if k.startswith("hmrc_")]
ONS_KEYS = [k for k in INPUT_FILES if k.startswith("ons_")]
PROVISIONAL, REVISED = "2024-11", "2025-12"


def _with_key(monkeypatch, vintage: str, key: str, value: str) -> Config:
    """The one edit a rebase needs: change one key of one vintage."""
    monkeypatch.setitem(VINTAGES, vintage, {**VINTAGES[vintage], key: value})
    return Config.for_vintage(vintage)


def test_switching_hmrc_release_is_one_key(monkeypatch) -> None:
    provisional = load_data(_with_key(monkeypatch, "2023-24", "hmrc_release", PROVISIONAL))
    revised = load_data(_with_key(monkeypatch, "2023-24", "hmrc_release", REVISED))
    assert provisional.hmrc_bands["£1_to_Threshold"] == 678_350
    assert provisional.vat_liability_bands["£Threshold_to_£150k"] == 2_430
    assert revised.hmrc_bands["£1_to_Threshold"] == 671_100
    assert revised.vat_liability_bands["£Threshold_to_£150k"] == 2_460
    assert provisional.hmrc_population_band.iloc[-1]["Unknown"] == 0
    assert revised.hmrc_population_band.iloc[-1]["Unknown"] == 141_300
    # The ONS frame does not move with the HMRC release.
    assert provisional.ons_total == revised.ons_total


def test_baseline_sources() -> None:
    """The paper's baseline: HMRC's December 2025 release and, for 2024-25,
    the ONS edition whose turnover refers to the same year."""
    assert VINTAGES["2023-24"]["hmrc_release"] == VINTAGES["2024-25"]["hmrc_release"] == REVISED
    assert load_data(Config.for_vintage("2023-24")).hmrc_bands["£1_to_Threshold"] == 671_100
    assert load_data(Config.for_vintage("2024-25")).ons_total == 2_786_980


def test_release_can_be_set_for_one_run() -> None:
    cfg = Config.for_vintage("2023-24", hmrc_release=PROVISIONAL)
    assert load_data(cfg).hmrc_bands["£1_to_Threshold"] == 678_350
    # It survives replace(), which generate() uses for its overrides.
    assert replace(cfg, seed=7).hmrc_dir == cfg.hmrc_dir


def test_ons_edition_is_one_key(monkeypatch) -> None:
    before = _with_key(monkeypatch, "2024-25", "ons_edition", "2025")
    assert {before.input_path(k).parent for k in ONS_KEYS} == {PROCESSED_DATA_DIR / "2024-25"}
    after = _with_key(monkeypatch, "2024-25", "ons_edition", "2026")
    assert [after.input_path(k) for k in HMRC_KEYS] == [before.input_path(k) for k in HMRC_KEYS]
    assert {after.input_path(k).parent for k in ONS_KEYS} == {PROCESSED_DATA_DIR / "ons_2026"}


def test_unknown_sources_are_rejected() -> None:
    with pytest.raises(ValueError, match="No HMRC source"):
        Config.for_vintage("2024-25", hmrc_release=PROVISIONAL)
    with pytest.raises(ValueError, match="Unknown ONS edition"):
        Config.for_vintage("2024-25", ons_edition="1999")


def test_bespoke_directory_is_read_as_is(tmp_path) -> None:
    cfg = Config(processed_dir=tmp_path)
    assert {cfg.input_path(k).parent for k in INPUT_FILES} == {tmp_path}


def test_extract_scripts_write_where_the_config_reads() -> None:
    hmrc, ons = _script("etl_hmrc_tables"), _script("etl_ons_tables")
    written = {(year, release): d for d, (release, year) in hmrc.EXTRACTS.items()}
    assert written.items() <= HMRC_SOURCES.items()
    # The provisional 2023-24 tables are the only ones without an extract.
    assert HMRC_SOURCES.keys() - written.keys() == {("2023-24", PROVISIONAL)}
    assert {e: i["directory"] for e, i in ons.EDITIONS.items()} == ONS_SOURCES


# ---------------------------------------------------------------------------
# Suppressed cells
# ---------------------------------------------------------------------------
def test_suppressed_sector_liability_loads_as_missing() -> None:
    data = load_data(Config.for_vintage("2024-25"))
    assert suppressed_sectors(data.hmrc_liability_sector) == ["00007", "00012", "00037", "00060"]
    assert len(data.hmrc_liability_sector) == 88


def test_missing_calibration_target_is_an_error(tmp_path) -> None:
    source = Config.for_vintage("2024-25")
    for key in INPUT_FILES:
        frame = pd.read_csv(source.input_path(key))
        if key == "hmrc_population_sector":
            frame["2024-25"] = frame["2024-25"].astype(float)
            frame.loc[0, "2024-25"] = float("nan")
        frame.to_csv(tmp_path / INPUT_FILES[key], index=False)
    with pytest.raises(ValueError, match="missing trader count"):
        load_data(Config(data_vintage="2024-25", processed_dir=tmp_path))
