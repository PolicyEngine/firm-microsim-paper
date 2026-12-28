"""The committed engine cross-check: complete, passing and in step with the paper.

Reads results/engine_crosscheck.* only, so it needs neither policyengine-uk nor
the synthetic populations. scripts/engine_crosscheck.py writes both files.
"""

from __future__ import annotations

import json
import re

import pytest

from firm_microsim.config import RESULTS_DIR

TOL_COST_M = 0.5
TEXT = (RESULTS_DIR / "engine_crosscheck.txt").read_text()
PROV = json.loads((RESULTS_DIR / "engine_crosscheck_provenance.json").read_text())
RES = PROV["results"]


def test_pins_are_recorded_and_the_draft_status_is_stated():
    assert re.fullmatch(r"[0-9a-f]{40}", PROV["engine"]["commit"])
    assert re.fullmatch(r"[0-9a-f]{40}", PROV["core"]["commit"])
    assert PROV["engine"]["status"] == "unmerged draft"
    for value in (PROV["engine"]["commit"], PROV["core"]["commit"], "unmerged draft",
                  f"PR #{PROV['engine']['pull_request']}"):
        assert value in TEXT
    for population in PROV["populations"].values():
        assert re.fullmatch(r"[0-9a-f]{64}", population["sha256"])


def test_the_text_says_what_the_check_does_not_show():
    assert "What this does not show" in TEXT
    assert "does not validate the data or the costings" in TEXT


@pytest.mark.parametrize("needle", ["/Users/", "/home/", "/private/", "/tmp/"])
def test_no_local_path_is_published(needle):
    assert needle not in TEXT
    assert needle not in json.dumps(PROV)


def test_all_six_checks_ran_and_passed():
    assert [name.split()[0] for name in PROV["checks"]] == list("123456")
    failed = {name: c["detail"] for name, c in PROV["checks"].items() if not c["pass"]}
    assert not failed
    assert "FAIL" not in TEXT


def test_every_registration_difference_has_a_named_cause():
    for row in RES["comparisons"]:
        assert row["causes"]["unexplained"] == 0
        assert sum(row["causes"].values()) == row["registration_differs"]
        assert row["firms_over_tolerance"] == 0
        for path in ("statutory_path", "statutory_all_path"):
            assert row.get(path, {"unexplained": 0})["unexplained"] == 0


def test_the_untestable_assumption_is_stated_with_both_cases():
    assert "ASSUMPTION that one year of data cannot test" in TEXT
    assert "one end of a range, not the Act applied to the data" in TEXT
    for row in RES["anchor"]:
        assert {"engine_statutory_m", "engine_statutory_all_m"} <= row.keys()


def test_firm_level_quantities_agree_at_the_data_year():
    for vintage in RES["data_year"].values():
        assert vintage["registered_flag_vs_paper_rule"] <= 1  # a firm exactly at the threshold
        for key in ("taxable_turnover_m", "input_vat_registered_m",
                    "net_vat_registered_m", "net_vat_above_threshold_m"):
            assert vintage[key]["engine"] == pytest.approx(vintage[key]["paper"], rel=1e-4)


def block(title: str) -> str:
    """The first table under ``title`` in static_sweep.txt, up to a blank line."""
    text = (RESULTS_DIR / "static_sweep.txt").read_text()
    assert title in text, f"{title!r} not found in static_sweep.txt"
    return text[text.index(title):].split("\n\n")[0]


def published_sweep() -> dict[int, float]:
    text = block("Threshold sweep (2024-25 vintage")
    rows = re.findall(r"^\s+(\d+\.\d)\s+(-?\d+\.\d+)\s+-?\d+\.\d+$", text, re.M)
    return {round(float(t) * 1000): float(cost) for t, cost in rows}


def published_anchor() -> dict[str, float]:
    text = block("Anchor reform (85k -> 90k")
    rows = re.findall(r"^\s*(20\d\d-\d\d)\s+(-?\d+\.\d)\s+(-?\d+\.\d)$", text, re.M)
    return {year: float(model) for year, _, model in rows}


STALE = "results/static_sweep.txt has moved: rerun scripts/engine_crosscheck.py"


def test_the_engine_reproduces_the_published_sweep():
    published = published_sweep()
    assert len(published) == len(RES["sweep"]) == 11
    for row in RES["sweep"]:
        assert row["engine_m"] == pytest.approx(
            published[row["threshold"]], abs=TOL_COST_M), STALE


def test_the_engine_reproduces_the_published_anchor():
    published = published_anchor()
    assert len(published) == len(RES["anchor"]) == 5
    for row in RES["anchor"]:
        assert row["engine_headline_m"] == pytest.approx(
            published[row["year"]], abs=TOL_COST_M), STALE


def test_the_engine_reproduces_the_published_raise():
    text = (RESULTS_DIR / "reform_menu_common_base.txt").read_text()
    row = re.search(r"DIRECT band-sum[^:]*:\s*([-+][\d.]+) m", text)
    assert row, "the direct band-sum row was not found in reform_menu_common_base.txt"
    assert RES["raise_to_100k"]["whole_band"]["engine_m"] == pytest.approx(
        float(row.group(1)), abs=TOL_COST_M), STALE
