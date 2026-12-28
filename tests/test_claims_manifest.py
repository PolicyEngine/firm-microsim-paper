"""Every manuscript headline number traces to a checked artifact (issue #40).

The mutation tests guard the check itself: a changed artifact value must
produce a miss, and ``--check`` must not rewrite ``results/claims.json``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "claims.py"


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], capture_output=True, text=True
    )


def test_claims_manifest_matches_manuscript() -> None:
    before = (REPO / "results" / "claims.json").read_bytes()
    r = _run("--check")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (REPO / "results" / "claims.json").read_bytes() == before


@pytest.fixture()
def tree(tmp_path: Path) -> Path:
    for sub in ("results", "paper"):
        shutil.copytree(REPO / sub, tmp_path / sub,
                        ignore=shutil.ignore_patterns("*.png", "*.pdf", "site", "out"))
    processed = REPO / "data" / "processed"
    for f in (*processed.glob("20*/hmrc_*.csv"), *processed.glob("archive/*/hmrc_*.csv")):
        dest = tmp_path / f.relative_to(REPO)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, dest)
    shutil.copy(REPO / "README.md", tmp_path / "README.md")
    return tmp_path


def _mutate(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text, f"{old!r} not in {path.name}"
    path.write_text(text.replace(old, new, 1))


@pytest.mark.parametrize(
    ("artifact", "old", "new", "key"),
    [
        # flip the sign of the raise-to-£100k costing
        ("reform_menu_common_base.txt", "Location                            -746",
         "Location                            +746", "menu_raise100k"),
        # the in-scope firms within one width above the threshold
        ("dominated_region_mass.txt", "GBP 102,000]: 126,008", "GBP 102,000]: 136,008",
         "count_within_width"),
        # direction of the 15% relief-band total relative to the baseline count
        ("dominated_region_mass.txt", "baseline 126,008, -6.8%", "baseline 126,008, +6.8%",
         "region_firms_pct"),
        # the dominated width in the abstract
        ("dominated_region_mass.txt", "= tau T* = GBP 17,000", "= tau T* = GBP 21,250",
         "width_frontmatter"),
        # the second end of the April 2024 comparison
        ("static_sweep.txt", "never-liable -195.0m", "never-liable -205.0m",
         "anchor_never_2526"),
        # one HMRC band below the threshold
        ("below_threshold_fine_bands.txt", "54,600      86,276", "54,600      76,276",
         "fine_90000"),
        # the April 2024 increase if every firm had been liable before the data year
        ("engine_crosscheck_provenance.json", "-230.5108645247888", "-230.4608645247888",
         "anchor_past_liability_all"),
        # one firm-count cell of the threshold sweep table
        ("static_sweep.txt", "-26.017235", "-27.017235", "sweep_95k"),
    ],
)
def test_changed_artifact_value_is_a_miss(tree, artifact, old, new, key) -> None:
    _mutate(tree / "results" / artifact, old, new)
    assert _run("--root", str(tree)).returncode == 0  # rebuild claims.json
    r = _run("--check", "--root", str(tree))
    assert r.returncode == 1
    assert f"MISS {key}:" in r.stdout, r.stdout


def test_manifest_covers_the_paper_and_marks_carried_numbers() -> None:
    claims = json.loads((REPO / "results" / "claims.json").read_text())
    assert len(claims) >= 100
    carried = {c["key"] for c in claims if c["carried_forward"]}
    seeds = {"seed_E", "seed_b", "seed_raise", "seed_base"}
    assert seeds <= carried or "Not rerun" not in (REPO / "results" / "seed_sensitivity.txt").read_text()
    assert {c["key"] for c in claims if c["key"].startswith("placebo_b")} <= carried or (
        "rebuilt with this version" in (REPO / "results" / "placebo_bunching.txt").read_text())


def test_stale_claims_json_fails_check(tree) -> None:
    _mutate(tree / "results" / "static_sweep.txt", "-26.017235", "-27.017235")
    r = _run("--check", "--root", str(tree))
    assert r.returncode == 1
    assert "STALE" in r.stdout
