"""Configuration for the synthetic UK firm-population generator.

This is the SINGLE place to change the VAT threshold and all paths,
seeds, and optimizer hyperparameters. The package is intentionally
*single-version*: there is one ``VAT_THRESHOLD`` parameter rather than
separate 85k / 90k scripts. Change it here (or override on the CLI /
in :func:`firm_microsim.generate.generate`) and the entire pipeline,
including band edges and output, follows.

All monetary values are expressed in thousands of pounds (£k) unless
otherwise noted.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

# ---------------------------------------------------------------------------
# Repository layout
# ---------------------------------------------------------------------------
def _default_repo_root() -> Path:
    """Return the checkout root that owns data/, results/, and paper/."""
    if override := os.environ.get("FIRM_MICROSIM_REPO_ROOT"):
        return Path(override).expanduser()

    # Editable installs keep this file at <repo>/src/firm_microsim/config.py.
    source_root = Path(__file__).resolve().parents[2]
    if (source_root / "data" / "processed").exists():
        return source_root

    # Wheel installs may run from a checked-out paper repo.
    cwd = Path.cwd()
    if (cwd / "data" / "processed").exists():
        return cwd

    return source_root


REPO_ROOT: Path = _default_repo_root()

DATA_DIR: Path = REPO_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
SYNTHETIC_DATA_DIR: Path = DATA_DIR / "synthetic"

# Figure outputs live in a top-level results/ directory (snake_case PNGs),
# and the paper sources in paper/ — mirroring the project house style.
RESULTS_DIR: Path = REPO_ROOT / "results"
PAPER_DIR: Path = REPO_ROOT / "paper"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Data vintages
# ---------------------------------------------------------------------------
# The project keeps TWO official-data vintages side by side under
# ``data/processed/<vintage>/``. Switching vintage is a one-liner: set the
# ``DATA_VINTAGE`` env var, pass ``data_vintage=`` to :class:`Config`, or call
# :meth:`Config.for_vintage`. Each vintage pins its own VAT threshold.
#
#   * "2023-24" — baseline matching the paper; £85k registration threshold.
#   * "2024-25" — ONS 2026 + HMRC 2024-25; £90k threshold.
#
# Each vintage also names its sources: the HMRC data year, the HMRC release it
# is read from (year and month of publication), and the ONS edition. To rebase a
# vintage, change its key here, run the extracts (scripts/etl_*.py) and rebuild.
# Until December 2026 the paper used hmrc_release "2024-11" for 2023-24 and
# ons_edition "2025" for 2024-25; both still load.
VINTAGES: Dict[str, Dict[str, Any]] = {
    "2023-24": {
        "threshold": 85.0,
        "hmrc_year": "2023-24",
        "hmrc_release": "2025-12",
        "ons_edition": "2024",
    },
    "2024-25": {
        "threshold": 90.0,
        "hmrc_year": "2024-25",
        "hmrc_release": "2025-12",
        "ons_edition": "2026",
    },
}

# Directory under data/processed/ for each (HMRC data year, HMRC release).
HMRC_SOURCES: Dict[tuple[str, str], str] = {
    # Provisional 2023-24 figures, first published 6 November 2024.
    ("2023-24", "2024-11"): "archive/2023-24_provisional_2024-11",
    # Revised 2023-24 figures, from the release of 3 December 2025.
    ("2023-24", "2025-12"): "2023-24",
    ("2024-25", "2025-12"): "2024-25",
}

# Directory under data/processed/ for each ONS UK Business edition. The
# directory names are the vintages the 2024 and 2025 editions first served.
ONS_SOURCES: Dict[str, str] = {
    "2024": "2023-24",
    "2025": "2024-25",
    "2026": "ons_2026",
}
DEFAULT_VINTAGE: str = os.environ.get("DATA_VINTAGE", "2023-24")

# Standard UK VAT rate. A registered firm's net VAT liability is this rate
# applied to its value added (turnover less inputs):
#   v_i = STANDARD_VAT_RATE * (turnover_i - inputs_i).
# This is the single place the rate is set.
STANDARD_VAT_RATE: float = 0.20

# Processed input file names (placed in PROCESSED_DATA_DIR by an upstream
# ETL process). These map onto the original ONS + HMRC official tables.
INPUT_FILES: Dict[str, str] = {
    "ons_turnover": "ons_firm_turnover.csv",
    "ons_employment": "ons_firm_employment.csv",
    "hmrc_population_band": "hmrc_vat_population_by_turnover_band.csv",
    "hmrc_population_sector": "hmrc_vat_population_by_sector.csv",
    "hmrc_liability_band": "hmrc_vat_liability_by_turnover_band.csv",
    "hmrc_liability_sector": "hmrc_vat_liability_by_sector.csv",
}

# Generic, threshold-agnostic output file name. NOT hardcoded to 85/90.
OUTPUT_FILE: str = "synthetic_firms.csv"


@dataclass(frozen=True)
class Config:
    """Immutable run configuration for the generator.

    Attributes:
        vat_threshold: VAT registration threshold in £thousands. This is the
            single configurable threshold that drives band edges and the
            mandatory-vs-voluntary VAT split. Default 85 (£85k).
        seed: Random seed for full reproducibility (torch + numpy).
        device: Torch device string ('cpu', 'cuda', 'mps').
        n_iterations: Adam optimizer iterations for weight calibration.
        learning_rate: Adam learning rate.
        early_stopping_patience: Iterations without improvement before stopping.
        dropout_keep_rate: Fraction of firm weights kept each training step.
        l1_reg_coef: L1 regularization coefficient on log-weights.
        grad_clip_norm: Max gradient norm for clipping.
        turnover_importance: Importance weight on the 7 turnover-band targets.
        population_importance: Importance weight on the ONS population target.
        sector_importance: Importance weight on HMRC sector targets.
        employment_importance: Importance weight on ONS employment-band targets.
        vat_liability_sector_importance: Weight on VAT-liability-by-sector targets.
        vat_liability_band_importance: Weight on VAT-liability-by-band targets.
        data_dir: Root data directory (overridable for tests / alt layouts).
        hmrc_release: HMRC release to read, e.g. "2025-12". None uses the
            vintage's own (see VINTAGES).
        ons_edition: ONS UK Business edition to read, e.g. "2024". None uses
            the vintage's own.
        processed_dir: Directory holding processed input CSVs. A directory
            outside the vintage layout is read as is, for all six files.
        synthetic_dir: Directory to which the synthetic CSV is written.
        output_file: Output CSV file name (generic, not threshold-specific).
    """

    # --- Data vintage (selects processed-data subdir + default threshold) --
    data_vintage: str = DEFAULT_VINTAGE
    hmrc_release: str | None = None
    ons_edition: str | None = None

    # --- The single configurable threshold -------------------------------
    # Defaults to the vintage's threshold; VAT_THRESHOLD env overrides if set.
    vat_threshold: float | None = None

    # --- Reproducibility / compute ---------------------------------------
    seed: int = 42
    device: str = "cpu"

    # --- Optimizer hyperparameters ---------------------------------------
    n_iterations: int = 1_000
    learning_rate: float = 0.01
    early_stopping_patience: int = 100
    dropout_keep_rate: float = 0.95  # keep 95%, drop 5% each step
    l1_reg_coef: float = 0.01
    grad_clip_norm: float = 1.0

    # --- Multi-objective importance weights ------------------------------
    turnover_importance: float = 5.0  # turnover bands ~5x (most critical)
    population_importance: float = 1.0
    sector_importance: float = 1.0
    employment_importance: float = 1.0
    vat_liability_sector_importance: float = 1.0
    vat_liability_band_importance: float = 2.0
    # Near-threshold OBR £1k-band targets (EFO Mar-2023 Chart C data;
    # applied only at the £85k threshold — see data_loader).
    near_threshold_importance: float = 5.0

    # Whether to include VAT-liability-by-sector as a calibration target.
    # Disabled by default: the model does not yet calibrate the input/output
    # tax structure, so this target is structurally unhittable and competes
    # with the dimensions the analysis relies on. It is still REPORTED as an
    # informational diagnostic (see validate.py). Restore once input/output
    # calibration exists — tracked in the GitHub issues.
    calibrate_vat_liability_sector: bool = False
    # Calibrate the near-threshold £1k-band shape to the OBR Chart C data
    # (2023-24 / £85k vintage only; the chart covers the £85k era).
    calibrate_near_threshold: bool = True

    # --- Fast-iteration stratified sampling -------------------------------
    # 1.0 / 1.0 = full synthetic census (release builds). Lower fractions
    # thin the draws, carrying the removed mass as per-stratum base weights
    # (strata: sector x HMRC band x inside/outside the analysis window), so
    # every calibration target remains a TRUE total at any fraction. The
    # analysis window keeps a higher fraction for near-threshold density
    # resolution; a per-stratum floor protects sparse sector x band cells.
    sample_tail_fraction: float = 1.0
    sample_window_fraction: float = 1.0
    sample_window_lo_k: float = 15.0
    sample_window_hi_k: float = 150.0
    sample_cell_floor: int = 40

    # --- Paths (overridable) ---------------------------------------------
    data_dir: Path = DATA_DIR
    processed_dir: Path = PROCESSED_DATA_DIR / DEFAULT_VINTAGE
    synthetic_dir: Path = SYNTHETIC_DATA_DIR
    output_file: str = OUTPUT_FILE

    input_files: Dict[str, str] = field(default_factory=lambda: dict(INPUT_FILES))

    def __post_init__(self) -> None:
        if self.data_vintage not in VINTAGES:
            raise ValueError(
                f"Unknown vintage {self.data_vintage!r}; "
                f"choose from {sorted(VINTAGES)}"
            )

        # Fail here, not at load time, if a source key is unknown.
        _ = self.hmrc_dir, self.ons_dir

        if self.vat_threshold is None:
            threshold = float(
                os.environ.get(
                    "VAT_THRESHOLD",
                    VINTAGES[self.data_vintage]["threshold"],
                )
            )
            object.__setattr__(self, "vat_threshold", threshold)

        # Keep processed_dir in sync with data_vintage unless the caller
        # passed a bespoke path (e.g. a tmp dir in tests). A path is treated
        # as "canonical" (and thus re-derived from the vintage) if it is the
        # bare processed dir or any known vintage subdir.
        canonical = {PROCESSED_DATA_DIR / v for v in VINTAGES} | {PROCESSED_DATA_DIR}
        if self.processed_dir in canonical:
            object.__setattr__(
                self, "processed_dir", PROCESSED_DATA_DIR / self.data_vintage
            )

    @classmethod
    def for_vintage(cls, vintage: str, **overrides) -> "Config":
        """Build a config for a named data vintage (one-call switch).

        Sets ``data_vintage``, the matching ``vat_threshold``, and the
        ``data/processed/<vintage>/`` input directory consistently. Any
        keyword in ``overrides`` takes precedence (e.g. a custom seed).

        Example:
            >>> Config.for_vintage("2024-25")  # £90k, latest gov data
        """
        if vintage not in VINTAGES:
            raise ValueError(
                f"Unknown vintage {vintage!r}; choose from {sorted(VINTAGES)}"
            )
        params = {
            "data_vintage": vintage,
            "vat_threshold": VINTAGES[vintage]["threshold"],
        }
        params.update(overrides)
        return cls(**params)

    @property
    def hmrc_dir(self) -> Path:
        """Processed directory of this run's HMRC release."""
        vintage = VINTAGES[self.data_vintage]
        key = (vintage["hmrc_year"], self.hmrc_release or vintage["hmrc_release"])
        if key not in HMRC_SOURCES:
            raise ValueError(
                f"No HMRC source for (data year, release) {key}; "
                f"choose from {sorted(HMRC_SOURCES)}"
            )
        return PROCESSED_DATA_DIR / HMRC_SOURCES[key]

    @property
    def ons_dir(self) -> Path:
        """Processed directory of this run's ONS edition."""
        edition = self.ons_edition or VINTAGES[self.data_vintage]["ons_edition"]
        if edition not in ONS_SOURCES:
            raise ValueError(
                f"Unknown ONS edition {edition!r}; choose from {sorted(ONS_SOURCES)}"
            )
        return PROCESSED_DATA_DIR / ONS_SOURCES[edition]

    @property
    def output_path(self) -> Path:
        """Full path to the synthetic output CSV."""
        return self.synthetic_dir / self.output_file

    def input_path(self, key: str) -> Path:
        """Resolve a processed input CSV path by logical key.

        HMRC and ONS tables are looked up separately, so either source can be
        rebased without copying the other. A bespoke ``processed_dir`` holds
        all six files itself.
        """
        directory = self.processed_dir
        if directory == PROCESSED_DATA_DIR / self.data_vintage:
            directory = self.ons_dir if key.startswith("ons_") else self.hmrc_dir
        return directory / self.input_files[key]


# A module-level default instance for convenience / scripting.
DEFAULT_CONFIG = Config()

# Convenience module-level alias: the single threshold value (£k).
VAT_THRESHOLD: float = DEFAULT_CONFIG.vat_threshold
