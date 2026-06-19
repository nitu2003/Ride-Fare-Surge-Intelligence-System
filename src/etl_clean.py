"""
Ride Fare Surge Intelligence System
====================================
Phase 2 — ETL Cleaning Pipeline

Transforms raw NYC Yellow Taxi trip records (Bronze layer) into
clean, validated trip data (Silver layer).

Input:  data/raw/yellow_tripdata_2024-01.parquet
Output: data/processed/trips_clean.parquet
        data/processed/rejected_records.parquet
        reports/etl_cleaning_report.md

Cleaning Rules:
    1. Remove exact duplicate rows
    2. Filter negative fare_amount (< $0)
    3. Filter negative total_amount (< $0)
    4. Filter negative trip duration (dropoff <= pickup)
    5. Remove trips with zero or unreasonably short distance
    6. Cap fare outliers at 99.9th percentile
    7. Validate location IDs against taxi zone lookup
    8. Impute missing values using business-logic defaults
    9. Create trip_duration_minutes feature
"""

import os
import sys
import logging
import json
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Tuple, Optional
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Paths — resolution works whether run from `src/` or project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = _PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = _PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = _PROJECT_ROOT / "reports"

TRIP_FILE = DATA_RAW / "yellow_tripdata_2024-01.parquet"
ZONE_FILE = DATA_RAW / "taxi_zone_lookup.csv"
CLEAN_OUTPUT = DATA_PROCESSED / "trips_clean.parquet"
REJECTED_OUTPUT = DATA_PROCESSED / "rejected_records.parquet"
REPORT_OUTPUT = REPORTS_DIR / "etl_cleaning_report.md"

# Validation thresholds
MAX_FARE_CAP_PERCENTILE = 99.9
MAX_FARE_ABSOLUTE = 500.0
MAX_DISTANCE_MILES = 100.0
MIN_DISTANCE_MILES = 0.1
MAX_TRIP_DURATION_HOURS = 24
MIN_TRIP_DURATION_MINUTES = 0.5  # 30 seconds minimum
MAX_PASSENGER_COUNT = 9  # NYC TLC allows up to 9 in some cases

# Imputation defaults based on business logic
IMPUTE_DEFAULTS = {
    "passenger_count": 1,           # Most common passenger count
    "RatecodeID": 1,                # Standard rate is the default
    "store_and_fwd_flag": "N",      # Majority of records are not stored-and-forwarded
    "congestion_surcharge": 0.0,    # Trips outside congestion zone have no surcharge
    "Airport_fee": 0.0,             # Most trips are not airport pickups
}

LOGGING_FORMAT = "%(asctime)s | %(levelname)-8s | %(message)s"
LOGGING_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging() -> logging.Logger:
    """Configure and return a module-level logger."""
    logger = logging.getLogger("etl_clean")
    logger.setLevel(logging.INFO)

    # Console handler
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(LOGGING_FORMAT, datefmt=LOGGING_DATE_FORMAT))
        logger.addHandler(handler)

    return logger


logger = setup_logging()


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _ensure_dirs() -> None:
    """Create output directories if they do not exist."""
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Output directories verified / created.")


def _validate_file_exists(path: Path, label: str) -> None:
    """Raise FileNotFoundError if *path* does not exist."""
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    logger.info(f"{label} found: {path} (size={path.stat().st_size / 1e6:.2f} MB)")


# ---------------------------------------------------------------------------
# Step 1 — Data ingestion
# ---------------------------------------------------------------------------

def load_trip_data(path: Path) -> pd.DataFrame:
    """
    Load the NYC Yellow Taxi Parquet file.

    Parameters
    ----------
    path : Path
        Path to the Parquet file.

    Returns
    -------
    pd.DataFrame
        Raw trip DataFrame.

    Raises
    ------
    FileNotFoundError
        If the Parquet file does not exist.
    """
    _validate_file_exists(path, "Trip data")
    logger.info("Loading trip data …")
    df = pd.read_parquet(path)
    logger.info(
        f"Loaded {len(df):,} rows × {len(df.columns)} columns | "
        f"Memory: {df.memory_usage(deep=True).sum() / 1e6:.2f} MB"
    )
    return df


def load_zone_lookup(path: Path) -> pd.DataFrame:
    """
    Load the NYC Taxi Zone lookup CSV.

    Parameters
    ----------
    path : Path
        Path to the zone lookup CSV.

    Returns
    -------
    pd.DataFrame
        Zone lookup DataFrame.

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist.
    """
    _validate_file_exists(path, "Zone lookup")
    df_zones = pd.read_csv(path)
    logger.info(f"Loaded zone lookup: {len(df_zones):,} zones, columns={list(df_zones.columns)}")
    return df_zones


# ---------------------------------------------------------------------------
# Step 2 — Duplicate removal
# ---------------------------------------------------------------------------

def remove_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove exact duplicate rows, keeping the first occurrence.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (deduplicated DataFrame, rejected duplicate DataFrame).
    """
    before = len(df)
    mask_duplicates = df.duplicated(keep="first")
    df_clean = df[~mask_duplicates].copy()
    df_rejected = df[mask_duplicates].copy()

    n_dupes = mask_duplicates.sum()
    logger.info(
        f"Duplicates removed: {n_dupes:,} rows "
        f"({n_dupes / before * 100:.4f}% of input)"
    )
    if n_dupes > 0:
        df_rejected["rejection_reason"] = "exact_duplicate"

    return df_clean, df_rejected


# ---------------------------------------------------------------------------
# Step 3 — Negative / invalid value filters
# ---------------------------------------------------------------------------

def filter_negative_fares(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove rows where fare_amount < $0.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (clean DataFrame, rejected DataFrame).
    """
    mask = df["fare_amount"] >= 0
    df_clean = df[mask].copy()
    df_rejected = df[~mask].copy()

    n = (~mask).sum()
    logger.info(f"Negative fare_amount removed: {n:,} rows ({n / len(df) * 100:.4f}%)")
    if n > 0:
        df_rejected["rejection_reason"] = "negative_fare_amount"

    return df_clean, df_rejected


def filter_negative_total_amount(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove rows where total_amount < $0.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (clean DataFrame, rejected DataFrame).
    """
    mask = df["total_amount"] >= 0
    df_clean = df[mask].copy()
    df_rejected = df[~mask].copy()

    n = (~mask).sum()
    logger.info(f"Negative total_amount removed: {n:,} rows ({n / len(df) * 100:.4f}%)")
    if n > 0:
        df_rejected["rejection_reason"] = "negative_total_amount"

    return df_clean, df_rejected


def filter_invalid_durations(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove rows where dropoff time <= pickup time (negative / zero duration).

    Also flags rows where duration < MIN_TRIP_DURATION_MINUTES as invalid.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (clean DataFrame, rejected DataFrame).
    """
    # Calculate preliminary duration for filtering
    duration = (
        df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60.0

    mask = (duration > MIN_TRIP_DURATION_MINUTES) & (duration <= MAX_TRIP_DURATION_HOURS * 60)
    df_clean = df[mask].copy()
    df_rejected = df[~mask].copy()

    n = (~mask).sum()
    logger.info(
        f"Invalid duration removed: {n:,} rows ({n / len(df) * 100:.4f}%) — "
        f"threshold: {MIN_TRIP_DURATION_MINUTES} min to {MAX_TRIP_DURATION_HOURS} hr"
    )
    if n > 0:
        df_rejected["rejection_reason"] = "invalid_trip_duration"

    return df_clean, df_rejected


def filter_zero_distance(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove rows where trip_distance is below MIN_DISTANCE_MILES.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (clean DataFrame, rejected DataFrame).
    """
    mask = df["trip_distance"] >= MIN_DISTANCE_MILES
    df_clean = df[mask].copy()
    df_rejected = df[~mask].copy()

    n = (~mask).sum()
    logger.info(
        f"Zero / short distance removed: {n:,} rows "
        f"({n / len(df) * 100:.4f}%) — threshold ≥ {MIN_DISTANCE_MILES} miles"
    )
    if n > 0:
        df_rejected["rejection_reason"] = "zero_or_short_distance"

    return df_clean, df_rejected


# ---------------------------------------------------------------------------
# Step 4 — Cap fare outliers
# ---------------------------------------------------------------------------

def cap_fare_outliers(
    df: pd.DataFrame, percentile: float = MAX_FARE_CAP_PERCENTILE,
    absolute_max: float = MAX_FARE_ABSOLUTE
) -> pd.DataFrame:
    """
    Cap fare_amount at the specified percentile and an absolute max.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    percentile : float
        Percentile threshold for capping (default 99.9).
    absolute_max : float
        Absolute maximum fare (default 500.0).

    Returns
    -------
    pd.DataFrame
        DataFrame with capped fare_amount.
    """
    cap_value = min(df["fare_amount"].quantile(percentile / 100.0), absolute_max)
    n_capped = (df["fare_amount"] > cap_value).sum()

    df = df.copy()
    df["fare_amount"] = df["fare_amount"].clip(upper=cap_value)
    df["fare_amount_capped_flag"] = False
    df.loc[df["fare_amount"] >= cap_value, "fare_amount_capped_flag"] = True

    logger.info(
        f"Fare outliers capped at ${cap_value:.2f} "
        f"({percentile}th percentile / absolute ${absolute_max}) — "
        f"{n_capped:,} rows affected ({n_capped / len(df) * 100:.4f}%)"
    )
    return df


# ---------------------------------------------------------------------------
# Step 5 — Validate location IDs
# ---------------------------------------------------------------------------

def validate_location_ids(
    df: pd.DataFrame, valid_ids: set
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove rows with invalid PULocationID or DOLocationID.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    valid_ids : set
        Set of valid LocationID values from zone lookup.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (clean DataFrame, rejected DataFrame).
    """
    mask_pu = df["PULocationID"].isin(valid_ids)
    mask_do = df["DOLocationID"].isin(valid_ids)
    mask = mask_pu & mask_do

    df_clean = df[mask].copy()
    df_rejected = df[~mask].copy()

    n = (~mask).sum()
    logger.info(
        f"Invalid location IDs removed: {n:,} rows "
        f"({n / len(df) * 100:.4f}%)"
    )
    if n > 0:
        df_rejected["rejection_reason"] = "invalid_location_id"

    return df_clean, df_rejected


# ---------------------------------------------------------------------------
# Step 6 — Impute missing values
# ---------------------------------------------------------------------------

def impute_missing_values(df: pd.DataFrame, defaults: dict = None) -> pd.DataFrame:
    """
    Impute missing values using business-logic defaults.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    defaults : dict, optional
        Mapping of column -> default value for imputation.

    Returns
    -------
    pd.DataFrame
        DataFrame with missing values imputed.
    """
    if defaults is None:
        defaults = IMPUTE_DEFAULTS

    df = df.copy()
    imputation_log = {}

    for col, default_val in defaults.items():
        if col not in df.columns:
            logger.warning(f"Column '{col}' not found in DataFrame — skipping imputation.")
            continue

        n_missing = df[col].isnull().sum()
        if n_missing == 0:
            continue

        df[col] = df[col].fillna(default_val)
        imputation_log[col] = {
            "n_imputed": int(n_missing),
            "pct_imputed": round(n_missing / len(df) * 100, 4),
            "default_value": str(default_val),
        }
        logger.info(
            f"Imputed '{col}': {n_missing:,} rows ({n_missing / len(df) * 100:.2f}%) "
            f"→ default '{default_val}'"
        )

    # Attach imputation metadata as a custom attribute for the report
    df.attrs["imputation_log"] = imputation_log if imputation_log else None

    return df


# ---------------------------------------------------------------------------
# Step 7 — Create trip_duration_minutes
# ---------------------------------------------------------------------------

def create_trip_duration(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create trip_duration_minutes column from pickup / dropoff datetimes.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame (must contain tpep_pickup_datetime and
        tpep_dropoff_datetime).

    Returns
    -------
    pd.DataFrame
        DataFrame with trip_duration_minutes column appended.
    """
    df = df.copy()
    duration = (
        df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60.0
    df["trip_duration_minutes"] = duration.round(2)

    logger.info(
        f"trip_duration_minutes created — "
        f"mean={df['trip_duration_minutes'].mean():.2f} min, "
        f"median={df['trip_duration_minutes'].median():.2f} min"
    )
    return df


# ---------------------------------------------------------------------------
# Step 8 — Separate rejected records accumulator
# ---------------------------------------------------------------------------

def _accumulate_rejected(
    accumulator: Optional[pd.DataFrame], new_rejected: pd.DataFrame
) -> pd.DataFrame:
    """
    Concatenate a new rejected chunk into the accumulator.

    Parameters
    ----------
    accumulator : pd.DataFrame or None
        Existing rejected records.
    new_rejected : pd.DataFrame
        Newly rejected records to append.

    Returns
    -------
    pd.DataFrame
        Combined rejected records.
    """
    if new_rejected.empty:
        return accumulator
    if accumulator is None or accumulator.empty:
        return new_rejected.copy()
    return pd.concat([accumulator, new_rejected], ignore_index=True)


# ---------------------------------------------------------------------------
# Step 9 — Quality log
# ---------------------------------------------------------------------------

def build_quality_log(
    df_raw: pd.DataFrame,
    df_clean: pd.DataFrame,
    steps_summary: dict,
    imputation_log: Optional[dict],
) -> dict:
    """
    Build a structured data quality log summarising all cleaning steps.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Original raw DataFrame.
    df_clean : pd.DataFrame
        Final cleaned DataFrame.
    steps_summary : dict
        Per-step counts of rejected rows.
    imputation_log : dict or None
        Imputation metadata.

    Returns
    -------
    dict
        Quality log dictionary.
    """
    remaining_cols = set(df_clean.columns) - {"fare_amount_capped_flag"}

    return {
        "pipeline": "etl_clean",
        "timestamp": datetime.now().isoformat(),
        "input": {
            "file": str(TRIP_FILE),
            "rows": len(df_raw),
            "columns": len(df_raw.columns),
            "column_names": list(df_raw.columns),
        },
        "output": {
            "clean_file": str(CLEAN_OUTPUT),
            "clean_rows": len(df_clean),
            "clean_columns": len(remaining_cols),
            "rejected_file": str(REJECTED_OUTPUT),
        },
        "cleaning_steps": steps_summary,
        "imputation": imputation_log if imputation_log else {},
        "summary": {
            "total_input_rows": len(df_raw),
            "total_clean_rows": len(df_clean),
            "total_rejected_rows": len(df_raw) - len(df_clean),
            "retention_rate_pct": round(len(df_clean) / len(df_raw) * 100, 4),
            "rejection_rate_pct": round(
                (len(df_raw) - len(df_clean)) / len(df_raw) * 100, 4
            ),
            "missing_after_imputation": {
                col: int(df_clean[col].isnull().sum())
                for col in df_clean.columns
                if df_clean[col].isnull().sum() > 0
            },
            "data_quality_score": _calculate_quality_score(df_raw, df_clean),
        },
    }


def _calculate_quality_score(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> float:
    """
    Calculate a data quality score between 0 and 100.

    Score components:
      - Completeness: (1 - missing_ratio) × 40
      - Validity: (clean_rows / raw_rows) × 40
      - Consistency: inverse of duplicate ratio × 20

    Parameters
    ----------
    df_raw : pd.DataFrame
        Raw DataFrame.
    df_clean : pd.DataFrame
        Clean DataFrame.

    Returns
    -------
    float
        Quality score (0–100).
    """
    raw_cells = df_raw.shape[0] * df_raw.shape[1]
    clean_cells = df_clean.shape[0] * df_clean.shape[1]
    missing_clean = df_clean.isnull().sum().sum()

    # Completeness (40 points)
    completeness = (1 - (missing_clean / max(clean_cells, 1))) * 40

    # Validity (40 points) — proportion of rows retained
    validity = (len(df_clean) / max(len(df_raw), 1)) * 40

    # Consistency (20 points) — inverse of duplicate ratio
    dup_ratio_raw = df_raw.duplicated(keep="first").sum() / max(len(df_raw), 1)
    consistency = (1 - dup_ratio_raw) * 20

    score = round(completeness + validity + consistency, 2)
    return min(score, 100.0)


# ---------------------------------------------------------------------------
# Step 10 — Generate Markdown report
# ---------------------------------------------------------------------------

def generate_report(qa_log: dict, report_path: Path) -> None:
    """
    Write a human-readable ETL cleaning report in Markdown.

    Parameters
    ----------
    qa_log : dict
        Quality log dictionary from build_quality_log.
    report_path : Path
        Destination path for the .md file.
    """
    lines = [
        "# ETL Cleaning Report",
        f"**Ride Fare Surge Intelligence System**  ",
        f"**Generated:** {qa_log['timestamp']}  ",
        "",
        "---",
        "",
        "## 1. Pipeline Overview",
        "",
        f"- **Input file:** `{qa_log['input']['file']}`",
        f"- **Input rows:** {qa_log['input']['rows']:,}",
        f"- **Input columns:** {qa_log['input']['columns']}",
        f"- **Clean output:** `{qa_log['output']['clean_file']}`",
        f"- **Rejected output:** `{qa_log['output']['rejected_file']}`",
        "",
        "---",
        "",
        "## 2. Cleaning Steps Summary",
        "",
        "| Step | Description | Rows Removed | % of Input |",
        "|------|-------------|-------------:|-----------:|",
    ]

    # Sort steps by order of application
    step_order = [
        "remove_duplicates",
        "negative_fare_amount",
        "negative_total_amount",
        "invalid_trip_duration",
        "zero_or_short_distance",
        "invalid_location_id",
    ]
    step_labels = {
        "remove_duplicates": "Remove exact duplicates",
        "negative_fare_amount": "Filter negative fare_amount (< $0)",
        "negative_total_amount": "Filter negative total_amount (< $0)",
        "invalid_trip_duration": "Filter invalid trip duration",
        "zero_or_short_distance": "Remove zero / short distance trips",
        "invalid_location_id": "Validate location IDs",
    }

    for step_key in step_order:
        info = qa_log["cleaning_steps"].get(step_key, {})
        n_removed = info.get("n_removed", 0)
        pct = info.get("pct_of_input", 0)
        label = step_labels.get(step_key, step_key)
        lines.append(f"| {step_key} | {label} | {n_removed:,} | {pct:.4f}% |")

    lines += [
        "",
        "---",
        "",
        "## 3. Imputation Details",
        "",
    ]

    if qa_log.get("imputation"):
        lines += [
            "| Column | Missing (rows) | Missing (%) | Default Value Used |",
            "|--------|---------------:|------------:|:-------------------|",
        ]
        for col, info in qa_log["imputation"].items():
            lines.append(
                f"| {col} | {info['n_imputed']:,} | {info['pct_imputed']:.2f}% | "
                f"`{info['default_value']}` |"
            )
    else:
        lines.append("_No imputation was performed — no missing values detected._")

    lines += [
        "",
        "---",
        "",
        "## 4. Final Summary",
        "",
        f"| Metric | Value |",
        "|--------|------:|",
        f"| Total input rows | {qa_log['summary']['total_input_rows']:,} |",
        f"| Clean rows retained | {qa_log['summary']['total_clean_rows']:,} |",
        f"| Total rejected rows | {qa_log['summary']['total_rejected_rows']:,} |",
        f"| Retention rate | {qa_log['summary']['retention_rate_pct']:.2f}% |",
        f"| Rejection rate | {qa_log['summary']['rejection_rate_pct']:.2f}% |",
        f"| **Data quality score** | **{qa_log['summary']['data_quality_score']:.2f} / 100** |",
        "",
        "---",
        "",
        "## 5. Column List (Cleaned Dataset)",
        "",
        f"_Total columns: {qa_log['output']['clean_columns']}_",
        "",
        "| # | Column |",
        "|---|--------|",
    ]

    for idx, col in enumerate(qa_log["input"]["column_names"], start=1):
        lines.append(f"| {idx} | `{col}` |")

    lines += [
        "",
        "---",
        "",
        "_Report auto-generated by `src/etl_clean.py`_",
        "",
    ]

    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Cleaning report written → {report_path}")


# ---------------------------------------------------------------------------
# Main pipeline orchestrator
# ---------------------------------------------------------------------------

def run_pipeline(
    trip_path: Path = TRIP_FILE,
    zone_path: Path = ZONE_FILE,
    clean_output: Path = CLEAN_OUTPUT,
    rejected_output: Path = REJECTED_OUTPUT,
    report_output: Path = REPORT_OUTPUT,
) -> Dict:
    """
    Execute the full ETL cleaning pipeline.

    Parameters
    ----------
    trip_path : Path
        Path to raw trip Parquet.
    zone_path : Path
        Path to zone lookup CSV.
    clean_output : Path
        Destination for cleaned Parquet.
    rejected_output : Path
        Destination for rejected records Parquet.
    report_output : Path
        Destination for Markdown cleaning report.

    Returns
    -------
    dict
        Quality log with all pipeline statistics.
    """
    logger.info("=" * 60)
    logger.info(" ETL CLEANING PIPELINE — START")
    logger.info("=" * 60)

    _ensure_dirs()

    # --- Load data ---
    df = load_trip_data(trip_path)
    df_zones = load_zone_lookup(zone_path)
    df_raw = df.copy()

    valid_location_ids = set(df_zones["LocationID"].unique())
    logger.info(f"Valid location IDs: {len(valid_location_ids)}")

    # --- Accumulators ---
    rejected_all: Optional[pd.DataFrame] = None
    steps_summary: Dict = {}

    # 1. Remove duplicates
    df, rejected_dup = remove_duplicates(df)
    steps_summary["remove_duplicates"] = {
        "n_removed": len(rejected_dup),
        "pct_of_input": round(len(rejected_dup) / len(df_raw) * 100, 4),
    }
    rejected_all = _accumulate_rejected(rejected_all, rejected_dup)

    # 2. Filter negative fares
    df, rejected_fare = filter_negative_fares(df)
    steps_summary["negative_fare_amount"] = {
        "n_removed": len(rejected_fare),
        "pct_of_input": round(len(rejected_fare) / len(df_raw) * 100, 4),
    }
    rejected_all = _accumulate_rejected(rejected_all, rejected_fare)

    # 3. Filter negative total_amount
    df, rejected_total = filter_negative_total_amount(df)
    steps_summary["negative_total_amount"] = {
        "n_removed": len(rejected_total),
        "pct_of_input": round(len(rejected_total) / len(df_raw) * 100, 4),
    }
    rejected_all = _accumulate_rejected(rejected_all, rejected_total)

    # 4. Filter invalid durations
    df, rejected_dur = filter_invalid_durations(df)
    steps_summary["invalid_trip_duration"] = {
        "n_removed": len(rejected_dur),
        "pct_of_input": round(len(rejected_dur) / len(df_raw) * 100, 4),
    }
    rejected_all = _accumulate_rejected(rejected_all, rejected_dur)

    # 5. Filter zero / short distance
    df, rejected_dist = filter_zero_distance(df)
    steps_summary["zero_or_short_distance"] = {
        "n_removed": len(rejected_dist),
        "pct_of_input": round(len(rejected_dist) / len(df_raw) * 100, 4),
    }
    rejected_all = _accumulate_rejected(rejected_all, rejected_dist)

    # 6. Validate location IDs
    df, rejected_loc = validate_location_ids(df, valid_location_ids)
    steps_summary["invalid_location_id"] = {
        "n_removed": len(rejected_loc),
        "pct_of_input": round(len(rejected_loc) / len(df_raw) * 100, 4),
    }
    rejected_all = _accumulate_rejected(rejected_all, rejected_loc)

    # 7. Cap fare outliers (in-place on clean data — no rejection)
    df = cap_fare_outliers(df)

    # 8. Impute missing values
    df = impute_missing_values(df)
    imputation_log = df.attrs.pop("imputation_log", None)

    # 9. Create trip_duration_minutes
    df = create_trip_duration(df)

    # 10. Sort clean dataset for consistency
    sort_cols = [c for c in ["tpep_pickup_datetime", "PULocationID", "DOLocationID"]
                 if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)

    # --- Write outputs ---
    logger.info(f"Writing clean dataset ({len(df):,} rows) → {clean_output}")
    df.to_parquet(clean_output, index=False)

    if rejected_all is not None and len(rejected_all) > 0:
        rejected_all = rejected_all.reset_index(drop=True)
        logger.info(f"Writing rejected records ({len(rejected_all):,} rows) → {rejected_output}")
        rejected_all.to_parquet(rejected_output, index=False)
    else:
        # Create empty placeholder
        empty_rejected = pd.DataFrame(columns=list(df_raw.columns) + ["rejection_reason"])
        empty_rejected.to_parquet(rejected_output, index=False)
        logger.info("No rejected records — empty placeholder written.")

    # --- Build and write report ---
    qa_log = build_quality_log(df_raw, df, steps_summary, imputation_log)
    generate_report(qa_log, report_output)

    logger.info("=" * 60)
    logger.info(" ETL CLEANING PIPELINE — COMPLETE")
    logger.info("=" * 60)
    logger.info(
        f"Summary: {qa_log['summary']['total_input_rows']:,} input → "
        f"{qa_log['summary']['total_clean_rows']:,} clean "
        f"({qa_log['summary']['retention_rate_pct']:.2f}%) | "
        f"Quality score: {qa_log['summary']['data_quality_score']:.2f} / 100"
    )

    return qa_log


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    qa_log = run_pipeline()
    print(f"\nPipeline complete. Cleaning report → {REPORT_OUTPUT}")