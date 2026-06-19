"""
Ride Fare Surge Intelligence System
====================================
Phase 3 — Feature Engineering Pipeline

Transforms clean trip data (Silver layer) into an enriched feature
set ready for surge analysis and modelling (Gold layer).

Input:  data/processed/trips_clean.parquet
        data/raw/taxi_zone_lookup.csv
Output: data/processed/trips_featured.parquet
        reports/feature_engineering_report.md

Features Created:
    Temporal:     pickup_hour, pickup_day, pickup_weekday, pickup_month,
                  is_weekend, rush_hour_flag
    Geographic:   pickup_borough, dropoff_borough, pickup_zone, dropoff_zone
    Trip Metrics: trip_duration_minutes, trip_speed_mph,
                  fare_per_mile, fare_per_minute
    Surge:        baseline_route_fare, surge_multiplier, surge_flag
"""

import sys
import logging
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Tuple, Optional
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = _PROJECT_ROOT / "data" / "processed"
DATA_RAW = _PROJECT_ROOT / "data" / "raw"
REPORTS_DIR = _PROJECT_ROOT / "reports"

CLEAN_INPUT = DATA_PROCESSED / "trips_clean.parquet"
ZONE_FILE = DATA_RAW / "taxi_zone_lookup.csv"
FEATURED_OUTPUT = DATA_PROCESSED / "trips_featured.parquet"
REPORT_OUTPUT = REPORTS_DIR / "feature_engineering_report.md"

# Rush hour definition (NYC peak taxi demand periods)
RUSH_HOUR_SLOTS = {
    "morning":   list(range(7, 10)),     # 07:00 – 09:59
    "evening":   list(range(16, 20)),    # 16:00 – 19:59
}

# Surge threshold: trip is considered "surged" when fare is > 1.2× baseline
SURGE_MULTIPLIER_THRESHOLD = 1.2

LOGGING_FORMAT = "%(asctime)s | %(levelname)-8s | %(message)s"
LOGGING_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging() -> logging.Logger:
    """Configure and return a module-level logger."""
    logger = logging.getLogger("feature_engineering")
    logger.setLevel(logging.INFO)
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


def _validate_file(path: Path, label: str) -> None:
    """Raise FileNotFoundError if *path* does not exist, log its size."""
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    logger.info(f"{label} found: {path} (size={path.stat().st_size / 1e6:.2f} MB)")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_clean_data(path: Path) -> pd.DataFrame:
    """
    Load the cleaned trip dataset.

    Parameters
    ----------
    path : Path
        Path to trips_clean.parquet.

    Returns
    -------
    pd.DataFrame
        Clean trip DataFrame.
    """
    _validate_file(path, "Clean trip data")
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
        Path to taxi_zone_lookup.csv.

    Returns
    -------
    pd.DataFrame
        Zone lookup with LocationID, Borough, Zone, service_zone.
    """
    _validate_file(path, "Zone lookup")
    df_zones = pd.read_csv(path)
    logger.info(f"Loaded zone lookup: {len(df_zones):,} zones, columns={list(df_zones.columns)}")
    return df_zones


# ---------------------------------------------------------------------------
# Temporal features
# ---------------------------------------------------------------------------

def create_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create temporal features from tpep_pickup_datetime.

    Features:
        pickup_hour       : int (0–23)
        pickup_day        : int (1–31)
        pickup_weekday    : int (0=Monday, 6=Sunday)
        pickup_month      : int (1–12)
        is_weekend        : int (1 if Saturday/Sunday else 0)
        rush_hour_flag    : int (1 if hour in rush-hour slots else 0)

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with tpep_pickup_datetime column.

    Returns
    -------
    pd.DataFrame
        DataFrame with temporal columns appended.
    """
    if "tpep_pickup_datetime" not in df.columns:
        raise ValueError("Column 'tpep_pickup_datetime' is required for temporal features.")

    dt = df["tpep_pickup_datetime"]

    df = df.copy()
    df["pickup_hour"] = dt.dt.hour.astype(np.int8)
    df["pickup_day"] = dt.dt.day.astype(np.int8)
    df["pickup_weekday"] = dt.dt.dayofweek.astype(np.int8)
    df["pickup_month"] = dt.dt.month.astype(np.int8)
    df["is_weekend"] = df["pickup_weekday"].isin([5, 6]).astype(np.int8)
    df["rush_hour_flag"] = df["pickup_hour"].isin(
        RUSH_HOUR_SLOTS["morning"] + RUSH_HOUR_SLOTS["evening"]
    ).astype(np.int8)

    n_weekend = df["is_weekend"].sum()
    n_rush = df["rush_hour_flag"].sum()
    logger.info(
        f"Temporal features created — weekend: {n_weekend:,} ({n_weekend / len(df) * 100:.1f}%), "
        f"rush hour: {n_rush:,} ({n_rush / len(df) * 100:.1f}%)"
    )
    return df


# ---------------------------------------------------------------------------
# Geographic features
# ---------------------------------------------------------------------------

def create_geographic_features(
    df: pd.DataFrame, df_zones: pd.DataFrame
) -> pd.DataFrame:
    """
    Enrich trip data with borough and zone names from taxi zone lookup.

    Features:
        pickup_borough    : str — borough of pickup location
        dropoff_borough   : str — borough of dropoff location
        pickup_zone       : str — zone name of pickup location
        dropoff_zone      : str — zone name of dropoff location

    Parameters
    ----------
    df : pd.DataFrame
        Trip data with PULocationID / DOLocationID columns.
    df_zones : pd.DataFrame
        Zone lookup with LocationID, Borough, Zone columns.

    Returns
    -------
    pd.DataFrame
        DataFrame with geographic columns appended.
    """
    zone_cols = ["LocationID", "Borough", "Zone"]
    missing_cols = [c for c in zone_cols if c not in df_zones.columns]
    if missing_cols:
        raise ValueError(f"Zone lookup missing columns: {missing_cols}")

    df = df.copy()

    # Merge pickup zone info
    zone_map = df_zones[zone_cols].rename(
        columns={"LocationID": "PULocationID", "Borough": "pickup_borough", "Zone": "pickup_zone"}
    )
    df = df.merge(zone_map, on="PULocationID", how="left")

    # Merge dropoff zone info
    zone_map_do = df_zones[zone_cols].rename(
        columns={"LocationID": "DOLocationID", "Borough": "dropoff_borough", "Zone": "dropoff_zone"}
    )
    df = df.merge(zone_map_do, on="DOLocationID", how="left")

    # Count null boroughs (should be 0 since we validated location IDs upstream)
    null_pu = df["pickup_borough"].isnull().sum()
    null_do = df["dropoff_borough"].isnull().sum()
    if null_pu + null_do > 0:
        logger.warning(
            f"Unmatched location IDs — pickup: {null_pu}, dropoff: {null_do} — "
            "filling with 'Unknown'"
        )
        df["pickup_borough"] = df["pickup_borough"].fillna("Unknown")
        df["dropoff_borough"] = df["dropoff_borough"].fillna("Unknown")
        df["pickup_zone"] = df["pickup_zone"].fillna("Unknown")
        df["dropoff_zone"] = df["dropoff_zone"].fillna("Unknown")

    # Borough distribution
    logger.info("Geographic features created — borough breakdown:")
    for borough, count in df["pickup_borough"].value_counts().head(6).items():
        logger.info(f"  {borough:20s}: {count:>8,} ({count/len(df)*100:5.1f}%)")

    return df


# ---------------------------------------------------------------------------
# Trip metrics
# ---------------------------------------------------------------------------

def create_trip_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived trip metric features.

    Features:
        trip_duration_minutes : float — already exists; verified
        trip_speed_mph        : float — distance / (duration / 60)
        fare_per_mile         : float — fare_amount / trip_distance
        fare_per_minute       : float — fare_amount / trip_duration_minutes

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with trip_distance, fare_amount, and
        trip_duration_minutes columns.

    Returns
    -------
    pd.DataFrame
        DataFrame with trip metric columns appended.
    """
    required = ["trip_distance", "fare_amount", "trip_duration_minutes"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for trip metrics: {missing}")

    df = df.copy()

    # Trip speed (mph) — guard against zero duration
    duration_hrs = df["trip_duration_minutes"] / 60.0
    df["trip_speed_mph"] = np.where(
        duration_hrs > 0,
        (df["trip_distance"] / duration_hrs).round(2),
        0.0
    )
    # Cap speed at a reasonable maximum 120 mph (NYC taxis don't go faster)
    df["trip_speed_mph"] = df["trip_speed_mph"].clip(upper=120.0)

    # Fare per mile — guard against zero distance
    df["fare_per_mile"] = np.where(
        df["trip_distance"] > 0,
        (df["fare_amount"] / df["trip_distance"]).round(2),
        0.0
    )

    # Fare per minute — guard against zero duration
    df["fare_per_minute"] = np.where(
        df["trip_duration_minutes"] > 0,
        (df["fare_amount"] / df["trip_duration_minutes"]).round(2),
        0.0
    )

    # Cap extreme values at 99.9th percentile
    for col in ["trip_speed_mph", "fare_per_mile", "fare_per_minute"]:
        cap = df[col].quantile(0.999)
        n_capped = (df[col] > cap).sum()
        df[col] = df[col].clip(upper=cap)
        if n_capped > 0:
            logger.info(f"{col}: {n_capped:,} values capped at {cap:.2f} (99.9th pctl)")

    logger.info(
        f"Trip metrics created — "
        f"avg speed: {df['trip_speed_mph'].mean():.1f} mph, "
        f"avg fare/mile: ${df['fare_per_mile'].mean():.2f}, "
        f"avg fare/min: ${df['fare_per_minute'].mean():.2f}"
    )
    return df


# ---------------------------------------------------------------------------
# Surge simulation
# ---------------------------------------------------------------------------

def compute_baseline_route_fare(df: pd.DataFrame) -> pd.Series:
    """
    Compute the baseline (normal) fare for each route-time combination.

    Baseline = median(fare_amount) grouped by:
        PULocationID, DOLocationID, pickup_hour, pickup_weekday

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with fare_amount and the four grouping columns.

    Returns
    -------
    pd.Series
        baseline_route_fare indexed to align with df (via merge).
    """
    group_cols = ["PULocationID", "DOLocationID", "pickup_hour", "pickup_weekday"]
    missing = [c for c in group_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing grouping columns for baseline fare: {missing}")

    logger.info("Computing baseline route fare (median by PU/DO/hour/weekday) …")
    baseline = (
        df.groupby(group_cols, observed=True)["fare_amount"]
        .median()
        .reset_index()
        .rename(columns={"fare_amount": "baseline_route_fare"})
    )

    n_groups = len(baseline)
    logger.info(f"Baseline computed — {n_groups:,} unique route-time groups")

    # Merge baseline back onto the full DataFrame
    df = df.merge(baseline, on=group_cols, how="left")
    return df["baseline_route_fare"]


def create_surge_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create surge pricing simulation features with production-safe guards.

    Features:
        baseline_route_fare : float — median fare for same route/day/hour
        surge_multiplier    : float — fare_amount / baseline_route_fare
                                      (NaN if baseline < $1.00, capped at 5.0x)
        surge_flag          : int   — 1 if surge_multiplier > 1.2 else 0
                                      (0 if baseline < $1.00)

    Validation guards applied per surge_simulation_validation.md:
        1. If baseline_route_fare < $1.00 → surge_multiplier = NaN, surge_flag = 0
        2. surge_multiplier capped at 5.0x (max realistic NYC taxi surge)

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with fare_amount and the four grouping columns.

    Returns
    -------
    pd.DataFrame
        DataFrame with surge features appended.
    """
    df = df.copy()

    # Compute and attach baseline
    df["baseline_route_fare"] = compute_baseline_route_fare(df)

    # Surge multiplier — guard against zero baseline
    df["surge_multiplier"] = np.where(
        df["baseline_route_fare"] > 0,
        (df["fare_amount"] / df["baseline_route_fare"]).round(4),
        1.0
    )

    # Guard 1: Nullify multiplier for low-baseline groups (< $1.00)
    # These groups have sparse data producing unreliable baseline medians
    low_baseline_mask = df["baseline_route_fare"] < 1.00
    n_low_baseline = low_baseline_mask.sum()
    df.loc[low_baseline_mask, "surge_multiplier"] = np.nan
    df.loc[low_baseline_mask, "surge_flag"] = 0
    logger.info(
        f"Low-baseline groups (< $1.00): {n_low_baseline:,} rows — "
        f"surge_multiplier set to NaN, surge_flag=0"
    )

    # Guard 2: Cap surge_multiplier at 5.0x (max realistic NYC surge)
    SURGE_MULTIPLIER_CAP = 5.0
    n_capped = (df["surge_multiplier"] > SURGE_MULTIPLIER_CAP).sum()
    df["surge_multiplier"] = df["surge_multiplier"].clip(upper=SURGE_MULTIPLIER_CAP)
    logger.info(
        f"Surge multiplier capped at {SURGE_MULTIPLIER_CAP:.1f}x — "
        f"{n_capped:,} rows affected"
    )

    # Surge flag (only for rows where multiplier was not nullified)
    df["surge_flag"] = np.where(
        df["surge_multiplier"].isna(),
        0,
        (df["surge_multiplier"] > SURGE_MULTIPLIER_THRESHOLD).astype(np.int8)
    )

    n_surge = df["surge_flag"].sum()
    pct_surge = n_surge / len(df) * 100
    avg_multiplier = df.loc[df["surge_flag"] == 1, "surge_multiplier"].mean()

    logger.info(
        f"Surge features created — "
        f"surged trips: {n_surge:,} ({pct_surge:.2f}%), "
        f"avg surge multiplier when surged: {avg_multiplier:.4f}"
    )
    return df


# ---------------------------------------------------------------------------
# Feature summary / report generation
# ---------------------------------------------------------------------------

def build_feature_log(df_before: pd.DataFrame, df_after: pd.DataFrame) -> dict:
    """
    Build a structured log of all features created.

    Parameters
    ----------
    df_before : pd.DataFrame
        DataFrame before feature engineering.
    df_after : pd.DataFrame
        DataFrame after feature engineering.

    Returns
    -------
    dict
        Feature engineering log.
    """
    new_cols = [c for c in df_after.columns if c not in df_before.columns]

    geographic = [c for c in new_cols if "borough" in c or "zone" in c]
    temporal = [c for c in new_cols if (c.startswith("pickup_") and c not in geographic) or c in ("is_weekend", "rush_hour_flag")]
    trip_metrics = [c for c in new_cols if c.startswith("trip_") or c.startswith("fare_")]
    surge = [c for c in new_cols if c.startswith("baseline_") or c.startswith("surge_")]

    return {
        "pipeline": "feature_engineering",
        "timestamp": datetime.now().isoformat(),
        "input": {
            "file": str(CLEAN_INPUT),
            "rows": len(df_before),
            "columns_before": len(df_before.columns),
        },
        "features_created": {
            "total_new_columns": len(new_cols),
            "column_names": new_cols,
            "by_category": {
                "temporal": {"columns": temporal, "count": len(temporal)},
                "geographic": {"columns": geographic, "count": len(geographic)},
                "trip_metrics": {"columns": trip_metrics, "count": len(trip_metrics)},
                "surge": {"columns": surge, "count": len(surge)},
            },
        },
        "output": {
            "file": str(FEATURED_OUTPUT),
            "rows": len(df_after),
            "columns_after": len(df_after.columns),
        },
        "surge_summary": {
            "total_trips": len(df_after),
            "surged_trips": int(df_after["surge_flag"].sum()),
            "surge_rate_pct": round(df_after["surge_flag"].mean() * 100, 2),
            "avg_surge_multiplier": round(
                df_after.loc[df_after["surge_flag"] == 1, "surge_multiplier"].mean(), 4
            ),
            "baseline_min": round(df_after["baseline_route_fare"].min(), 2),
            "baseline_max": round(df_after["baseline_route_fare"].max(), 2),
            "multiplier_min": round(df_after["surge_multiplier"].min(), 4),
            "multiplier_max": round(df_after["surge_multiplier"].max(), 4),
        },
    }


def generate_report(feature_log: dict, report_path: Path) -> None:
    """
    Write a Markdown feature engineering report.

    Parameters
    ----------
    feature_log : dict
        Feature engineering log from build_feature_log.
    report_path : Path
        Destination for the .md report.
    """
    fc = feature_log["features_created"]
    surge = feature_log["surge_summary"]

    lines = [
        "# Feature Engineering Report",
        "**Ride Fare Surge Intelligence System**  ",
        f"**Generated:** {feature_log['timestamp']}  ",
        "",
        "---",
        "",
        "## 1. Pipeline Overview",
        "",
        f"- **Input file:** `{feature_log['input']['file']}`",
        f"- **Input rows:** {feature_log['input']['rows']:,}",
        f"- **Input columns:** {feature_log['input']['columns_before']}",
        f"- **Output file:** `{feature_log['output']['file']}`",
        f"- **Output rows:** {feature_log['output']['rows']:,}",
        f"- **Output columns:** {feature_log['output']['columns_after']}",
        f"- **New features created:** {fc['total_new_columns']}",
        "",
        "---",
        "",
        "## 2. Feature Categories",
        "",
        "### 2.1 Temporal Features",
        "",
        "| Feature | Type | Description |",
        "|---------|------|-------------|",
        "| `pickup_hour` | int8 | Hour of pickup (0–23) |",
        "| `pickup_day` | int8 | Day of month (1–31) |",
        "| `pickup_weekday` | int8 | Day of week (0=Mon, 6=Sun) |",
        "| `pickup_month` | int8 | Month (1–12) |",
        "| `is_weekend` | int8 | 1 if Saturday/Sunday |",
        "| `rush_hour_flag` | int8 | 1 if hour in 7-9 or 16-19 |",
        "",
        f"*{fc['by_category']['temporal']['count']} temporal features created.*",
        "",
        "### 2.2 Geographic Features",
        "",
        "| Feature | Type | Description |",
        "|---------|------|-------------|",
        "| `pickup_borough` | str | Borough of pickup location |",
        "| `dropoff_borough` | str | Borough of dropoff location |",
        "| `pickup_zone` | str | Taxi zone name of pickup |",
        "| `dropoff_zone` | str | Taxi zone name of dropoff |",
        "",
        f"*{fc['by_category']['geographic']['count']} geographic features created.*",
        "",
        "### 2.3 Trip Metric Features",
        "",
        "| Feature | Type | Description |",
        "|---------|------|-------------|",
        "| `trip_speed_mph` | float64 | Average speed in mph |",
        "| `fare_per_mile` | float64 | Fare amount per mile ($) |",
        "| `fare_per_minute` | float64 | Fare amount per minute ($) |",
        "",
        f"*{fc['by_category']['trip_metrics']['count']} trip metric features created.*",
        "",
        "### 2.4 Surge Simulation Features",
        "",
        "| Feature | Type | Description |",
        "|---------|------|-------------|",
        "| `baseline_route_fare` | float64 | Median fare for same PU/DO/hour/weekday |",
        "| `surge_multiplier` | float64 | fare / baseline_route_fare |",
        "| `surge_flag` | int8 | 1 if surge_multiplier > 1.2 |",
        "",
        f"*{fc['by_category']['surge']['count']} surge features created.*",
        "",
        "---",
        "",
        "## 3. Surge Simulation Summary",
        "",
        "| Metric | Value |",
        "|--------|------:|",
        f"| Total trips | {surge['total_trips']:,} |",
        f"| Trips with surge flag | {surge['surged_trips']:,} |",
        f"| Surge rate | {surge['surge_rate_pct']:.2f}% |",
        f"| Avg surge multiplier (when surged) | {surge['avg_surge_multiplier']:.4f}x |",
        f"| Baseline fare range | ${surge['baseline_min']:.2f} – ${surge['baseline_max']:.2f} |",
        f"| Surge multiplier range | {surge['multiplier_min']:.4f}x – {surge['multiplier_max']:.4f}x |",
        "",
        "---",
        "",
        "## 4. Complete Column List (Output)",
        "",
        "| # | Column | Category |",
        "|---|--------|----------|",
    ]

    # Classify all columns for the output listing
    all_cols = [
        ("VendorID", "raw"), ("tpep_pickup_datetime", "raw"), ("tpep_dropoff_datetime", "raw"),
        ("passenger_count", "raw"), ("trip_distance", "raw"), ("RatecodeID", "raw"),
        ("store_and_fwd_flag", "raw"), ("PULocationID", "raw"), ("DOLocationID", "raw"),
        ("payment_type", "raw"), ("fare_amount", "raw"), ("extra", "raw"),
        ("mta_tax", "raw"), ("tip_amount", "raw"), ("tolls_amount", "raw"),
        ("improvement_surcharge", "raw"), ("total_amount", "raw"), ("congestion_surcharge", "raw"),
        ("Airport_fee", "raw"), ("fare_amount_capped_flag", "raw"),
        ("trip_duration_minutes", "trip_metric"),
    ]
    feat_cols = fc["column_names"]
    for col in feat_cols:
        if col in fc["by_category"]["temporal"]["columns"]:
            cat = "temporal"
        elif col in fc["by_category"]["geographic"]["columns"]:
            cat = "geographic"
        elif col in fc["by_category"]["trip_metrics"]["columns"]:
            cat = "trip_metric"
        elif col in fc["by_category"]["surge"]["columns"]:
            cat = "surge"
        else:
            cat = "other"
        all_cols.append((col, cat))

    for idx, (col, cat) in enumerate(all_cols, start=1):
        lines.append(f"| {idx} | `{col}` | {cat} |")

    lines += [
        "",
        "---",
        "",
        "_Report auto-generated by `src/feature_engineering.py`_",
        "",
    ]

    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Feature engineering report written → {report_path}")


# ---------------------------------------------------------------------------
# Main pipeline orchestrator
# ---------------------------------------------------------------------------

def run_pipeline(
    clean_path: Path = CLEAN_INPUT,
    zone_path: Path = ZONE_FILE,
    featured_output: Path = FEATURED_OUTPUT,
    report_output: Path = REPORT_OUTPUT,
) -> Dict:
    """
    Execute the full feature engineering pipeline.

    Parameters
    ----------
    clean_path : Path
        Path to cleaned trip Parquet.
    zone_path : Path
        Path to taxi zone lookup CSV.
    featured_output : Path
        Destination for featured Parquet.
    report_output : Path
        Destination for Markdown report.

    Returns
    -------
    dict
        Feature engineering log with statistics.
    """
    logger.info("=" * 60)
    logger.info(" FEATURE ENGINEERING PIPELINE — START")
    logger.info("=" * 60)

    _ensure_dirs()

    # --- Load data ---
    df = load_clean_data(clean_path)
    df_zones = load_zone_lookup(zone_path)
    df_before = df.copy()

    # --- 1. Temporal features ---
    df = create_temporal_features(df)

    # --- 2. Geographic features ---
    df = create_geographic_features(df, df_zones)

    # --- 3. Trip metrics ---
    df = create_trip_metrics(df)

    # --- 4. Surge simulation ---
    df = create_surge_features(df)

    # --- Sort for consistency ---
    sort_cols = [c for c in ["tpep_pickup_datetime", "PULocationID", "DOLocationID"]
                 if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)

    # --- Write output ---
    logger.info(f"Writing featured dataset ({len(df):,} rows × {len(df.columns)} cols) → {featured_output}")
    df.to_parquet(featured_output, index=False)

    # --- Build and write report ---
    feature_log = build_feature_log(df_before, df)
    generate_report(feature_log, report_output)

    logger.info("=" * 60)
    logger.info(" FEATURE ENGINEERING PIPELINE — COMPLETE")
    logger.info("=" * 60)
    logger.info(
        f"Summary: {feature_log['input']['rows']:,} input → "
        f"{feature_log['output']['rows']:,} featured "
        f"({feature_log['features_created']['total_new_columns']} new features) | "
        f"Surge rate: {feature_log['surge_summary']['surge_rate_pct']:.2f}%"
    )

    return feature_log


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    log = run_pipeline()
    print(f"\nPipeline complete. Featured data → {FEATURED_OUTPUT}")
    print(f"Feature engineering report → {REPORT_OUTPUT}")