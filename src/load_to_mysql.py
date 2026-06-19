"""
Ride Fare Surge Intelligence System
====================================
Phase 4 — MySQL Data Warehouse Loader

Loads the featured trip dataset into the star schema:
    ride_fare_surge_dw

Steps:
    1. Load trips_featured.parquet
    2. Populate dim_date (via date range from data)
    3. Populate dim_time (24 hours × buckets)
    4. Populate dim_location (from taxi_zone_lookup.csv)
    5. Populate fact_trips (batch insert with surrogate key lookups)
"""

import sys
import logging
import pandas as pd
import numpy as np
from datetime import datetime, date, time
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from db_connection import get_connection

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURED_FILE = _PROJECT_ROOT / "data" / "processed" / "trips_featured.parquet"
ZONE_FILE = _PROJECT_ROOT / "data" / "raw" / "taxi_zone_lookup.csv"

BATCH_SIZE = 100_000  # rows per INSERT batch

LOGGING_FORMAT = "%(asctime)s | %(levelname)-8s | %(message)s"
LOGGING_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

logger = logging.getLogger("load_to_mysql")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(LOGGING_FORMAT, datefmt=LOGGING_DATE_FORMAT))
    logger.addHandler(handler)

TIME_BUCKET_MAP = {
    0: "Night", 1: "Night", 2: "Night", 3: "Night", 4: "Early Morning",
    5: "Early Morning", 6: "Early Morning",
    7: "Morning", 8: "Morning", 9: "Morning",
    10: "Afternoon", 11: "Afternoon", 12: "Afternoon", 13: "Afternoon",
    14: "Afternoon", 15: "Afternoon",
    16: "Evening", 17: "Evening", 18: "Evening", 19: "Evening",
    20: "Night", 21: "Night", 22: "Night", 23: "Night",
}

RUSH_HOURS = list(range(7, 10)) + list(range(16, 20))

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ---------------------------------------------------------------------------
# Helper: convert numpy types to native Python for MySQL safety
# ---------------------------------------------------------------------------

def _pyval(val):
    """Convert numpy scalar or NaN to Python native type.

    Ensures:
      - numpy int/float/bool → Python native
      - NaN float → None (NULL in SQL)
      - NaN / NaT in object columns → None
      - None stays None
    """
    if val is None:
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return None if np.isnan(val) else float(val)
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, str):
        # Handle string "nan", "NaN", "NAN" etc.
        if val.lower() == "nan" or val == "":
            return None
        return val
    if isinstance(val, (pd._libs.NaTType,)):
        return None
    if isinstance(val, float):
        return None if np.isnan(val) else val
    return val


# ---------------------------------------------------------------------------
# Dimension load: dim_date
# ---------------------------------------------------------------------------

def load_dim_date(cursor, df: pd.DataFrame) -> Dict:
    """
    Populate dim_date from the date range present in the dataset.

    Returns a dict mapping date_id -> date_sk for FK lookups.
    """
    min_date = df["tpep_pickup_datetime"].min().date()
    max_date = df["tpep_pickup_datetime"].max().date()

    logger.info(f"Populating dim_date: {min_date} → {max_date}")

    inserted = 0
    current = min_date
    while current <= max_date:
        dw = current.weekday()  # 0=Mon
        is_weekend = 1 if dw >= 5 else 0
        cursor.execute(
            """INSERT IGNORE INTO dim_date
               (date_id, day_of_month, month_id, month_name, year_id,
                day_of_week, day_name, is_weekend, is_holiday, week_of_year, quarter_id)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 0, %s, %s)""",
            (
                current,
                current.day,
                current.month,
                current.strftime("%B"),
                current.year,
                dw,
                DAY_NAMES[dw],
                is_weekend,
                current.isocalendar()[1],
                (current.month - 1) // 3 + 1,
            ),
        )
        inserted += cursor.rowcount
        current = pd.Timestamp(current) + pd.Timedelta(days=1)
        current = current.date()

    logger.info(f"dim_date: {inserted:,} rows inserted")
    # Build lookup
    cursor.execute("SELECT date_id, date_sk FROM dim_date")
    lookup = {row[0]: row[1] for row in cursor.fetchall()}
    return lookup


# ---------------------------------------------------------------------------
# Dimension load: dim_time
# ---------------------------------------------------------------------------

def load_dim_time(cursor) -> Dict:
    """
    Populate dim_time with 24 rows (one per hour).

    Returns a dict mapping hour_of_day -> time_sk for FK lookups.
    """
    logger.info("Populating dim_time (24 rows) …")
    inserted = 0
    for hour in range(24):
        is_rush = 1 if hour in RUSH_HOURS else 0
        t = time(hour, 0, 0)
        bucket = TIME_BUCKET_MAP[hour]
        cursor.execute(
            """INSERT IGNORE INTO dim_time
               (time_id, hour_of_day, is_rush_hour, time_bucket)
               VALUES (%s, %s, %s, %s)""",
            (t, hour, is_rush, bucket),
        )
        inserted += cursor.rowcount
    logger.info(f"dim_time: {inserted:,} rows inserted")
    cursor.execute("SELECT hour_of_day, time_sk FROM dim_time")
    lookup = {row[0]: row[1] for row in cursor.fetchall()}
    return lookup


# ---------------------------------------------------------------------------
# Dimension load: dim_location
# ---------------------------------------------------------------------------

def load_dim_location(cursor) -> Dict:
    """
    Populate dim_location from taxi_zone_lookup.csv.

    Returns a dict mapping location_id -> location_sk for FK lookups.
    """
    logger.info("Populating dim_location from zone lookup …")
    df_zones = pd.read_csv(ZONE_FILE)
    inserted = 0
    lookup_cache = {}

    for _, row in df_zones.iterrows():
        loc_id = int(row["LocationID"])
        borough = row["Borough"] if pd.notna(row["Borough"]) else "Unknown"
        zone = row["Zone"] if pd.notna(row["Zone"]) else "Unknown"
        service_zone = row["service_zone"] if pd.notna(row.get("service_zone", "")) else None

        cursor.execute(
            """INSERT IGNORE INTO dim_location
               (location_id, borough, zone, service_zone)
               VALUES (%s, %s, %s, %s)""",
            (loc_id, borough, zone, service_zone),
        )
        inserted += cursor.rowcount

    logger.info(f"dim_location: {inserted:,} rows inserted")
    cursor.execute("SELECT location_id, location_sk FROM dim_location")
    lookup = {row[0]: row[1] for row in cursor.fetchall()}
    return lookup


# ---------------------------------------------------------------------------
# Fact load: fact_trips
# ---------------------------------------------------------------------------

def load_fact_trips(
    cursor, df: pd.DataFrame,
    date_lookup: Dict, time_lookup: Dict,
    location_lookup: Dict,
) -> int:
    """
    Batch-insert trip records into fact_trips.

    Parameters
    ----------
    cursor : MySQL cursor
    df : pd.DataFrame
        Featured trip dataset.
    date_lookup : Dict[date, int]
        Mapping date -> date_sk.
    time_lookup : Dict[int, int]
        Mapping hour -> time_sk.
    location_lookup : Dict[int, int]
        Mapping location_id -> location_sk.

    Returns
    -------
    int
        Total rows inserted.
    """
    total = 0
    batch = []
    rows_before = cursor.rowcount

    logger.info(f"Loading fact_trips: {len(df):,} rows in batches of {BATCH_SIZE:,} …")

    for idx, (_, row) in enumerate(df.iterrows()):
        # Resolve surrogate keys
        pu_dt = row["tpep_pickup_datetime"]
        do_dt = row["tpep_dropoff_datetime"]

        try:
            pickup_date_sk = date_lookup.get(pu_dt.date())
            dropoff_date_sk = date_lookup.get(do_dt.date())
            pickup_time_sk = time_lookup.get(int(row["pickup_hour"]))
            dropoff_time_sk = time_lookup.get(int(do_dt.hour))
            pu_loc_sk = location_lookup.get(int(row["PULocationID"]))
            do_loc_sk = location_lookup.get(int(row["DOLocationID"]))
            pay_sk = _pyval(row["payment_type"])
            rate_sk = _pyval(row["RatecodeID"])
        except Exception as e:
            logger.warning(f"Row {idx}: SK lookup failed — {e}. Skipping.")
            continue

        if None in (pickup_date_sk, dropoff_date_sk, pickup_time_sk, dropoff_time_sk,
                     pu_loc_sk, do_loc_sk, pay_sk, rate_sk):
            logger.debug(f"Row {idx}: missing surrogate key — skipping")
            continue

        # Compute dropoff hour for time_sk (default to pickup if midnight)
        dropoff_hour = do_dt.hour if hasattr(do_dt, 'hour') else int(row.get("pickup_hour", 0))
        dropoff_time_sk = time_lookup.get(dropoff_hour, pickup_time_sk)

        batch.append((
            pickup_date_sk, dropoff_date_sk,
            pickup_time_sk, dropoff_time_sk,
            pu_loc_sk, do_loc_sk,
            int(pay_sk) if pay_sk else 1,
            int(rate_sk) if rate_sk and 1 <= rate_sk <= 6 else 1,
            _pyval(row["VendorID"]),
            _pyval(row["passenger_count"]),
            _pyval(row.get("store_and_fwd_flag")),
            _pyval(row["trip_distance"]),
            _pyval(row["fare_amount"]),
            _pyval(row.get("extra", 0)),
            _pyval(row.get("mta_tax", 0)),
            _pyval(row.get("tip_amount", 0)),
            _pyval(row.get("tolls_amount", 0)),
            _pyval(row.get("improvement_surcharge", 0)),
            _pyval(row["total_amount"]),
            _pyval(row.get("congestion_surcharge", 0)),
            _pyval(row.get("Airport_fee", 0)),
            _pyval(row.get("trip_duration_minutes")),
            _pyval(row.get("trip_speed_mph")),
            _pyval(row.get("fare_per_mile")),
            _pyval(row.get("fare_per_minute")),
            _pyval(row.get("baseline_route_fare")),
            _pyval(row.get("surge_multiplier")),
            _pyval(row.get("surge_flag", 0)),
        ))

        # Flush batch
        if len(batch) >= BATCH_SIZE:
            _flush_fact_batch(cursor, batch)
            total += len(batch)
            batch = []

    # Final flush
    if batch:
        _flush_fact_batch(cursor, batch)
        total += len(batch)

    logger.info(f"fact_trips: {total:,} rows inserted")
    return total


def _flush_fact_batch(cursor, batch: List[tuple]) -> None:
    """Execute a batch INSERT into fact_trips."""
    sql = """INSERT INTO fact_trips (
        pickup_date_sk, dropoff_date_sk,
        pickup_time_sk, dropoff_time_sk,
        pu_location_sk, do_location_sk,
        payment_type_sk, ratecode_sk,
        vendor_id, passenger_count, store_and_fwd_flag,
        trip_distance, fare_amount, extra, mta_tax,
        tip_amount, tolls_amount, improvement_surcharge,
        total_amount, congestion_surcharge, airport_fee,
        trip_duration_minutes, trip_speed_mph,
        fare_per_mile, fare_per_minute,
        baseline_route_fare, surge_multiplier, surge_flag
    ) VALUES (
        %s, %s, %s, %s, %s, %s, %s, %s,
        %s, %s, %s,
        %s, %s, %s, %s,
        %s, %s, %s,
        %s, %s, %s,
        %s, %s,
        %s, %s,
        %s, %s, %s
    )"""
    cursor.executemany(sql, batch)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_load() -> Dict:
    """
    Execute the full MySQL load pipeline.

    Returns
    -------
    dict
        Load statistics.
    """
    logger.info("=" * 60)
    logger.info(" MYSQL DATA WAREHOUSE LOAD — START")
    logger.info("=" * 60)

    df = pd.read_parquet(FEATURED_FILE)
    logger.info(f"Loaded featured data: {len(df):,} rows × {len(df.columns)} cols")

    conn = get_connection()
    cursor = conn.cursor()

    try:
        # 1. Load dim_date
        date_lookup = load_dim_date(cursor, df)

        # 2. Load dim_time
        time_lookup = load_dim_time(cursor)

        # 3. Load dim_location
        location_lookup = load_dim_location(cursor)

        # 4. Load fact_trips
        total_facts = load_fact_trips(cursor, df, date_lookup, time_lookup, location_lookup)

        conn.commit()

        stats = {
            "dim_date_rows": len(date_lookup),
            "dim_time_rows": len(time_lookup),
            "dim_location_rows": len(location_lookup),
            "dim_payment_type_rows": 6,
            "dim_ratecode_rows": 6,
            "fact_trips_rows": total_facts,
            "source_rows": len(df),
        }

        logger.info("=" * 60)
        logger.info(" LOAD STATISTICS")
        logger.info("=" * 60)
        for k, v in stats.items():
            logger.info(f"  {k:25s}: {v:>10,}")

        return stats

    finally:
        cursor.close()
        conn.close()


if __name__ == "__main__":
    stats = run_load()
    print(f"\nLoad complete. fact_trips: {stats['fact_trips_rows']:,} rows.")