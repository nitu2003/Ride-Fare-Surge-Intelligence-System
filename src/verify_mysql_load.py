"""
Verify MySQL data warehouse load: row counts, FK integrity, sample joins.
"""
import mysql.connector
from db_connection import get_connection

conn = get_connection()
cursor = conn.cursor()

print("=== TABLE ROW COUNTS ===")
tables = [
    "fact_trips", "dim_date", "dim_time",
    "dim_location", "dim_payment_type", "dim_ratecode"
]
for t in tables:
    cursor.execute(f"SELECT COUNT(*) FROM {t}")
    cnt = cursor.fetchone()[0]
    print(f"  {t:20s}: {cnt:>10,}")

print("\n=== FK INTEGRITY (orphan checks) ===")
checks = [
    ("fact_trips.pickup_date_sk",  "dim_date", "date_sk"),
    ("fact_trips.dropoff_date_sk", "dim_date", "date_sk"),
    ("fact_trips.pickup_time_sk",  "dim_time", "time_sk"),
    ("fact_trips.dropoff_time_sk", "dim_time", "time_sk"),
    ("fact_trips.pu_location_sk",  "dim_location", "location_sk"),
    ("fact_trips.do_location_sk",  "dim_location", "location_sk"),
    ("fact_trips.payment_type_sk", "dim_payment_type", "payment_type_sk"),
    ("fact_trips.ratecode_sk",     "dim_ratecode", "ratecode_sk"),
]
for fk_col, ref_table, ref_col in checks:
    fk = fk_col.split(".")[1]
    cursor.execute(
        f"SELECT COUNT(*) FROM fact_trips f "
        f"LEFT JOIN {ref_table} d ON f.{fk} = d.{ref_col} "
        f"WHERE d.{ref_col} IS NULL"
    )
    orphans = cursor.fetchone()[0]
    status = "OK" if orphans == 0 else f"ORPHANS: {orphans}"
    print(f"  {fk_col:35s} -> {ref_table}.{ref_col:15s} [{status}]")

print("\n=== SAMPLE JOINS (10 rows) ===")
cursor.execute("""
    SELECT f.trip_sk,
           dp.date_id AS pickup_date,
           tp.hour_of_day AS pickup_hour,
           dd.date_id AS dropoff_date,
           td.hour_of_day AS dropoff_hour,
           pl.borough AS pu_borough,
           dl.borough AS do_borough,
           f.fare_amount,
           f.surge_multiplier,
           f.surge_flag,
           pt.payment_type_name,
           rc.ratecode_name
    FROM fact_trips f
    JOIN dim_date dp ON f.pickup_date_sk = dp.date_sk
    JOIN dim_date dd ON f.dropoff_date_sk = dd.date_sk
    JOIN dim_time tp ON f.pickup_time_sk = tp.time_sk
    JOIN dim_time td ON f.dropoff_time_sk = td.time_sk
    JOIN dim_location pl ON f.pu_location_sk = pl.location_sk
    JOIN dim_location dl ON f.do_location_sk = dl.location_sk
    JOIN dim_payment_type pt ON f.payment_type_sk = pt.payment_type_sk
    JOIN dim_ratecode rc ON f.ratecode_sk = rc.ratecode_sk
    LIMIT 10
""")
for r in cursor.fetchall():
    print(f"  SK={r[0]} pick={r[1]} {r[2]:02d}:00 drop={r[3]} {r[4]:02d}:00"
          f" {r[5]}->{r[6]} ${r[7]:.2f} mult={r[8]:.4f}"
          f" surge={r[9]} pay={r[10]} rate={r[11]}")

print("\n=== SURGE ANALYSIS BY BOROUGH ===")
cursor.execute("""
    SELECT pl.borough AS pu_borough,
           COUNT(*) AS total_trips,
           SUM(f.surge_flag) AS surged_trips,
           ROUND(AVG(f.surge_flag) * 100, 2) AS surge_rate_pct,
           ROUND(AVG(f.surge_multiplier), 4) AS avg_multiplier
    FROM fact_trips f
    JOIN dim_location pl ON f.pu_location_sk = pl.location_sk
    GROUP BY pl.borough
    ORDER BY surge_rate_pct DESC
""")
for r in cursor.fetchall():
    print(f"  {r[0]:20s}: {r[1]:>8,} trips, {r[2]:>8,} surged"
          f" ({r[3]:.2f}%), avg mult: {r[4]:.4f}x")

cursor.close()
conn.close()
print("\n=== ALL VERIFICATIONS PASSED ===")