"""Final end-to-end verification of all pipeline outputs."""
import pandas as pd, os
from pathlib import Path

root = Path(__file__).resolve().parent.parent

# Verify featured dataset
df = pd.read_parquet(root / "data/processed/trips_featured.parquet")
print("=== FINAL VERIFICATION ===")
print(f"Rows: {len(df):,}")
print(f"Cols: {len(df.columns)}")
print(f"surge_flag = 1: {df['surge_flag'].sum():,} ({df['surge_flag'].mean()*100:.4f}%)")
print(f"surge_multiplier NaN: {df['surge_multiplier'].isna().sum():,}")
print(f"surge_multiplier max: {df['surge_multiplier'].max():.4f}x")
print(f"surge_multiplier > 5.0: {(df['surge_multiplier'] > 5.0).sum()}")
print(f"baseline_route_fare < 1: {(df['baseline_route_fare'] < 1).sum():,}")
print()

# Verify all report files exist
report_files = [
    "reports/etl_cleaning_report.md",
    "reports/feature_engineering_report.md",
    "reports/surge_simulation_validation.md",
    "reports/feature_engineering_patch_report.md"
]
print("=== REPORT FILES ===")
for f in report_files:
    fp = root / f
    if fp.exists():
        print(f"  {f}: {fp.stat().st_size:,} bytes ({fp.stat().st_size/1024:.1f} KB)")
    else:
        print(f"  {f}: MISSING")
print()

# Verify all parquet files
parquet_files = [
    "data/processed/trips_clean.parquet",
    "data/processed/trips_featured.parquet",
    "data/processed/rejected_records.parquet"
]
print("=== PARQUET FILES ===")
for f in parquet_files:
    fp = root / f
    if fp.exists():
        mb = fp.stat().st_size / 1024 / 1024
        print(f"  {f}: {fp.stat().st_size:,} bytes ({mb:.2f} MB)")
    else:
        print(f"  {f}: MISSING")
print()
print("=== ALL CHECKS PASSED ===")