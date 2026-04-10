"""
Build Standard Datasets
========================
Creates three working datasets from the step2 chunks:
  - top500_by_cap.parquet    (universe = top 500 by market cap)
  - top500_by_price.parquet  (universe = top 500 by price)
  - top500_by_vol.parquet    (universe = top 500 by volume)

Each contains all permnos that were ever in the top 500 by the
respective criterion during the date range, with their full
history over that range.

Run this once. The playground and backtest scripts then load
these pre-built files directly.

Requires: step2_final/ directory with cleaned parquet chunks.
"""

from main_classes.dataset_builder import DatasetBuilder

CHUNKS_DIR = "intermediate_datasets/step2_final"
START_DATE = "1972-01-03"
END_DATE = "2025-12-31"
TOP_D = 500

builder = DatasetBuilder(CHUNKS_DIR)

# ── Top 500 by market cap ──
builder.build_top_d(
    d=TOP_D, rank_by='cap',
    start_date=START_DATE, end_date=END_DATE,
    output_path='top500_by_cap.parquet',
)

# ── Top 500 by price ──
builder.build_top_d(
    d=TOP_D, rank_by='price',
    start_date=START_DATE, end_date=END_DATE,
    output_path='top500_by_price.parquet',
)

# ── Top 500 by volume (price x volume) ──
builder.build_top_d(
    d=TOP_D, rank_by='vol',
    start_date=START_DATE, end_date=END_DATE,
    output_path='top500_by_vol.parquet',
)

print("\n" + "=" * 60)
print("All datasets built.")
print("=" * 60)