"""
CRSP Daily Data — Step 1: Pull & Universe Filtering
=====================================================
Pulls daily stock data and cumulative adjustment factors from WRDS,
filters to the investable common-stock universe, merges adjustment
factors, and saves 2-year chunks to disk.

Investment universe definition (from StkSecurityInfoHist):
  - sharetype       = 'NS'   (new shares)
  - securitytype    = 'EQTY' (equity)
  - usincflg        = 'Y'    (US incorporated)
  - issuertype      IN ('ACOR','CORP')  (corporations)
  - securitysubtype = 'COM'  (common stock)
  - primaryexch     IN ('N','A','Q')    (NYSE, AMEX, NASDAQ)
  - conditionaltype IN ('RW','NW')      (real-world / normal)
  - tradingstatusflg = 'A'   (actively trading)

This filters out ADRs, REITs, ETFs, closed-end funds, preferred
shares, when-issued, and when-distributed securities.

Columns pulled from StkDlySecurityData:
  permno, dlycaldt, dlyret, dlyprc, dlyprevprc, dlycap, dlyprevcap,
  dlyprcvol, dlyprcflg, dlyprevprcflg, dlycapflg,
  dlyretmissflg, dlyretdurflg, dlyfacprc, dlydistretflg, dlyclose

Note: dlyprevprc is kept for optional use downstream, but the
preferred approach is to use dlyprc[t-1] instead (avoids adjustment
issues on split days). dlyret is already split/dividend-adjusted
by CRSP and is kept as-is.

Reads from:  WRDS (requires wrds Python package + valid credentials)
Writes to:   OUTPUT_DIR/ as parquet chunks (one per 2-year window)

Date range:  1972-01-01 to present
  - NYSE daily data available from 1926
  - AMEX from 1962, NASDAQ from 1972
  - Starting 1972 ensures all three exchanges are covered
"""

import wrds
import pandas as pd
import numpy as np
import time
import os
import gc

# ──────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────
START_YEAR = 1972
END_YEAR = 2025
CHUNK_SIZE = 2  # years per chunk
OUTPUT_DIR = "step1_chunks"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────
# 1. Establish WRDS connection
# ──────────────────────────────────────────────────────────────────────
print("Connecting to WRDS...")
db = wrds.Connection()

# ──────────────────────────────────────────────────────────────────────
# 2. Pull security info history (small table)
# ──────────────────────────────────────────────────────────────────────
print("Downloading security info history...", end=" ", flush=True)
t0 = time.time()

sec_info = db.raw_sql("""
    SELECT permno, secinfostartdt, secinfoenddt
    FROM crsp.StkSecurityInfoHist
    WHERE sharetype       = 'NS'
      AND securitytype    = 'EQTY'
      AND usincflg        = 'Y'
      AND issuertype      IN ('ACOR', 'CORP')
      AND securitysubtype = 'COM'
      AND primaryexch     IN ('N', 'A', 'Q')
      AND conditionaltype IN ('RW', 'NW')
      AND tradingstatusflg = 'A'
""")

sec_info['secinfostartdt'] = pd.to_datetime(sec_info['secinfostartdt'])
sec_info['secinfoenddt'] = pd.to_datetime(sec_info['secinfoenddt'])
sec_info['permno'] = sec_info['permno'].astype(int)

valid_permnos = set(sec_info['permno'].unique())
print(f"{len(sec_info):,} rows, {len(valid_permnos):,} unique PERMNOs "
      f"in {time.time()-t0:.1f}s")

# ──────────────────────────────────────────────────────────────────────
# 3. Build interval lookup for universe filtering
#    Instead of a memory-expensive cross-join merge, we build a dict:
#      permno -> list of (start, end) intervals
#    Then for each row, we check if its date falls in any interval.
#    This uses O(rows) time and negligible extra memory.
# ──────────────────────────────────────────────────────────────────────
print("Building interval lookup for universe filtering...")

from collections import defaultdict

permno_intervals = defaultdict(list)
for _, row in sec_info.iterrows():
    permno_intervals[row['permno']].append(
        (row['secinfostartdt'], row['secinfoenddt'])
    )

# Sort intervals by start date for each permno (enables early exit)
for p in permno_intervals:
    permno_intervals[p].sort()

del sec_info
gc.collect()


def is_in_universe(permno, date):
    """Check if (permno, date) falls within any valid sec_info interval."""
    intervals = permno_intervals.get(permno)
    if intervals is None:
        return False
    for start, end in intervals:
        if date < start:
            return False  # sorted, so no later interval can match
        if date <= end:
            return True
    return False


def filter_to_universe_fast(chunk_df):
    """
    Filter daily data to rows where permno is in the valid set
    AND the date falls within a valid security info interval.
    
    Uses vectorized permno filter first (fast), then per-group
    interval check only on the survivors (much smaller set than
    a full cross-join).
    """
    # Step 1: quick permno filter
    chunk_df = chunk_df[chunk_df['permno'].isin(valid_permnos)].copy()
    if len(chunk_df) == 0:
        return chunk_df
    
    # Reset index so we have a clean 0..N-1 positional index
    chunk_df = chunk_df.reset_index(drop=True)

    # Step 2: interval check per permno group
    mask = np.zeros(len(chunk_df), dtype=bool)
    
    for permno, group in chunk_df.groupby('permno'):
        intervals = permno_intervals.get(permno)
        if intervals is None:
            continue
        
        dates = group['dlycaldt'].values
        group_mask = np.zeros(len(group), dtype=bool)
        
        for i, d in enumerate(dates):
            d_ts = pd.Timestamp(d)
            for start, end in intervals:
                if d_ts < start:
                    break
                if d_ts <= end:
                    group_mask[i] = True
                    break
        
        # group.index is now guaranteed unique (0..N-1 after reset)
        mask[group.index] = group_mask
    
    return chunk_df[mask].reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────
# 4. Pull daily data in 2-year chunks, filter, save to disk
# ──────────────────────────────────────────────────────────────────────
DAILY_QUERY = """
    SELECT 
        permno, dlycaldt,
        dlyret, dlyprc, dlyprevprc, dlycap, dlyprevcap, dlyprcvol,
        dlyprcflg, dlyprevprcflg, dlycapflg,
        dlyretmissflg, dlyretdurflg, dlyfacprc, dlydistretflg, dlyclose
    FROM crsp.StkDlySecurityData
    WHERE EXTRACT(YEAR FROM dlycaldt) BETWEEN {start_year} AND {end_year}
"""

total_rows = 0
for yr_start in range(START_YEAR, END_YEAR + 1, CHUNK_SIZE):
    yr_end = min(yr_start + CHUNK_SIZE - 1, END_YEAR)
    print(f"\nDaily data {yr_start}–{yr_end}: downloading...", end=" ", flush=True)
    
    t0 = time.time()
    query = DAILY_QUERY.format(start_year=yr_start, end_year=yr_end)
    chunk = db.raw_sql(query)
    chunk['dlycaldt'] = pd.to_datetime(chunk['dlycaldt'])
    chunk['permno'] = chunk['permno'].astype(int)
    dl_time = time.time() - t0
    raw_rows = len(chunk)
    
    # Filter to investable universe
    t1 = time.time()
    chunk = filter_to_universe_fast(chunk)
    filter_time = time.time() - t1
    
    print(f"{raw_rows:,} raw → {len(chunk):,} filtered "
          f"(dl: {dl_time:.1f}s, filter: {filter_time:.1f}s)")
    
    if len(chunk) == 0:
        continue
    
    # Save chunk to disk
    fpath = os.path.join(OUTPUT_DIR, f"daily_{yr_start}_{yr_end}.parquet")
    chunk.to_parquet(fpath, index=False)
    total_rows += len(chunk)
    
    del chunk
    gc.collect()

print(f"\nDaily data total after filtering: {total_rows:,} rows")

# ──────────────────────────────────────────────────────────────────────
# 5. Pull cumulative adjustment factors, filter to valid permnos, save
# ──────────────────────────────────────────────────────────────────────
print("\nDownloading cumulative adjustment factors...")

ADJ_QUERY = """
    SELECT permno, dlycaldt, dlycumfacpr
    FROM crsp.StkDlyCumulativeAdjFactor
    WHERE EXTRACT(YEAR FROM dlycaldt) BETWEEN {start_year} AND {end_year}
"""

for yr_start in range(START_YEAR, END_YEAR + 1, CHUNK_SIZE):
    yr_end = min(yr_start + CHUNK_SIZE - 1, END_YEAR)
    print(f"  Adj factors {yr_start}–{yr_end}...", end=" ", flush=True)
    
    t0 = time.time()
    query = ADJ_QUERY.format(start_year=yr_start, end_year=yr_end)
    chunk = db.raw_sql(query)
    chunk['dlycaldt'] = pd.to_datetime(chunk['dlycaldt'])
    chunk['permno'] = chunk['permno'].astype(int)
    
    # Keep only permnos in our universe
    chunk = chunk[chunk['permno'].isin(valid_permnos)]
    
    fpath = os.path.join(OUTPUT_DIR, f"adj_{yr_start}_{yr_end}.parquet")
    chunk.to_parquet(fpath, index=False)
    
    print(f"{len(chunk):,} rows in {time.time()-t0:.1f}s")
    
    del chunk
    gc.collect()

# ──────────────────────────────────────────────────────────────────────
# 6. Merge adjustment factors into daily chunks, save final output
# ──────────────────────────────────────────────────────────────────────
print("\nMerging adjustment factors into daily chunks...")

FINAL_DIR = "step1_final"
os.makedirs(FINAL_DIR, exist_ok=True)

daily_files = sorted([f for f in os.listdir(OUTPUT_DIR) if f.startswith("daily_")])

# Match daily and adj files by year suffix (not by position — a missing
# daily chunk would misalign a naive zip)
for dfile in daily_files:
    suffix = dfile.replace("daily_", "")  # e.g. "1972_1973.parquet"
    afile = f"adj_{suffix}"
    apath = os.path.join(OUTPUT_DIR, afile)
    
    if not os.path.exists(apath):
        print(f"  WARNING: no adj file for {dfile}, skipping merge")
        continue
    
    print(f"  Merging {dfile}...", end=" ", flush=True)
    t0 = time.time()
    
    daily = pd.read_parquet(os.path.join(OUTPUT_DIR, dfile))
    adj = pd.read_parquet(apath)
    
    daily = daily.merge(adj, on=['permno', 'dlycaldt'], how='left')
    del adj
    
    # Dtype housekeeping
    flag_cols = ['dlyprcflg', 'dlyprevprcflg', 'dlycapflg',
                 'dlyretmissflg', 'dlyretdurflg', 'dlydistretflg']
    for col in flag_cols:
        if col in daily.columns:
            daily[col] = daily[col].astype(str).str.strip()
    
    numeric_cols = ['dlyret', 'dlyprc', 'dlyprevprc', 'dlycap', 'dlyprevcap',
                    'dlyprcvol', 'dlyfacprc', 'dlyclose', 'dlycumfacpr']
    for col in numeric_cols:
        if col in daily.columns:
            daily[col] = pd.to_numeric(daily[col], errors='coerce')
    
    # Drop duplicates (safety net for overlapping sec_info ranges)
    daily = daily.drop_duplicates(subset=['permno', 'dlycaldt'])
    
    # Sort for clean output
    daily = daily.sort_values(['permno', 'dlycaldt']).reset_index(drop=True)
    
    fpath = os.path.join(FINAL_DIR, dfile)
    daily.to_parquet(fpath, index=False)
    print(f"{len(daily):,} rows in {time.time()-t0:.1f}s")
    
    del daily
    gc.collect()

# ──────────────────────────────────────────────────────────────────────
# 7. Sanity checks (chunk by chunk)
# ──────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 1 COMPLETE — SANITY CHECKS")
print("=" * 60)

total_rows = 0
all_permnos = set()
min_date = pd.Timestamp.max
max_date = pd.Timestamp.min
missing_counts = None

for f in sorted(os.listdir(FINAL_DIR)):
    chunk = pd.read_parquet(os.path.join(FINAL_DIR, f))
    total_rows += len(chunk)
    all_permnos.update(chunk['permno'].unique())
    min_date = min(min_date, chunk['dlycaldt'].min())
    max_date = max(max_date, chunk['dlycaldt'].max())
    
    cols_to_check = ['dlyret', 'dlyprc', 'dlyprevprc', 'dlycap', 'dlyprevcap',
                     'dlyprcvol', 'dlycumfacpr']
    mc = chunk[cols_to_check].isnull().sum()
    missing_counts = mc if missing_counts is None else missing_counts + mc
    
    del chunk
    gc.collect()

print(f"Date range:    {min_date.date()} to {max_date.date()}")
print(f"Unique PERMNOs: {len(all_permnos):,}")
print(f"Total rows:    {total_rows:,}")
print(f"\nMissing values:\n{missing_counts}")
print(f"\nFinal chunks saved to '{FINAL_DIR}/'")

# ──────────────────────────────────────────────────────────────────────
# 8. Clean up intermediate files and close connection
# ──────────────────────────────────────────────────────────────────────
import shutil
shutil.rmtree(OUTPUT_DIR)
print(f"Cleaned up intermediate files in '{OUTPUT_DIR}/'")

db.close()
print("WRDS connection closed.")
