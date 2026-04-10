"""
CRSP Daily Data — Step 2: Adjust Prices & Build Backtesting Flags
==================================================================
Two-pass approach:

Pass 1 (per chunk, memory-safe):
  A. Adjust dlyprc for splits/dividends: dlyprc = dlyprc / dlycumfacpr
  B. Build partial bcktstflg:
       0 = clean
       1 = today's price is bid-ask average
       3 = missing intermediate return or problematic duration
       4 = previous price was bid-ask average (but today's is not)
  C. Keep all columns (dlycumfacpr needed in Pass 2)

Pass 2 (all chunks combined):
  A. Adjust dlyprevprc using SHIFTED dlycumfacpr (previous day's factor
     for the same permno), which correctly handles split days
  B. Handle delistings: apply Shumway (1997) -30% penalty to last
     observation of performance-related delistings with missing returns
  C. Flag extreme returns: add +10 to bcktstflg where |dlyret| > 3.0
  D. Drop intermediate columns, save final output as chunks

Notes:
  - dlyret is NOT modified (already adjusted by CRSP)
  - dlycap, dlyprevcap are NOT adjusted (already correct)
  - dlyprcvol is NOT adjusted (approximately split-invariant)
  - Delisting flag (2) overrides any prior flag on that row
  - Pass 2 requires loading all data; if memory is insufficient,
    set PASS2_CHUNKED = True to process permno groups separately

Reads from:  step1_final/ (parquet chunks from Step 1)
Writes to:   step2_final/ (cleaned parquet chunks)
"""

import pandas as pd
import numpy as np
import os
import gc
import time

# ──────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────
INPUT_DIR = "step1_final"
PASS1_DIR = "step2_pass1"
FINAL_DIR = "step2_final"
os.makedirs(PASS1_DIR, exist_ok=True)
os.makedirs(FINAL_DIR, exist_ok=True)

# Delisting return assumption (Shumway 1997)
MISSING_DELIST_RETURN = -0.30

# Extreme return cutoff
EXTREME_RETURN_CUTOFF = 3.0

# Flag values
FLAG_CLEAN = 0
FLAG_BA_PRICE = 1
FLAG_DELIST_MISSING = 2
FLAG_INTERMEDIATE_MISSING = 3
FLAG_BA_PREV_PRICE = 4

# If True, Pass 2 processes permno groups in batches instead of all at once
PASS2_CHUNKED = False
PASS2_BATCH_SIZE = 5000  # number of permnos per batch

# ══════════════════════════════════════════════════════════════════════
# PASS 1: Per-chunk processing
# ══════════════════════════════════════════════════════════════════════

print("=" * 60)
print("PASS 1: Per-chunk price adjustment and flag construction")
print("=" * 60)

input_files = sorted(os.listdir(INPUT_DIR))
total_rows_p1 = 0

for fname in input_files:
    print(f"\nProcessing {fname}...", end=" ", flush=True)
    t0 = time.time()
    
    df = pd.read_parquet(os.path.join(INPUT_DIR, fname))
    df['dlycaldt'] = pd.to_datetime(df['dlycaldt'])
    df = df.sort_values(['permno', 'dlycaldt']).reset_index(drop=True)
    
    # ──────────────────────────────────────────────────────────────
    # A. Adjust dlyprc for splits/dividends
    #    Formula: adjusted_price = raw_price / dlycumfacpr
    #    dlyprevprc is adjusted in Pass 2 (needs shifted factor)
    # ──────────────────────────────────────────────────────────────
    has_adj = df['dlycumfacpr'].notna() & (df['dlycumfacpr'] != 0)
    df.loc[has_adj, 'dlyprc'] = df.loc[has_adj, 'dlyprc'] / df.loc[has_adj, 'dlycumfacpr']
    df.loc[~has_adj, 'dlyprc'] = np.nan
    
    # ──────────────────────────────────────────────────────────────
    # B. Build partial bcktstflg
    # ──────────────────────────────────────────────────────────────
    df['bcktstflg'] = FLAG_CLEAN
    
    # Flag 1: today's price is bid-ask average
    mask_ba_prc = df['dlyprcflg'] == 'BA'
    df.loc[mask_ba_prc, 'bcktstflg'] = FLAG_BA_PRICE
    
    # Flag 4: previous price was bid-ask average (but today's is not)
    mask_ba_prev = (df['dlyprevprcflg'] == 'BA') & (~mask_ba_prc)
    df.loc[mask_ba_prev, 'bcktstflg'] = FLAG_BA_PREV_PRICE
    
    # Flag 3: missing intermediate return
    mask_ret_missing = df['dlyretmissflg'] != 'NA'
    mask_intermediate = mask_ret_missing & (df['bcktstflg'] == FLAG_CLEAN)
    df.loc[mask_intermediate, 'bcktstflg'] = FLAG_INTERMEDIATE_MISSING
    
    # Flag 3: problematic return duration (2 calendar days or unknown)
    mask_durflg = df['dlyretdurflg'].isin(['D2', 'DU'])
    mask_dur_clean = mask_durflg & (df['bcktstflg'] == FLAG_CLEAN)
    df.loc[mask_dur_clean, 'bcktstflg'] = FLAG_INTERMEDIATE_MISSING
    
    # ──────────────────────────────────────────────────────────────
    # C. Save — keep all columns for Pass 2
    # ──────────────────────────────────────────────────────────────
    df.to_parquet(os.path.join(PASS1_DIR, fname), index=False)
    total_rows_p1 += len(df)
    
    # Print chunk summary
    flag_dist = df['bcktstflg'].value_counts().sort_index()
    print(f"{len(df):,} rows in {time.time()-t0:.1f}s")
    print(f"  Flags: {dict(flag_dist)}")
    
    del df
    gc.collect()

print(f"\nPass 1 complete: {total_rows_p1:,} total rows")

# ══════════════════════════════════════════════════════════════════════
# PASS 2: Cross-chunk processing (memory-safe)
# ══════════════════════════════════════════════════════════════════════
#
# Strategy: we cannot load all chunks at once (RAM killed it).
# Instead:
#   2a. Pull delisting info from WRDS
#   2b. Scan all chunks to find true last obs per permno (lightweight)
#   2c. Process chunks sequentially, carrying forward the last
#       dlycumfacpr per permno from the previous chunk to handle
#       the shifted factor across chunk boundaries.

print("\n" + "=" * 60)
print("PASS 2: dlyprevprc adjustment, delistings, extreme returns")
print("=" * 60)

# ──────────────────────────────────────────────────────────────────────
# 2a. Pull delisting info from WRDS
# ──────────────────────────────────────────────────────────────────────
print("\nDownloading delisting info from WRDS...", end=" ", flush=True)
t0 = time.time()

import wrds
db = wrds.Connection()

delists = db.raw_sql("""
    SELECT permno, delistingdt, delret, delretmisstype,
           delreasontype, delstatustype
    FROM crsp.StkDelists
    WHERE delistingdt >= '1972-01-01'
""")

db.close()
delists['delistingdt'] = pd.to_datetime(delists['delistingdt'])
delists['permno'] = delists['permno'].astype(int)
print(f"{len(delists):,} delistings in {time.time()-t0:.1f}s")

# Identify performance-related delistings with missing returns
delists['is_performance_delist'] = delists['delreasontype'].str.startswith('D', na=False)
delists['has_missing_delret'] = delists['delret'].isnull()

missing_delist_set = set(
    delists.loc[
        delists['is_performance_delist'] & delists['has_missing_delret'],
        'permno'
    ]
)
print(f"Performance-related delistings with missing return: {len(missing_delist_set)}")

# Build permno -> delisting date lookup
delist_date_map = (
    delists[['permno', 'delistingdt']]
    .drop_duplicates()
    .set_index('permno')['delistingdt']
    .to_dict()
)

del delists
gc.collect()

# ──────────────────────────────────────────────────────────────────────
# 2b. Scan all chunks to find true last observation per permno
#     This only loads (permno, dlycaldt) — very lightweight
# ──────────────────────────────────────────────────────────────────────
print("\nScanning for true last observation per permno...", end=" ", flush=True)
t0 = time.time()

pass1_files = sorted(os.listdir(PASS1_DIR))
# Dict: permno -> (last_date, chunk_filename)
permno_last_obs = {}

for fname in pass1_files:
    chunk = pd.read_parquet(
        os.path.join(PASS1_DIR, fname),
        columns=['permno', 'dlycaldt']
    )
    chunk['dlycaldt'] = pd.to_datetime(chunk['dlycaldt'])
    
    chunk_last = chunk.groupby('permno')['dlycaldt'].max()
    for permno, last_dt in chunk_last.items():
        if permno not in permno_last_obs or last_dt > permno_last_obs[permno][0]:
            permno_last_obs[permno] = (last_dt, fname)
    
    del chunk, chunk_last
    gc.collect()

print(f"{len(permno_last_obs):,} permnos scanned in {time.time()-t0:.1f}s")

# Build set of (permno, date) pairs that need the Shumway penalty
delist_penalty_targets = set()
delist_count = 0
for permno in missing_delist_set:
    if permno not in permno_last_obs:
        continue
    last_date, _ = permno_last_obs[permno]
    delist_date = delist_date_map.get(permno)
    if delist_date is None:
        continue
    if abs((last_date - delist_date).days) > 5:
        continue
    delist_penalty_targets.add((permno, last_date))
    delist_count += 1

print(f"Delistings to penalize: {delist_count}")

# ──────────────────────────────────────────────────────────────────────
# 2c. Process chunks sequentially
#     For each chunk:
#       - Adjust dlyprevprc using shifted factor (carry forward from
#         previous chunk for permnos that span boundaries)
#       - Apply Shumway penalty where applicable
#       - Flag extreme returns
#       - Select final columns and save
# ──────────────────────────────────────────────────────────────────────
print("\nProcessing chunks sequentially...")

# Carry-forward state: last dlycumfacpr per permno from previous chunk
# Dict: permno -> last dlycumfacpr value
last_cumfac = {}

final_cols = [
    'permno', 'dlycaldt', 'dlyret', 'dlyprc', 'dlyprevprc',
    'dlycap', 'dlyprevcap', 'dlyprcvol', 'bcktstflg'
]

total_rows_final = 0
total_delist_applied = 0
total_extreme = 0

for fname in pass1_files:
    print(f"\n  {fname}...", end=" ", flush=True)
    t0 = time.time()
    
    df = pd.read_parquet(os.path.join(PASS1_DIR, fname))
    df['dlycaldt'] = pd.to_datetime(df['dlycaldt'])
    df = df.sort_values(['permno', 'dlycaldt']).reset_index(drop=True)
    
    # ── Adjust dlyprevprc using shifted dlycumfacpr ──
    # Within this chunk: shift gives previous row's factor per permno
    prev_factor = df.groupby('permno')['dlycumfacpr'].shift(1)
    
    # For the FIRST row of each permno in this chunk, use carry-forward
    # from the previous chunk (if available)
    first_idx = df.groupby('permno').head(1).index
    for idx in first_idx:
        permno = df.loc[idx, 'permno']
        if permno in last_cumfac:
            prev_factor.iloc[idx] = last_cumfac[permno]
    
    # Apply adjustment
    has_prev_adj = prev_factor.notna() & (prev_factor != 0)
    df.loc[has_prev_adj, 'dlyprevprc'] = (
        df.loc[has_prev_adj, 'dlyprevprc'] / prev_factor[has_prev_adj]
    )
    df.loc[~has_prev_adj, 'dlyprevprc'] = np.nan
    
    # Update carry-forward state: last dlycumfacpr per permno in this chunk
    last_rows = df.groupby('permno')['dlycumfacpr'].last()
    for permno, val in last_rows.items():
        if pd.notna(val):
            last_cumfac[permno] = val
    
    del prev_factor, has_prev_adj, last_rows
    
    # ── Apply Shumway delisting penalty (vectorized) ──
    chunk_delist = 0
    if len(delist_penalty_targets) > 0:
        # Build a match column: (permno, dlycaldt) tuples
        df['_delist_key'] = list(zip(df['permno'], df['dlycaldt']))
        delist_mask = df['_delist_key'].isin(delist_penalty_targets)
        
        if delist_mask.any():
            old_ret = df.loc[delist_mask, 'dlyret'].fillna(0.0)
            df.loc[delist_mask, 'dlyret'] = (1 + old_ret) * (1 + MISSING_DELIST_RETURN) - 1
            df.loc[delist_mask, 'bcktstflg'] = FLAG_DELIST_MISSING
            chunk_delist = delist_mask.sum()
        
        df.drop(columns=['_delist_key'], inplace=True)
    total_delist_applied += chunk_delist
    
    # ── Flag extreme returns ──
    mask_extreme = df['dlyret'].abs() > EXTREME_RETURN_CUTOFF
    df.loc[mask_extreme, 'bcktstflg'] += 10
    chunk_extreme = mask_extreme.sum()
    total_extreme += chunk_extreme
    
    # ── Select final columns and save ──
    df_out = df[final_cols].copy()
    df_out.to_parquet(os.path.join(FINAL_DIR, fname), index=False)
    total_rows_final += len(df_out)
    
    print(f"{len(df_out):,} rows, {chunk_delist} delistings, "
          f"{chunk_extreme} extreme in {time.time()-t0:.1f}s")
    
    del df, df_out
    gc.collect()

# ──────────────────────────────────────────────────────────────────────
# 2d. Final summary
# ──────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2 COMPLETE")
print("=" * 60)

print(f"\nTotal rows: {total_rows_final:,}")
print(f"Total delistings penalized: {total_delist_applied}")
print(f"Total extreme returns flagged: {total_extreme:,}")

# Compute flag distribution across all chunks
flag_totals = pd.Series(dtype=int)
for fname in sorted(os.listdir(FINAL_DIR)):
    chunk = pd.read_parquet(os.path.join(FINAL_DIR, fname))
    flag_totals = flag_totals.add(chunk['bcktstflg'].value_counts(), fill_value=0)
    del chunk
    gc.collect()

flag_labels = {
    0: "Clean",
    1: "Bid-ask average price",
    2: "Missing delisting return (penalized)",
    3: "Missing intermediate return",
    4: "Prev price was bid-ask average",
    10: "Clean + extreme return",
    11: "Bid-ask avg + extreme return",
    12: "Missing delist + extreme return",
    13: "Missing intermediate + extreme return",
    14: "BA prev price + extreme return",
}
print(f"\nFlag distribution:")
for flag_val, count in flag_totals.astype(int).sort_index().items():
    pct = 100 * count / total_rows_final
    label = flag_labels.get(flag_val, f"Flag {flag_val}")
    print(f"  {flag_val:>3d}: {count:>12,} ({pct:5.2f}%) — {label}")

print(f"\nCleaned data saved to '{FINAL_DIR}/'")

# Clean up Pass 1 intermediate files
import shutil
shutil.rmtree(PASS1_DIR)
print(f"Cleaned up intermediate files in '{PASS1_DIR}/'")

gc.collect()
