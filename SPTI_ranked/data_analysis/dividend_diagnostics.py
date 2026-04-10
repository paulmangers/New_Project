"""
Diagnostic: Are the dlyprc/dlyprevprc vs dlyret discrepancies
driven by dividends?

We check this by looking at whether the discrepancy rows coincide
with distribution dates in CRSP.
"""

import pandas as pd
import numpy as np
import wrds
import time

# ──────────────────────────────────────────────────────────────
# 1. Load dataset and compute discrepancies
# ──────────────────────────────────────────────────────────────
df = pd.read_parquet("top10_dataset.parquet")

clean = df[df['bcktstflg'] == 0].copy()
clean = clean[clean['dlyprc'].notna() & clean['dlyprevprc'].notna() 
              & (clean['dlyprevprc'] != 0) & clean['dlyret'].notna()]

clean['implied_ret'] = clean['dlyprc'] / clean['dlyprevprc'] - 1
clean['ret_diff'] = (clean['implied_ret'] - clean['dlyret']).abs()

print("=" * 70)
print("DIVIDEND DIAGNOSTIC")
print("=" * 70)

# Distribution of discrepancies
print("\nDiscrepancy distribution:")
for threshold in [0.0001, 0.001, 0.005, 0.01, 0.05]:
    n = (clean['ret_diff'] > threshold).sum()
    print(f"  |diff| > {threshold:.4f}: {n:>6,} rows")

# ──────────────────────────────────────────────────────────────
# 2. Pull distribution (dividend) dates from WRDS
# ──────────────────────────────────────────────────────────────
print("\nDownloading distribution data from WRDS...", end=" ", flush=True)
t0 = time.time()

TOP10_PERMNOS = list(df.index.get_level_values('permno').unique())
permno_str = ','.join(str(p) for p in TOP10_PERMNOS)

db = wrds.Connection()
dist = db.raw_sql(f"""
    SELECT permno, disexdt, distype
    FROM crsp.StkDistributions
    WHERE permno IN ({permno_str})
      AND disexdt >= '1990-01-01'
""")
db.close()

dist['disexdt'] = pd.to_datetime(dist['disexdt'])
print(f"{len(dist):,} distributions in {time.time()-t0:.1f}s")

# Create a set of (permno, date) pairs that are ex-distribution dates
dist_dates = set(zip(dist['permno'].astype(int), dist['disexdt']))

print(f"Unique distribution events: {len(dist_dates):,}")
print(f"\nDistribution types:")
print(dist['distype'].value_counts().head(10).to_string())

# ──────────────────────────────────────────────────────────────
# 3. Check overlap: do discrepancy rows fall on ex-dates?
# ──────────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("OVERLAP ANALYSIS")
print("─" * 70)

# Flag rows that fall on ex-distribution dates
clean['is_exdate'] = [
    (int(row.Index[0]), row.Index[1]) in dist_dates 
    for row in clean.itertuples()
]

for threshold in [0.001, 0.005, 0.01]:
    disc_rows = clean[clean['ret_diff'] > threshold]
    n_total = len(disc_rows)
    n_on_exdate = disc_rows['is_exdate'].sum()
    pct = 100 * n_on_exdate / n_total if n_total > 0 else 0
    print(f"\n  Rows with |diff| > {threshold}:")
    print(f"    Total:          {n_total:,}")
    print(f"    On ex-date:     {n_on_exdate:,} ({pct:.1f}%)")
    print(f"    NOT on ex-date: {n_total - n_on_exdate:,} ({100-pct:.1f}%)")

# ──────────────────────────────────────────────────────────────
# 4. Look at the worst offenders not on ex-dates
# ──────────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("WORST DISCREPANCIES NOT ON EX-DATES (top 20)")
print("─" * 70)

non_exdate_disc = clean[(clean['ret_diff'] > 0.01) & (~clean['is_exdate'])]
non_exdate_disc = non_exdate_disc.sort_values('ret_diff', ascending=False)

if len(non_exdate_disc) > 0:
    for idx, row in non_exdate_disc.head(20).iterrows():
        permno, date = idx
        print(f"  {permno:>6d} | {date.date()} | "
              f"prc={row['dlyprc']:.4f} | prevprc={row['dlyprevprc']:.4f} | "
              f"implied={row['implied_ret']:.6f} | dlyret={row['dlyret']:.6f} | "
              f"diff={row['ret_diff']:.6f}")
else:
    print("  None found.")

# ──────────────────────────────────────────────────────────────
# 5. Recommendation check: implied return vs dlyret on ex-dates
# ──────────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("EX-DATE ANALYSIS: implied return vs dlyret")
print("─" * 70)

exdate_rows = clean[clean['is_exdate']]
print(f"  Total ex-date observations: {len(exdate_rows):,}")
print(f"  Mean |diff|:   {exdate_rows['ret_diff'].mean():.6f}")
print(f"  Median |diff|: {exdate_rows['ret_diff'].median():.6f}")

# The implied return misses the dividend — check if diff ≈ dividend yield
# implied_ret = price_return (capital appreciation only)
# dlyret = total return (capital + dividend)
# So: dlyret - implied_ret ≈ dividend yield on ex-dates
exdate_rows = exdate_rows.copy()
exdate_rows['dividend_component'] = exdate_rows['dlyret'] - exdate_rows['implied_ret']
print(f"\n  dlyret - implied_ret on ex-dates (≈ dividend yield):")
print(f"    Mean:   {exdate_rows['dividend_component'].mean():.6f}")
print(f"    Median: {exdate_rows['dividend_component'].median():.6f}")
print(f"    Min:    {exdate_rows['dividend_component'].min():.6f}")
print(f"    Max:    {exdate_rows['dividend_component'].max():.6f}")

non_exdate = clean[~clean['is_exdate']]
print(f"\n  For comparison, |diff| on NON-ex-dates:")
print(f"    Mean:   {non_exdate['ret_diff'].mean():.8f}")
print(f"    Median: {non_exdate['ret_diff'].median():.8f}")

print("\n" + "=" * 70)
print("END OF DIAGNOSTIC")
print("=" * 70)