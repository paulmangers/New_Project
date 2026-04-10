"""
Cleanliness analysis of the top-10 dataset.
"""

import pandas as pd
import numpy as np

df = pd.read_parquet("top10_dataset.parquet")

print("=" * 70)
print("TOP-10 DATASET CLEANLINESS REPORT")
print("=" * 70)

total = len(df)
n_permnos = df.index.get_level_values('permno').nunique()
dates = df.index.get_level_values('dlycaldt')

print(f"\nTotal rows:     {total:,}")
print(f"Unique PERMNOs: {n_permnos}")
print(f"Date range:     {dates.min().date()} to {dates.max().date()}")

# ──────────────────────────────────────────────────────────────
# 1. Backtesting flag distribution
# ──────────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("1. BACKTESTING FLAG DISTRIBUTION")
print("─" * 70)

flag_labels = {
    0: "Clean",
    1: "Bid-ask average price",
    2: "Missing delisting return (penalized)",
    3: "Missing intermediate return",
    4: "Prev price was bid-ask average",
    10: "Clean + extreme return",
    11: "Bid-ask avg + extreme return",
    13: "Missing intermediate + extreme return",
    14: "BA prev price + extreme return",
}

flag_dist = df['bcktstflg'].value_counts().sort_index()
for flag_val, count in flag_dist.items():
    pct = 100 * count / total
    label = flag_labels.get(flag_val, f"Flag {flag_val}")
    print(f"  {flag_val:>3d}: {count:>10,} ({pct:6.2f}%) — {label}")

print(f"\n  Clean rows (flag=0): {(df['bcktstflg']==0).sum():,} / {total:,} "
      f"({100*(df['bcktstflg']==0).mean():.2f}%)")

# ──────────────────────────────────────────────────────────────
# 2. Missing values per column
# ──────────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("2. MISSING VALUES PER COLUMN")
print("─" * 70)

for col in ['dlyret', 'dlyprc', 'dlyprevprc', 'dlycap', 'dlyprevcap', 'dlyprcvol']:
    n_miss = df[col].isnull().sum()
    pct = 100 * n_miss / total
    print(f"  {col:<14s}: {n_miss:>8,} ({pct:.4f}%)")

# ──────────────────────────────────────────────────────────────
# 3. Flag distribution per PERMNO
# ──────────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("3. CLEANLINESS PER PERMNO (% of rows with flag = 0)")
print("─" * 70)

per_permno = df.groupby('permno').agg(
    total_rows=('bcktstflg', 'size'),
    clean_rows=('bcktstflg', lambda x: (x == 0).sum()),
    ba_price=('bcktstflg', lambda x: (x == 1).sum()),
    missing_intermediate=('bcktstflg', lambda x: (x == 3).sum()),
    ba_prev=('bcktstflg', lambda x: (x == 4).sum()),
    first_date=('dlyret', lambda x: x.index.get_level_values('dlycaldt').min()),
    last_date=('dlyret', lambda x: x.index.get_level_values('dlycaldt').max()),
)
per_permno['clean_pct'] = 100 * per_permno['clean_rows'] / per_permno['total_rows']
per_permno = per_permno.sort_values('clean_pct')

for permno, row in per_permno.iterrows():
    print(f"  {permno:>6d}: {row['clean_pct']:5.1f}% clean | "
          f"{row['total_rows']:>6,} rows | "
          f"BA: {row['ba_price']:>5,} | "
          f"Miss: {row['missing_intermediate']:>4,} | "
          f"BA prev: {row['ba_prev']:>5,} | "
          f"{row['first_date'].date()} to {row['last_date'].date()}")

# ──────────────────────────────────────────────────────────────
# 4. Return statistics
# ──────────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("4. RETURN STATISTICS")
print("─" * 70)

ret = df['dlyret'].dropna()
print(f"  Count:    {len(ret):,}")
print(f"  Mean:     {ret.mean():.6f}")
print(f"  Std:      {ret.std():.6f}")
print(f"  Min:      {ret.min():.6f}")
print(f"  Max:      {ret.max():.6f}")
print(f"  Median:   {ret.median():.6f}")
print(f"  Skewness: {ret.skew():.4f}")
print(f"  Kurtosis: {ret.kurtosis():.4f}")

# Extreme returns
for cutoff in [0.1, 0.2, 0.5, 1.0, 3.0]:
    n_extreme = (ret.abs() > cutoff).sum()
    print(f"  |ret| > {cutoff:.1f}: {n_extreme:>6,} ({100*n_extreme/len(ret):.4f}%)")

# Clean-only return stats
ret_clean = df.loc[df['bcktstflg'] == 0, 'dlyret'].dropna()
print(f"\n  Clean-only (flag=0):")
print(f"    Count: {len(ret_clean):,}")
print(f"    Mean:  {ret_clean.mean():.6f}")
print(f"    Std:   {ret_clean.std():.6f}")
print(f"    Min:   {ret_clean.min():.6f}")
print(f"    Max:   {ret_clean.max():.6f}")

# ──────────────────────────────────────────────────────────────
# 5. Price adjustment check
# ──────────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("5. PRICE ADJUSTMENT SANITY CHECK")
print("─" * 70)
print("  Checking if adjusted prices produce returns consistent with dlyret...")

# For clean rows, compute implied return from adjusted prices and compare
clean = df[df['bcktstflg'] == 0].copy()
clean = clean[clean['dlyprc'].notna() & clean['dlyprevprc'].notna() & (clean['dlyprevprc'] != 0)]
implied_ret = (clean['dlyprc'] / clean['dlyprevprc']) - 1
actual_ret = clean['dlyret']

# Only compare where both exist
mask = implied_ret.notna() & actual_ret.notna()
diff = (implied_ret[mask] - actual_ret[mask]).abs()

print(f"  Compared {mask.sum():,} clean observations")
print(f"  Mean |implied_ret - dlyret|:   {diff.mean():.8f}")
print(f"  Median |implied_ret - dlyret|: {diff.median():.8f}")
print(f"  Max |implied_ret - dlyret|:    {diff.max():.8f}")
print(f"  Rows with |diff| > 0.01:       {(diff > 0.01).sum():,}")
print(f"  Rows with |diff| > 0.001:      {(diff > 0.001).sum():,}")

# ──────────────────────────────────────────────────────────────
# 6. Continuity check — gaps in time series
# ──────────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("6. TIME SERIES CONTINUITY (gaps > 5 trading days)")
print("─" * 70)

for permno in sorted(per_permno.index):
    ts = df.loc[permno].index.get_level_values('dlycaldt').sort_values()
    gaps = ts.to_series().diff().dt.days
    big_gaps = gaps[gaps > 7]  # >7 calendar days ≈ >5 trading days
    if len(big_gaps) > 0:
        print(f"  PERMNO {permno}: {len(big_gaps)} gaps > 5 trading days")
        for date, gap_days in big_gaps.head(5).items():
            print(f"    {date.date()}: {int(gap_days)} calendar days since previous obs")
        if len(big_gaps) > 5:
            print(f"    ... and {len(big_gaps)-5} more")
    else:
        print(f"  PERMNO {permno}: no large gaps")

print("\n" + "=" * 70)
print("END OF REPORT")
print("=" * 70)