"""
DatasetBuilder
===============
Builds working datasets from the fundamental dataset for use in
backtesting, SDE simulation, and data analysis.

Memory-safe: reads the fundamental dataset from step2_final/ chunks
rather than loading the entire file at once. This allows building
top-500 datasets across the full 1972-2025 range without exceeding
RAM.

Usage:
    builder = DatasetBuilder("step2_final")
    
    # Top 10 by market cap, 2000-2020
    ds = builder.build_top_d(
        d=10, rank_by='cap',
        start_date='2000-01-02', end_date='2020-12-31'
    )
    
    # Top 500 by price, excluding permnos with gaps > 20 days
    ds = builder.build_top_d(
        d=500, rank_by='price',
        start_date='2015-01-02', end_date='2025-12-31',
        max_gap=20
    )
    
    # Random sample of 50 stocks
    ds = builder.build_random(
        d=50,
        start_date='2010-01-02', end_date='2020-12-31',
        seed=42
    )

Output:
    A parquet file with MultiIndex (permno, dlycaldt) containing
    all permnos that ever appeared in the selected universe during
    the date range, with their full history over that range.
    
    Columns: dlyret, dlyprc, dlyprevprc, dlycap, dlyprevcap,
             dlyprcvol, bcktstflg
"""

import pandas as pd
import numpy as np
import os
import gc
import time


class DatasetBuilder:
    """
    Constructs working datasets from the fundamental CRSP dataset.
    
    Parameters
    ----------
    chunks_dir : str
        Path to directory containing step2_final parquet chunks.
        Each chunk has columns: permno, dlycaldt, dlyret, dlyprc,
        dlyprevprc, dlycap, dlyprevcap, dlyprcvol, bcktstflg.
    """
    
    def __init__(self, chunks_dir: str):
        self.chunks_dir = chunks_dir
        self.chunk_files = sorted([
            f for f in os.listdir(chunks_dir) if f.endswith('.parquet')
        ])
        print(f"DatasetBuilder initialized: {len(self.chunk_files)} chunks "
              f"in {chunks_dir}/")
    
    # ══════════════════════════════════════════════════════════════
    # Public API
    # ══════════════════════════════════════════════════════════════
    
    def build_top_d(
        self,
        d: int,
        rank_by: str,
        start_date: str,
        end_date: str,
        flag_filter: int = None,
        max_gap: int = 20,
        output_path: str = None,
    ) -> pd.DataFrame:
        """
        Build a dataset of all permnos that were ever in the top D
        during the date range, ranked by the given criterion.
        
        Two-pass approach (memory-safe):
          Pass 1: Scan chunks to find permnos ever in top D,
                  and identify permnos with long gaps to exclude.
          Pass 2: Extract full history for selected permnos only.
        """
        assert rank_by in ('cap', 'price', 'vol'), \
            "rank_by must be 'cap', 'price', or 'vol'"
        
        rank_col = {'cap': 'dlycap', 'price': 'dlyprc', 'vol': 'dlyprcvol'}[rank_by]
        
        print(f"\n{'='*60}")
        print(f"Building top-{d} dataset (rank_by={rank_by})")
        print(f"  Date range: {start_date} to {end_date}")
        print(f"  Flag filter: {flag_filter}")
        print(f"  Max gap: {max_gap}")
        print(f"{'='*60}")
        
        # ── Pass 1a: Find permnos with long gaps (to exclude) ──
        bad_permnos = set()
        if max_gap is not None:
            bad_permnos = self._find_long_gap_permnos(
                start_date, end_date, max_gap, flag_filter
            )
        
        # ── Pass 1b: Find all permnos ever in top D ──
        top_d_permnos = self._find_top_d_permnos_chunked(
            d, rank_col, start_date, end_date, flag_filter, bad_permnos
        )
        print(f"Permnos ever in top {d} by {rank_by}: {len(top_d_permnos):,}")
        
        # ── Pass 2: Extract full history for selected permnos ──
        df = self._extract_permnos(
            top_d_permnos, start_date, end_date, flag_filter
        )
        
        # ── Clean: winsorize extreme returns, fill gaps ──
        df = self._clean(df)
        
        # ── Save and return ──
        df = self._finalize(df, output_path, d, rank_by)
        return df
    
    def build_random(
        self,
        d: int,
        start_date: str,
        end_date: str,
        seed: int = None,
        flag_filter: int = None,
        max_gap: int = 20,
        output_path: str = None,
    ) -> pd.DataFrame:
        """
        Build a dataset with D randomly sampled permnos.
        """
        print(f"\n{'='*60}")
        print(f"Building random-{d} dataset (seed={seed})")
        print(f"  Date range: {start_date} to {end_date}")
        print(f"{'='*60}")
        
        # ── Find permnos to exclude ──
        bad_permnos = set()
        if max_gap is not None:
            bad_permnos = self._find_long_gap_permnos(
                start_date, end_date, max_gap, flag_filter
            )
        
        # ── Collect all valid permnos ──
        all_permnos = set()
        for fname in self.chunk_files:
            chunk = self._load_chunk_daterange(fname, start_date, end_date,
                                               columns=['permno'])
            if len(chunk) > 0:
                all_permnos.update(chunk['permno'].unique())
            del chunk
            gc.collect()
        
        all_permnos -= bad_permnos
        all_permnos = sorted(all_permnos)
        
        # ── Sample ──
        rng = np.random.default_rng(seed)
        if len(all_permnos) < d:
            print(f"WARNING: only {len(all_permnos)} permnos available, "
                  f"requested {d}")
            sampled = set(all_permnos)
        else:
            sampled = set(rng.choice(all_permnos, size=d, replace=False))
        
        print(f"Sampled {len(sampled)} permnos")
        
        # ── Extract full history ──
        df = self._extract_permnos(sampled, start_date, end_date, flag_filter)
        
        # ── Clean ──
        df = self._clean(df)
        
        # ── Save and return ──
        df = self._finalize(df, output_path, d, 'random')
        return df
    
    # ══════════════════════════════════════════════════════════════
    # Internal methods
    # ══════════════════════════════════════════════════════════════
    
    def _load_chunk_daterange(
        self, fname: str, start_date: str, end_date: str,
        columns: list = None
    ) -> pd.DataFrame:
        """Load a chunk, filter to date range, optionally select columns."""
        path = os.path.join(self.chunks_dir, fname)
        df = pd.read_parquet(path, columns=columns)
        if 'dlycaldt' in df.columns:
            df['dlycaldt'] = pd.to_datetime(df['dlycaldt'])
            df = df[(df['dlycaldt'] >= start_date) & (df['dlycaldt'] <= end_date)]
        return df
    
    def _find_long_gap_permnos(
        self, start_date: str, end_date: str,
        max_gap: int, flag_filter: int
    ) -> set:
        """
        Scan chunks to find permnos with any consecutive flag-3 gap
        longer than max_gap days. Returns set of bad permnos.
        
        Processes chunk-by-chunk with carry-forward state for
        runs that span chunk boundaries.
        """
        print(f"Scanning for flag-3 gaps > {max_gap} days...", end=" ", flush=True)
        t0 = time.time()
        
        bad_permnos = set()
        # Track ongoing runs across chunks: permno -> current run length
        ongoing_runs = {}
        
        for fname in self.chunk_files:
            chunk = self._load_chunk_daterange(
                fname, start_date, end_date,
                columns=['permno', 'dlycaldt', 'bcktstflg']
            )
            if len(chunk) == 0:
                continue
            
            chunk = chunk.sort_values(['permno', 'dlycaldt']).reset_index(drop=True)
            
            for permno, group in chunk.groupby('permno'):
                if permno in bad_permnos:
                    continue
                
                flags = group['bcktstflg'].values
                run_len = ongoing_runs.get(permno, 0)
                
                for f in flags:
                    is_flag3 = f in (3, 13)
                    if is_flag3:
                        run_len += 1
                        if run_len > max_gap:
                            bad_permnos.add(permno)
                            break
                    else:
                        run_len = 0
                
                if permno not in bad_permnos:
                    ongoing_runs[permno] = run_len
            
            del chunk
            gc.collect()
        
        print(f"{len(bad_permnos)} permnos excluded in {time.time()-t0:.1f}s")
        return bad_permnos
    
    def _find_top_d_permnos_chunked(
        self, d: int, rank_col: str,
        start_date: str, end_date: str,
        flag_filter: int, exclude_permnos: set
    ) -> set:
        """
        Scan chunks to find all permnos ever in the top D by rank_col.
        Memory-safe: processes one chunk at a time.
        """
        print(f"Finding permnos ever in top {d} by {rank_col}...", end=" ", flush=True)
        t0 = time.time()
        
        cols_needed = ['permno', 'dlycaldt', rank_col, 'bcktstflg']
        # Deduplicate in case rank_col is one of the standard columns
        cols_needed = list(dict.fromkeys(cols_needed))
        
        top_d_permnos = set()
        
        for fname in self.chunk_files:
            chunk = self._load_chunk_daterange(
                fname, start_date, end_date, columns=cols_needed
            )
            if len(chunk) == 0:
                continue
            
            # Exclude bad permnos
            if exclude_permnos:
                chunk = chunk[~chunk['permno'].isin(exclude_permnos)]
            
            # Apply flag filter
            if flag_filter is not None:
                chunk = chunk[chunk['bcktstflg'] <= flag_filter]
            
            # Drop NaN in rank column
            chunk = chunk.dropna(subset=[rank_col])
            
            if len(chunk) == 0:
                del chunk
                gc.collect()
                continue
            
            # For each date in this chunk, find top D
            for date, group in chunk.groupby('dlycaldt'):
                top = group.nlargest(d, rank_col)['permno']
                top_d_permnos.update(top.values.astype(int))
            
            del chunk
            gc.collect()
        
        print(f"{len(top_d_permnos)} permnos in {time.time()-t0:.1f}s")
        return top_d_permnos
    
    def _extract_permnos(
        self, permnos: set,
        start_date: str, end_date: str,
        flag_filter: int
    ) -> pd.DataFrame:
        """
        Extract full history for a set of permnos from chunks.
        Returns a MultiIndex (permno, dlycaldt) DataFrame.
        """
        print(f"Extracting history for {len(permnos):,} permnos...", end=" ", flush=True)
        t0 = time.time()
        
        parts = []
        total_rows = 0
        
        for fname in self.chunk_files:
            chunk = self._load_chunk_daterange(fname, start_date, end_date)
            if len(chunk) == 0:
                continue
            
            # Filter to selected permnos
            chunk = chunk[chunk['permno'].isin(permnos)]
            
            # Apply flag filter
            if flag_filter is not None:
                chunk = chunk[chunk['bcktstflg'] <= flag_filter]
            
            if len(chunk) > 0:
                parts.append(chunk)
                total_rows += len(chunk)
            
            del chunk
            gc.collect()
        
        if len(parts) == 0:
            print("WARNING: no data found!")
            return pd.DataFrame()
        
        df = pd.concat(parts, ignore_index=True)
        del parts
        gc.collect()
        
        df['permno'] = df['permno'].astype(int)
        df['dlycaldt'] = pd.to_datetime(df['dlycaldt'])
        df = df.sort_values(['permno', 'dlycaldt'])
        df = df.set_index(['permno', 'dlycaldt'])
        
        print(f"{total_rows:,} rows in {time.time()-t0:.1f}s")
        return df
    
    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply cleaning operations:
        1. Winsorize extreme returns (flag >= 10) to ±100%
        2. Forward-fill missing prices within each permno
        3. Fill missing returns with 0
        """
        print("Cleaning...", end=" ", flush=True)
        t0 = time.time()
        
        df = df.copy()
        
        # ── 1. Winsorize extreme returns at ±100% ──
        extreme_mask = df['bcktstflg'] >= 10
        n_extreme = extreme_mask.sum()
        if n_extreme > 0:
            df.loc[extreme_mask, 'dlyret'] = df.loc[extreme_mask, 'dlyret'].clip(-1.0, 1.0)
            df.loc[extreme_mask, 'bcktstflg'] -= 10
        
        # ── 2. Forward-fill missing prices within each permno ──
        fill_cols = ['dlyprc', 'dlyprevprc', 'dlycap', 'dlyprevcap', 'dlyprcvol']
        for col in fill_cols:
            df[col] = df.groupby(level='permno')[col].ffill()
        
        # ── 3. Fill missing returns with 0 (price unchanged) ──
        df['dlyret'] = df['dlyret'].fillna(0.0)
        
        n_still_null = df[['dlyprc', 'dlyret']].isnull().sum()
        print(f"winsorized {n_extreme:,} extreme returns, "
              f"remaining nulls: dlyprc={n_still_null['dlyprc']:,}, "
              f"dlyret={n_still_null['dlyret']:,} "
              f"in {time.time()-t0:.1f}s")
        
        return df
    
    def _finalize(
        self, df: pd.DataFrame, output_path: str,
        d: int, method: str
    ) -> pd.DataFrame:
        """Sort, print summary, optionally save."""
        df = df.sort_index()
        
        n_permnos = df.index.get_level_values('permno').nunique()
        date_min = df.index.get_level_values('dlycaldt').min()
        date_max = df.index.get_level_values('dlycaldt').max()
        
        print(f"\n{'─'*60}")
        print(f"Dataset summary:")
        print(f"  Method:     top-{d} by {method}" if method != 'random'
              else f"  Method:     random sample of {d}")
        print(f"  Rows:       {len(df):,}")
        print(f"  Permnos:    {n_permnos}")
        print(f"  Date range: {date_min.date()} to {date_max.date()}")
        print(f"  Columns:    {list(df.columns)}")
        
        # Flag distribution
        print(f"  Flag distribution:")
        for val, count in df['bcktstflg'].value_counts().sort_index().items():
            pct = 100 * count / len(df)
            print(f"    {val}: {count:>10,} ({pct:.2f}%)")
        
        # Remaining nulls
        nulls = df.isnull().sum()
        if nulls.sum() > 0:
            print(f"  Remaining nulls:")
            for col, n in nulls[nulls > 0].items():
                print(f"    {col}: {n:,}")
        
        if output_path is not None:
            df.to_parquet(output_path)
            size_mb = os.path.getsize(output_path) / 1e6
            print(f"  Saved to: {output_path} ({size_mb:.1f} MB)")
        
        print(f"{'─'*60}")
        return df