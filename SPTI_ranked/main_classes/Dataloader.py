"""
DataLoader
==========
Loads a dataset produced by DatasetBuilder and provides ranked
prices, weights, price increments, quadratic covariation, and
rank-permno mappings for the SDE simulator.

The dataset contains all permnos that were ever in the top D
during the date range. The DataLoader handles:
  - Universe selection: top d by market cap (dlycap)
  - Ranking within universe: by 'cap', 'price', or 'vol'
  - Universe reselection every m trading days
  - Stocks with NaN prices are excluded from ranking
  - Price increments use previous day's ranking (no look-ahead)

Usage:
    dl = DataLoader(
        parquet_path='top10_cap_2020.parquet',
        top_d=10,
        start_date='2020-01-02',
        end_date='2020-12-31',
        universe_by='cap',          # select universe by market cap
        rank_by='price',            # rank within universe by price
        reselect_every=1,           # daily reselection (default)
    )
    
    S = dl.get_ranked_prices(0)         # (d,) prices on day 0
    dS = dl.get_dS(1)                   # (d,) price increments on day 1
    mapping = dl.get_rank_permno_map(0) # {rank: permno} on day 0
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional


class DataLoader:
    """
    Prepares ranked market data for the SDE model.
    
    Parameters
    ----------
    parquet_path : str
        Path to dataset parquet file (output of DatasetBuilder).
        Expected index: (permno, dlycaldt).
    top_d : int
        Number of stocks in the ranked universe.
    start_date : str
        Start of simulation window.
    end_date : str
        End of simulation window.
    universe_by : str
        How the universe of top d stocks is selected:
        'cap' (dlycap), 'price' (dlyprc), or 'vol' (dlyprcvol).
    rank_by : str
        How stocks are ranked within the universe:
        'cap', 'price', or 'vol'. Can differ from universe_by.
    reselect_every : int or None
        Reselect the universe every m trading days.
        1 = daily reselection, None = fixed universe (set on first day).
    """
    
    def __init__(
        self,
        parquet_path: str,
        top_d: int,
        start_date: str,
        end_date: str,
        universe_by: str = 'cap',
        rank_by: str = 'cap',
        reselect_every: int = 1,
    ):
        assert universe_by in ('cap', 'price', 'vol'), \
            "universe_by must be 'cap', 'price', or 'vol'"
        assert rank_by in ('cap', 'price', 'vol'), \
            "rank_by must be 'cap', 'price', or 'vol'"
        
        self.d = top_d
        self.universe_by = universe_by
        self.rank_by = rank_by
        self.reselect_every = reselect_every
        
        # ── Load data ──
        df = pd.read_parquet(parquet_path)
        df = df.reset_index()
        df['dlycaldt'] = pd.to_datetime(df['dlycaldt'])
        df['permno'] = df['permno'].astype(int)
        
        # Filter to date range
        df = df[(df['dlycaldt'] >= start_date) & (df['dlycaldt'] <= end_date)]
        
        self.raw_data = df
        
        # Sorted unique dates
        self.dates = np.sort(df['dlycaldt'].unique())
        self.T = len(self.dates)
        self.date_to_idx = {pd.Timestamp(d): i for i, d in enumerate(self.dates)}
        
        # ── Precompute everything ──
        self._precompute_rankings()
        self._precompute_increments()
        
        # Summary
        resel_str = (f"every {reselect_every} days"
                     if reselect_every is not None else "fixed")
        print(f"DataLoader initialized: {self.T} dates, top {self.d} stocks, "
              f"universe_by={universe_by}, rank_by={rank_by}, reselect={resel_str}")
        print(f"  Date range: {pd.Timestamp(self.dates[0]).date()} to "
              f"{pd.Timestamp(self.dates[-1]).date()}")
    
    # ══════════════════════════════════════════════════════════════
    # Precomputation
    # ══════════════════════════════════════════════════════════════
    
    def _precompute_rankings(self):
        """
        For each date:
          1. Determine if this is a reselection day
          2. If yes: select top d by universe_by criterion, then rank by rank_by
          3. If no: keep previous universe, re-rank within it by rank_by
          4. Store rank-permno mappings and ranked arrays
          
        Stocks with NaN in the universe/ranking column are excluded.
        """
        d = self.d
        T = self.T
        
        col_map = {'cap': 'dlycap', 'price': 'dlyprc', 'vol': 'dlyprcvol'}
        universe_col = col_map[self.universe_by]
        rank_col = col_map[self.rank_by]
        
        self.rank_permno_map = {}
        self.permno_rank_map = {}
        self._ranked_prices = np.full((T, d), np.nan)
        self._ranked_caps = np.full((T, d), np.nan)
        self._ranked_weights = np.full((T, d), np.nan)
        
        current_universe = None  # set of permnos in current universe
        
        for i, date in enumerate(self.dates):
            day_data = self.raw_data[self.raw_data['dlycaldt'] == date].copy()
            
            # ── Step 1: Determine universe ──
            is_reselection = (
                current_universe is None  # first day
                or self.reselect_every is None and i == 0  # fixed: only day 0
                or self.reselect_every is not None and i % self.reselect_every == 0
            )
            
            if is_reselection:
                # Select top d by universe_col (excluding NaN)
                day_valid = day_data.dropna(subset=[universe_col])
                universe_df = day_valid.nlargest(d, universe_col)
                current_universe = set(universe_df['permno'].astype(int))
            
            # ── Step 2: Filter to current universe ──
            in_universe = day_data[day_data['permno'].isin(current_universe)]
            
            # ── Step 3: Rank within universe by rank_col ──
            # Exclude NaN in rank_col
            rankable = in_universe.dropna(subset=[rank_col])
            ranked = rankable.nlargest(min(d, len(rankable)), rank_col)
            
            n_avail = len(ranked)
            
            # ── Step 4: Store mappings ──
            permnos = ranked['permno'].values.astype(int)
            self.rank_permno_map[i] = {k: int(permnos[k]) for k in range(n_avail)}
            self.permno_rank_map[i] = {int(permnos[k]): k for k in range(n_avail)}
            
            # ── Step 5: Store ranked arrays ──
            self._ranked_prices[i, :n_avail] = ranked['dlyprc'].values[:n_avail]
            self._ranked_caps[i, :n_avail] = ranked['dlycap'].values[:n_avail]
            
            total_cap = ranked['dlycap'].values[:n_avail].sum()
            if total_cap > 0:
                self._ranked_weights[i, :n_avail] = (
                    ranked['dlycap'].values[:n_avail] / total_cap
                )
    
    def _precompute_increments(self):
        """
        Precompute price increments and quadratic covariation.
        
        dS_k(t) = price of (stock ranked k at t-1) at time t
                 - price of (stock ranked k at t-1) at time t-1
        
        Uses previous day's ranking for both prices (no look-ahead).
        """
        d = self.d
        T = self.T
        
        self._dS = np.zeros((T, d))
        self._dqv = np.zeros((T, d, d))
        
        # Build lookup: (permno, date_idx) -> price
        price_lookup = {}
        for i, date in enumerate(self.dates):
            day_data = self.raw_data[self.raw_data['dlycaldt'] == date]
            for _, row in day_data.iterrows():
                price_lookup[(int(row['permno']), i)] = row['dlyprc']
        
        for i in range(1, T):
            prev_ranking = self.rank_permno_map.get(i - 1, {})
            
            for k in range(d):
                if k not in prev_ranking:
                    continue
                
                permno_k = prev_ranking[k]
                
                prc_today = price_lookup.get((permno_k, i), np.nan)
                prc_yesterday = price_lookup.get((permno_k, i - 1), np.nan)
                
                if np.isfinite(prc_today) and np.isfinite(prc_yesterday):
                    self._dS[i, k] = prc_today - prc_yesterday
            
            self._dqv[i] = np.outer(self._dS[i], self._dS[i])
    
    # ══════════════════════════════════════════════════════════════
    # Public API
    # ══════════════════════════════════════════════════════════════
    
    def _resolve_idx(self, date) -> int:
        """Convert a date (int index or datetime-like) to an integer index."""
        if isinstance(date, (int, np.integer)):
            return date
        return self.date_to_idx[pd.Timestamp(date)]
    
    def get_dates(self, start_date=None, end_date=None) -> np.ndarray:
        """Returns array of trading dates. If no args, returns all dates."""
        if start_date is None and end_date is None:
            return self.dates
        mask = np.ones(self.T, dtype=bool)
        if start_date is not None:
            mask &= self.dates >= np.datetime64(start_date)
        if end_date is not None:
            mask &= self.dates <= np.datetime64(end_date)
        return self.dates[mask]
    
    def get_ranked_prices(self, date) -> np.ndarray:
        """Returns S_k(date) for k=0,...,d-1. (d,) array."""
        return self._ranked_prices[self._resolve_idx(date)].copy()
    
    def get_ranked_caps(self, date) -> np.ndarray:
        """Returns cap_k(date). (d,) array."""
        return self._ranked_caps[self._resolve_idx(date)].copy()
    
    def get_ranked_weights(self, date) -> np.ndarray:
        """Returns w_k(date) = cap_k / sum(cap). (d,) array."""
        return self._ranked_weights[self._resolve_idx(date)].copy()
    
    def get_rank_permno_map(self, date) -> Dict[int, int]:
        """Returns {rank: permno} mapping at given date."""
        return self.rank_permno_map[self._resolve_idx(date)].copy()
    
    def get_permno_rank_map(self, date) -> Dict[int, int]:
        """Returns {permno: rank} mapping at given date."""
        return self.permno_rank_map[self._resolve_idx(date)].copy()
    
    def get_dS(self, date) -> np.ndarray:
        """Returns dS_k(date) using previous day's ranking. (d,) array."""
        return self._dS[self._resolve_idx(date)].copy()
    
    def get_quadratic_covariation(self, date) -> np.ndarray:
        """Returns d[S_j, S_k](date) = dS_j * dS_k. (d, d) array."""
        return self._dqv[self._resolve_idx(date)].copy()
    
    def get_ranked_returns(self, date) -> np.ndarray:
        """Returns dlyret for each ranked stock at given date. (d,) array."""
        idx = self._resolve_idx(date)
        ranking = self.rank_permno_map.get(idx, {})
        day_data = self.raw_data[self.raw_data['dlycaldt'] == self.dates[idx]]
        ret_lookup = dict(zip(day_data['permno'].astype(int), day_data['dlyret']))
        
        rets = np.full(self.d, np.nan)
        for k, permno in ranking.items():
            rets[k] = ret_lookup.get(permno, np.nan)
        return rets

