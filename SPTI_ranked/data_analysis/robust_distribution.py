"""
Robust Distribution Curve Analysis
====================================
Universe selection and distribution curve plotting are separate:
  - universe_by: determines WHICH stocks are selected
  - plot_by: determines how they are RANKED and WEIGHTED in the plot
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

COL_MAP = {'cap': 'dlycap', 'price': 'dlyprc', 'volume': 'dlyprcvol'}


def select_universe(df, date, m, method='top', universe_by='cap',
                    m_skip=0, fixed_permnos=None):
    """
    Select m stocks on a given date.
    
    Args:
        df:             full dataset
        date:           date to select on
        m:              number of stocks
        method:         'top' or 'random'
        universe_by:    'cap', 'price', or 'volume' — what to rank by for selection
        m_skip:         skip first m_skip ranks (only for 'top')
        fixed_permnos:  if provided, just filter to these
    
    Returns:
        DataFrame subset
    """
    day = df[df['dlycaldt'] == date].copy()
    
    if fixed_permnos is not None:
        return day[day['permno'].isin(fixed_permnos)]
    
    if method == 'top':
        col = COL_MAP[universe_by]
        day = day.dropna(subset=[col])
        day = day.sort_values(col, ascending=False).reset_index(drop=True)
        return day.iloc[m_skip:m_skip + m]
    
    elif method == 'random':
        day = day.dropna(subset=['dlycap', 'dlyprc', 'dlyprcvol'])
        if len(day) <= m:
            return day
        return day.sample(n=m, replace=False)
    
    else:
        raise ValueError(f"Unknown method: {method}")


def get_fixed_permnos(df, start_date, end_date, m, method='top',
                      universe_by='cap', m_skip=0, random_seed=42):
    """Determine a fixed set of permnos from the first available date."""
    period = df[(df['dlycaldt'] >= start_date) & (df['dlycaldt'] <= end_date)]
    first_date = period['dlycaldt'].min()
    
    if method == 'random':
        np.random.seed(random_seed)
    
    selected = select_universe(df, first_date, m, method=method,
                               universe_by=universe_by, m_skip=m_skip)
    return set(selected['permno'].astype(int))


def compute_distribution_curve(df, start_date, end_date, m,
                                method='top', universe_by='cap', plot_by='cap',
                                m_skip=0, fixed_universe=True, random_seed=42):
    """
    Compute the averaged distribution curve over a date range.
    
    Universe is selected using universe_by.
    The distribution curve ranks and weights using plot_by.
    
    Returns:
        (ranks, avg_weights) — arrays of length m, or (None, None)
    """
    plot_col = COL_MAP[plot_by]
    
    period = df[(df['dlycaldt'] >= start_date) & (df['dlycaldt'] <= end_date)]
    dates = period['dlycaldt'].unique()
    
    fixed_permnos = None
    if fixed_universe:
        fixed_permnos = get_fixed_permnos(
            df, start_date, end_date, m, method=method,
            universe_by=universe_by, m_skip=m_skip, random_seed=random_seed
        )
    
    all_weights = []
    
    for date in dates:
        # Step 1: select universe
        if fixed_permnos is not None:
            day = period[
                (period['dlycaldt'] == date) &
                (period['permno'].isin(fixed_permnos))
            ].copy()
        else:
            day = select_universe(period, date, m, method=method,
                                  universe_by=universe_by, m_skip=m_skip)
        
        day = day.dropna(subset=[plot_col])
        if len(day) == 0:
            continue
        
        # Step 2: rank by plot_by and compute weights
        day = day.sort_values(plot_col, ascending=False).head(m)
        values = day[plot_col].values
        total = values.sum()
        if total <= 0:
            continue
        
        weights = values / total
        padded = np.full(m, np.nan)
        padded[:len(weights)] = weights
        all_weights.append(padded)
    
    if not all_weights:
        return None, None
    
    avg_weights = np.nanmean(np.array(all_weights), axis=0)
    ranks = np.arange(1, m + 1)
    return ranks, avg_weights


def plot_distribution_curves(df, configs, periods=None,
                              log_x=True, log_y=True,
                              show_zipf=True, figsize=(14, 7)):
    """
    Plot distribution curves for one or more configurations.
    
    Args:
        df:       full dataset
        configs:  list of dicts with keys:
                    'm':              number of stocks
                    'method':         'top' or 'random'
                    'universe_by':    'cap', 'price', or 'volume' — universe selection
                    'plot_by':        'cap', 'price', or 'volume' — ranking/weighting in plot
                    'm_skip':         skip first m_skip (default 0)
                    'fixed_universe': True/False (default True)
                    'random_seed':    seed for random (default 42)
                    'label':          plot title
        periods:  list of (start, end, label). Default: 2-year periods 2015–2024.
        log_x, log_y: log scale options
        show_zipf: show Zipf reference
        figsize:  figure size
    """
    if periods is None:
        periods = [
            ("2015-01-01", "2016-12-31", "2015–16"),
            ("2017-01-01", "2018-12-31", "2017–18"),
            ("2019-01-01", "2020-12-31", "2019–20"),
            ("2021-01-01", "2022-12-31", "2021–22"),
            ("2023-01-01", "2024-12-31", "2023–24"),
        ]
    
    n = len(configs)
    fig, axes = plt.subplots(1, n, figsize=(figsize[0], figsize[1]), squeeze=False)
    
    for col_idx, cfg in enumerate(configs):
        ax = axes[0, col_idx]
        m = cfg['m']
        plot_by = cfg.get('plot_by', 'cap')
        universe_by = cfg.get('universe_by', 'cap')
        
        for start, end, plabel in periods:
            ranks, avg_w = compute_distribution_curve(
                df, start, end, m=m,
                method=cfg.get('method', 'top'),
                universe_by=universe_by,
                plot_by=plot_by,
                m_skip=cfg.get('m_skip', 0),
                fixed_universe=cfg.get('fixed_universe', True),
                random_seed=cfg.get('random_seed', 42),
            )
            if ranks is None:
                continue
            
            valid = ~np.isnan(avg_w) & (avg_w > 0)
            x = np.log10(ranks[valid]) if log_x else ranks[valid]
            y = np.log10(avg_w[valid]) if log_y else avg_w[valid]
            ax.plot(x, y, linewidth=1.5, label=plabel)
        
        if show_zipf:
            ref_r = np.arange(1, m + 1)
            ref_w = (1.0 / ref_r) / np.sum(1.0 / ref_r)
            xr = np.log10(ref_r) if log_x else ref_r
            yr = np.log10(ref_w) if log_y else ref_w
            ax.plot(xr, yr, 'k--', alpha=0.3, linewidth=1.0, label="Zipf")
        
        xlbl = f"log₁₀(rank by {plot_by})" if log_x else f"rank by {plot_by}"
        ylbl = f"log₁₀({plot_by} weight)" if log_y else f"{plot_by} weight"
        ax.set_xlabel(xlbl)
        ax.set_ylabel(ylbl)
        ax.set_title(cfg.get('label', f'{plot_by} dist (universe: {universe_by})'))
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    df = pd.read_parquet("top500_dataset.parquet").reset_index()
    df['dlycaldt'] = pd.to_datetime(df['dlycaldt'])
    
    plot_distribution_curves(df, [
        {'m': 500, 'method': 'top', 'universe_by': 'volume', 'plot_by': 'volume',
         'fixed_universe': False, 'label': 'Volume dist (universe: top 500 vol)'},
        {'m': 500, 'method': 'top', 'universe_by': 'volume', 'plot_by': 'volume',
         'fixed_universe': True, 'label': 'Volume dist (fixed universe: top 500 vol)'},
        {'m': 100, 'method': 'random', 'universe_by': 'volume', 'plot_by': 'volume',
         'fixed_universe': True, 'label': 'Volume dist (fixed universe: random 100)'},
    ])

    plot_distribution_curves(df, [
        {'m': 100, 'method': 'random', 'plot_by': 'price',
         'fixed_universe': True, 'random_seed': 1, 'label': 'Random 100 (seed 1)'},
        {'m': 100, 'method': 'random', 'plot_by': 'price',
         'fixed_universe': True, 'random_seed': 2, 'label': 'fixed Random 100 (seed 2)'},
        {'m': 100, 'method': 'random', 'plot_by': 'price',
         'fixed_universe': True, 'random_seed': 3, 'label': 'Random 100 (seed 3)'},
    ])
    

    plot_distribution_curves(df, [
        {'m': 500, 'method': 'top', 'universe_by': 'price', 'plot_by': 'price', 'random_seed': 1,
            'fixed_universe': False, 'label': 'Top 500, price dist'},
        {'m': 500, 'method': 'top', 'universe_by': 'price', 'plot_by': 'price', 'random_seed': 2,
            'fixed_universe': True, 'label': 'Fixed Top 500, price dist'},
    ])
    