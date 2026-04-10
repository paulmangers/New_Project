"""
Data Analysis
=============
Analysis and visualization of the top-10 dataset.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from main_classes.Dataloader import DataLoader


class DataAnalysis:
    """
    Analysis and plotting methods for the top-10 ranked stock dataset.
    
    Args:
        parquet_path: path to top10_dataset.parquet
    """
    
    def __init__(self, parquet_path: str = "top500_dataset.parquet"):
        self.df = pd.read_parquet(parquet_path).reset_index()
        self.df['dlycaldt'] = pd.to_datetime(self.df['dlycaldt'])
        print(f"DataAnalysis loaded: {len(self.df):,} rows, "
              f"{self.df['permno'].nunique()} PERMNOs, "
              f"{self.df['dlycaldt'].min().date()} to {self.df['dlycaldt'].max().date()}")
    
    def _get_ranked_data(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Filter to date range and add daily rank (0 = largest cap).
        Returns a copy with a 'rank' column.
        """
        mask = ((self.df['dlycaldt'] >= start_date) & 
                (self.df['dlycaldt'] <= end_date))
        df = self.df[mask].copy()
        
        df['rank'] = df.groupby('dlycaldt')['dlycap'].rank(
            ascending=False, method='first'
        )
        df = df.dropna(subset=['rank'])
        df['rank'] = df['rank'].astype(int) - 1
        
        return df
    
    def plot_volume_by_period(self, start_date: str, end_date: str,
                              bin_size: int = 20,
                              ranks: list = [0, 9],
                              figsize: tuple = (14, 6)):
        """
        Plot dollar volume (dlyprcvol) per period for selected ranks.
        
        Each bin aggregates 'bin_size' trading days. The y-axis shows
        total dollar volume within the bin.
        
        Args:
            start_date: start of analysis window (inclusive)
            end_date:   end of analysis window (inclusive)
            bin_size:   number of trading days per bin
            ranks:      list of ranks to plot (0 = largest cap, 9 = 10th)
            figsize:    figure size
        """
        df = self._get_ranked_data(start_date, end_date)
        dates = np.sort(df['dlycaldt'].unique())
        n_dates = len(dates)
        
        # Assign each date to a bin
        date_to_bin = {d: i // bin_size for i, d in enumerate(dates)}
        df['bin'] = df['dlycaldt'].map(date_to_bin)
        n_bins = df['bin'].max() + 1
        
        # Bin midpoint dates for x-axis labels
        bin_mid_dates = []
        for b in range(n_bins):
            bin_dates = dates[b * bin_size : (b + 1) * bin_size]
            if len(bin_dates) > 0:
                bin_mid_dates.append(bin_dates[len(bin_dates) // 2])
        bin_mid_dates = pd.to_datetime(bin_mid_dates)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        for rank in ranks:
            rank_data = df[df['rank'] == rank]
            
            # Sum dlyprcvol within each bin
            vol_per_bin = rank_data.groupby('bin')['dlyprcvol'].sum()
            
            # Get the permno that most frequently occupies this rank (for label)
            top_permno = rank_data['permno'].mode().iloc[0] if len(rank_data) > 0 else '?'
            
            # Align to bin indices
            bins_range = range(n_bins)
            volumes = [vol_per_bin.get(b, 0) for b in bins_range]
            
            ax.bar(
                np.array(list(bins_range)) + ranks.index(rank) * 0.35 / len(ranks),
                volumes,
                width=0.35 / len(ranks),
                label=f"Rank {rank} (most freq: {top_permno})",
                alpha=0.8,
            )
        
        # X-axis: show dates at regular intervals
        tick_step = max(1, n_bins // 10)
        tick_positions = list(range(0, n_bins, tick_step))
        tick_labels = [bin_mid_dates[i].strftime('%Y-%m') 
                       if i < len(bin_mid_dates) else '' 
                       for i in tick_positions]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=45, ha='right')
        
        ax.set_xlabel('Period')
        ax.set_ylabel('Dollar Volume (dlyprcvol)')
        ax.set_title(f'Dollar Volume per {bin_size}-day Period '
                     f'({start_date} to {end_date})')
        ax.legend()
        ax.ticklabel_format(axis='y', style='scientific', scilimits=(0, 0))
        
        plt.tight_layout()
        plt.show()

    def plot_volume_distribution(self, start_date: str, end_date: str,
                            ranks: list = [0, 99, 299, 499],
                            n_bins: int = 50,
                            figsize: tuple = (14, 10)):
        """
        For each rank, plot a histogram of daily dollar volume.
        x-axis: volume, y-axis: number of days at that volume.
        
        Each rank gets its own subplot (max 4 ranks).
        
        Args:
            start_date: start of analysis window
            end_date:   end of analysis window
            ranks:      list of ranks to plot (max 4)
            n_bins:     number of histogram bins
            figsize:    figure size
        """
        assert len(ranks) <= 4, "Max 4 ranks"
        
        df = self._get_ranked_data(start_date, end_date)
        
        n_ranks = len(ranks)
        fig, axes = plt.subplots(n_ranks, 1, figsize=figsize)
        if n_ranks == 1:
            axes = [axes]
        
        for ax, rank in zip(axes, ranks):
            rank_data = df[df['rank'] == rank]
            vol = rank_data['dlyprcvol'].dropna()
            
            if len(vol) == 0:
                ax.set_title(f"Rank {rank}: no data")
                continue
            
            # Most frequent permno for label
            top_permno = rank_data['permno'].mode().iloc[0]
            
            ax.hist(vol, bins=n_bins, edgecolor='black', alpha=0.7)
            ax.set_xlabel('Daily Dollar Volume')
            ax.set_ylabel('Number of Days')
            ax.set_title(f'Rank {rank} (most freq permno: {top_permno}) — '
                            f'mean={vol.mean():.2e}, median={vol.median():.2e}')
            ax.ticklabel_format(axis='x', style='scientific', scilimits=(0, 0))
        
        fig.suptitle(f'Dollar Volume Distribution ({start_date} to {end_date})',
                        fontsize=13, y=1.01)
        plt.tight_layout()
        plt.show()

    def plot_volume_vs_rank(self, start_date: str, end_date: str,
                           log_y: bool = True,
                           figsize: tuple = (14, 6)):
        """
        Scatter plot: x = rank (0 = largest), y = average daily dollar volume
        over the given period. One point per rank.
        
        Args:
            start_date: start of analysis window
            end_date:   end of analysis window
            log_y:      if True, use log scale on y-axis
            figsize:    figure size
        """
        df = self._get_ranked_data(start_date, end_date)
        
        # Average daily dollar volume per rank
        avg_vol = (df.groupby('rank')['dlyprcvol']
                     .mean()
                     .sort_index())
        
        fig, ax = plt.subplots(figsize=figsize)
        ax.scatter(avg_vol.index, avg_vol.values, s=15, alpha=0.7)
        
        if log_y:
            ax.set_yscale('log')
        
        ax.set_xlabel('Rank (0 = largest market cap)')
        ax.set_ylabel('Average Daily Dollar Volume')
        ax.set_title(f'Average Daily Dollar Volume vs Rank ({start_date} to {end_date})')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

    def plot_diversity(self, start_date: str, end_date: str,
                       top_d: int = 500,
                       figsize: tuple = (14, 5)):
        """
        Plot mu_1(t) = cap_1(t) / sum(cap_k(t)) over time for the top d stocks.
        The market is diverse with constant delta if mu_1(t) <= 1 - delta for all t.
        """
        df = self._get_ranked_data(start_date, end_date)
        df = df[df['rank'] < top_d]
        
        daily = df.groupby('dlycaldt').apply(
            lambda g: g.loc[g['rank'] == 0, 'dlycap'].values[0] / g['dlycap'].sum()
            if 0 in g['rank'].values and g['dlycap'].sum() > 0
            else np.nan
        ).dropna()
        
        max_mu1 = daily.max()
        delta = 1 - max_mu1
        
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(daily.index, daily.values, linewidth=0.8, label='$\\mu_1(t)$')
        ax.axhline(max_mu1, color='red', linestyle='--', alpha=0.7,
                    label=f'max $\\mu_1$ = {max_mu1:.4f} ($\\delta$ = {delta:.4f})')
        
        ax.set_xlabel('Date')
        ax.set_ylabel('$\\mu_1(t)$')
        ax.set_title(f'Diversity Check: Weight of Rank-1 Stock (top {top_d}, '
                     f'{start_date} to {end_date})')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print(f"  Max mu_1(t): {max_mu1:.6f}")
        print(f"  Diversity constant delta: {delta:.6f}")
        print(f"  Market is diverse: {delta > 0}")
    
    def plot_nondegeneracy(self, start_date: str, end_date: str,
                           top_d: int = 10,
                           windows: list = [10, 20, 40, 60],
                           figsize: tuple = (14, 8)):
        """
        Plot the rolling minimum eigenvalue of the realized covariance
        matrix of log-price increments for the top d ranked stocks.
        A positive minimum eigenvalue suggests nondegeneracy.
        """
        df = self._get_ranked_data(start_date, end_date)
        df = df[df['rank'] < top_d]
        
        log_prc = df.pivot_table(
            index='dlycaldt', columns='rank', values='dlyprc'
        ).sort_index()
        log_prc = log_prc[[c for c in range(top_d) if c in log_prc.columns]]
        log_prc = np.log(log_prc.clip(lower=1e-15))
        
        dlog = log_prc.diff().dropna()
        
        fig, axes = plt.subplots(len(windows), 1, figsize=figsize, sharex=True)
        if len(windows) == 1:
            axes = [axes]
        
        for ax, w in zip(axes, windows):
            min_eigs = []
            eig_dates = []
            
            for i in range(w, len(dlog)):
                window_data = dlog.iloc[i-w:i].values
                
                valid_cols = ~np.isnan(window_data).any(axis=0)
                window_clean = window_data[:, valid_cols]
                
                if window_clean.shape[1] < 2:
                    min_eigs.append(np.nan)
                    eig_dates.append(dlog.index[i])
                    continue
                
                cov = (window_clean.T @ window_clean) / w
                eigvals = np.linalg.eigvalsh(cov)
                min_eigs.append(eigvals[0])
                eig_dates.append(dlog.index[i])
            
            min_eigs = np.array(min_eigs)
            eig_dates = pd.to_datetime(eig_dates)
            
            ax.plot(eig_dates, min_eigs, linewidth=0.8)
            ax.axhline(0, color='red', linestyle='--', alpha=0.5)
            ax.set_ylabel(f'Min eigenvalue\n(w={w})')
            ax.grid(True, alpha=0.3)
            
            pct_positive = 100 * np.sum(min_eigs > 0) / len(min_eigs)
            ax.set_title(f'Window={w} days: {pct_positive:.1f}% positive, '
                         f'min={np.nanmin(min_eigs):.2e}', fontsize=10)
        
        axes[-1].set_xlabel('Date')
        fig.suptitle(f'Nondegeneracy Check: Min Eigenvalue of Realized Covariance '
                     f'(top {top_d}, {start_date} to {end_date})',
                     fontsize=12, y=1.01)
        
        plt.tight_layout()
        plt.show()

    def plot_capital_distribution(self, rank_by: str = 'cap',
                                  top_d: int = None,
                                  log_x: bool = True,
                                  log_y: bool = True,
                                  show_fit: bool = False,
                                  figsize: tuple = (12, 7)):
        """
        Plot the capital (or price) distribution curve.
        Each curve is a 2-year average: 2015-16, 2017-18, 2019-20, 2021-22, 2023-24.
        
        Args:
            rank_by:  'cap' or 'price'
            top_d:    number of top stocks to include
            log_x:    if True, use log10 on x-axis
            log_y:    if True, use log10 on y-axis
            show_fit: if True and rank_by='price', overlay fitted stretched exponential
            figsize:  figure size
        """
        assert rank_by in ('cap', 'price')
        
        col = 'dlycap' if rank_by == 'cap' else 'dlyprc'
        label = 'Market Cap' if rank_by == 'cap' else 'Price'
        
        periods = [
            ("2015-01-01", "2016-12-31", "2015–16"),
            ("2017-01-01", "2018-12-31", "2017–18"),
            ("2019-01-01", "2020-12-31", "2019–20"),
            ("2021-01-01", "2022-12-31", "2021–22"),
            ("2023-01-01", "2024-12-31", "2023–24"),
        ]
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Store the overall average for fitting
        all_period_weights = []
        
        for start, end, name in periods:
            period_data = self.df[
                (self.df['dlycaldt'] >= start) & (self.df['dlycaldt'] <= end)
            ]
            
            if len(period_data) == 0:
                continue
            
            n = top_d if top_d else 500
            all_weights = []
            
            for _, day_group in period_data.groupby('dlycaldt'):
                day_group = day_group.dropna(subset=[col])
                day_group = day_group.sort_values(col, ascending=False).head(n)
                
                values = day_group[col].values
                total = values.sum()
                if total <= 0:
                    continue
                
                weights = values / total
                padded = np.full(n, np.nan)
                padded[:len(weights)] = weights
                all_weights.append(padded)
            
            if not all_weights:
                continue
            
            avg_weights = np.nanmean(np.array(all_weights), axis=0)
            valid = ~np.isnan(avg_weights) & (avg_weights > 0)
            ranks = np.arange(1, n + 1)
            
            all_period_weights.append(avg_weights)
            
            x = np.log10(ranks[valid]) if log_x else ranks[valid]
            y = np.log10(avg_weights[valid]) if log_y else avg_weights[valid]
            ax.plot(x, y, linewidth=1.5, label=name)
        
        # Zipf reference
        n_ref = top_d or 500
        ref_ranks = np.arange(1, n_ref + 1)
        ref_weights = (1.0 / ref_ranks) / np.sum(1.0 / ref_ranks)
        x_ref = np.log10(ref_ranks) if log_x else ref_ranks
        y_ref = np.log10(ref_weights) if log_y else ref_weights
        ax.plot(x_ref, y_ref, 'k--', alpha=0.3, linewidth=1.0, label="Zipf (slope=-1)")
        
        # Fitted stretched exponential (for price ranking)
        if show_fit and rank_by == 'price' and all_period_weights:
            from scipy.optimize import curve_fit
            
            # Average across all periods
            overall_avg = np.nanmean(np.array(all_period_weights), axis=0)
            valid_fit = ~np.isnan(overall_avg) & (overall_avg > 0)
            fit_ranks = np.arange(1, len(overall_avg) + 1)[valid_fit]
            fit_weights = overall_avg[valid_fit]
            
            log_k = np.log(fit_ranks)
            log_w = np.log(fit_weights)
            
            def stretched_exp_log(log_k, log_a, beta, gamma):
                return log_a - beta * np.exp(gamma * log_k)
            
            try:
                popt, _ = curve_fit(stretched_exp_log, log_k, log_w,
                                    p0=[np.log(0.01), 0.001, 0.7], maxfev=10000)
                fitted_log = stretched_exp_log(log_k, *popt)
                
                x_fit = np.log10(fit_ranks) if log_x else fit_ranks
                y_fit = (fitted_log / np.log(10)) if log_y else np.exp(fitted_log)
                
                ax.plot(x_fit, y_fit, 'k--', linewidth=1.0, alpha=0.7,
                        label=f'Stretched exp fit (β={popt[1]:.4f}, γ={popt[2]:.4f})')
            except Exception as e:
                print(f"  Fit failed: {e}")
        
        x_label = f'log₁₀(Rank by {label})' if log_x else f'Rank by {label}'
        y_label = f'log₁₀({label} Weight)' if log_y else f'{label} Weight'
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(f'{label} Distribution Curve (2-year averages)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

    def plot_capital_distribution_snapshots(self, rank_by: str = 'cap',
                                              top_d: int = None,
                                              log_x: bool = True,
                                              log_y: bool = True,
                                              n_days_per_year: int = 10,
                                              start_year: int = 1990,
                                              end_year: int = 2025,
                                              seed: int = 42,
                                              figsize: tuple = (12, 7)):
        """
        Plot capital (or price) distribution curves for individual days,
        NOT averaged. Randomly selects n_days_per_year trading days per year,
        each drawn as a separate thin line. Color encodes the year.
        
        Args:
            rank_by:          'cap' or 'price'
            top_d:            number of top stocks to include
            log_x:            if True, use log10 on x-axis
            log_y:            if True, use log10 on y-axis
            n_days_per_year:  number of randomly selected days per year
            start_year:       first year to include
            end_year:         last year to include
            seed:             random seed for reproducibility
            figsize:          figure size
        """
        assert rank_by in ('cap', 'price')
        
        col = 'dlycap' if rank_by == 'cap' else 'dlyprc'
        label = 'Market Cap' if rank_by == 'cap' else 'Price'
        n = top_d if top_d else 500
        
        rng = np.random.default_rng(seed)
        
        # Get all unique dates and group by year
        all_dates = self.df['dlycaldt'].unique()
        years_available = sorted(set(pd.to_datetime(all_dates).year))
        years_to_plot = [y for y in years_available if start_year <= y <= end_year]
        
        # Color map: one color per year
        cmap = plt.cm.viridis(np.linspace(0, 1, len(years_to_plot)))
        year_to_color = {y: cmap[i] for i, y in enumerate(years_to_plot)}
        
        fig, ax = plt.subplots(figsize=figsize)
        
        for y in years_to_plot:
            year_dates = all_dates[pd.to_datetime(all_dates).year == y]
            
            if len(year_dates) == 0:
                continue
            
            # Randomly sample n_days_per_year dates
            n_sample = min(n_days_per_year, len(year_dates))
            sampled = rng.choice(year_dates, size=n_sample, replace=False)
            
            color = year_to_color[y]
            first_in_year = True
            
            for date in sampled:
                day_data = self.df[self.df['dlycaldt'] == date].dropna(subset=[col])
                day_data = day_data.sort_values(col, ascending=False).head(n)
                
                values = day_data[col].values
                total = values.sum()
                if total <= 0 or len(values) == 0:
                    continue
                
                weights = values / total
                ranks = np.arange(1, len(weights) + 1)
                
                x = np.log10(ranks) if log_x else ranks
                y_vals = np.log10(weights) if log_y else weights
                
                ax.plot(x, y_vals, linewidth=0.5, color=color, alpha=0.4,
                        label=str(y) if first_in_year else None)
                first_in_year = False
        
        # Zipf reference
        n_ref = top_d or 500
        ref_ranks = np.arange(1, n_ref + 1)
        ref_weights = (1.0 / ref_ranks) / np.sum(1.0 / ref_ranks)
        x_ref = np.log10(ref_ranks) if log_x else ref_ranks
        y_ref = np.log10(ref_weights) if log_y else ref_weights
        ax.plot(x_ref, y_ref, 'k--', alpha=0.5, linewidth=1.5, label="Zipf (slope=-1)")
        
        x_label = f'log₁₀(Rank by {label})' if log_x else f'Rank by {label}'
        y_label = f'log₁₀({label} Weight)' if log_y else f'{label} Weight'
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(f'{label} Distribution — {n_days_per_year} random days/year '
                     f'({start_year}–{end_year})')
        ax.legend(fontsize=6, ncol=4)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

# ══════════════════════════════════════════════════════════════
# Quick test
# ══════════════════════════════════════════════════════════════
'''
da = DataAnalysis("top10_dataset.parquet")
da.plot_volume_vs_rank("2015-01-02", "2024-03-31", log_y=True)
da.plot_volume_distribution("2016-01-02", "2024-12-31", n_bins=100, ranks=[0, 50, 100, 150])
da.plot_diversity("2015-01-02", "2024-12-31", top_d=500)
da.plot_diversity("2015-01-02", "2024-12-31", top_d=10)
da.plot_nondegeneracy("2015-01-02", "2024-12-31", top_d=10)

dl = DataLoader("top10_dataset.parquet", top_d=10, start_date="2015-01-02", end_date="2024-12-31")
print(dl.get_ranked_prices("2020-01-02"))
'''