"""
Results Analysis
================
Visualization and analysis of SDE simulation results (R, Q, J).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from main_classes.wealth import WealthCalculator


class ResultsAnalysis:
    """
    Plotting and analysis of SDE simulation outputs.
    
    Args:
        params:     ModelParams used in the simulation
        R:          (T, d) impacted ranked prices
        Q:          (T, d) holdings
        J:          (T, d) impact states
        S:          (T, d) fundamental ranked prices from data
        dates:      (T,) array of dates (datetime)
    """
    
    def __init__(self, params, R: np.ndarray, Q: np.ndarray,
                 J: np.ndarray, S: np.ndarray, dates: np.ndarray):
        self.params = params
        self.R = R
        self.Q = Q
        self.J = J
        self.S = S
        self.dates = pd.to_datetime(dates)
        self.T, self.d = R.shape
        
        # Precompute wealth calculator
        self.wc = WealthCalculator(
            params=params, R=R, Q=Q, J=J, S=S, dates=dates
        )
    
    def _show(self, fig):
        """Display figure and close cleanly."""
        fig.tight_layout()
        plt.show()
        plt.close(fig)
        
    def plot_relative_wealth(self, figsize: tuple = (14, 6)):
        """
        Plot theoretical relative wealth w.r.t. R and S in one figure.
        """
        rel_R = self.wc.theoretical_rel_R_wealth()
        rel_S = self.wc.theoretical_rel_S_wealth()
        
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(self.dates, rel_R, linewidth=1.0, label='Relative wealth w.r.t. $R$ (impacted)')
        ax.plot(self.dates, rel_S, linewidth=1.0, label='Relative wealth w.r.t. $S$ (fundamental)')
        ax.axhline(1.0, color='gray', linestyle='--', alpha=0.5, label='Market (=1)')
        
        ax.set_xlabel('Date')
        ax.set_ylabel('Relative Wealth $V^Q(t)$')
        ax.set_title('Relative Wealth: Impacted vs Fundamental Prices')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print(f"  Rel wealth w.r.t. R: start={rel_R[0]:.4f}, end={rel_R[-1]:.4f}")
        print(f"  Rel wealth w.r.t. S: start={rel_S[0]:.4f}, end={rel_S[-1]:.4f}")
        print(f"  Difference at T:     {rel_R[-1] - rel_S[-1]:.6f}")

    def plot_gamma(self, figsize: tuple = (14, 6)):
        """
        Plot the Gamma process for both R and S, plus G(t,mu(t)) - G(0,mu(0)).
        """
        gamma_R = self.wc._Gamma(self.R, self.J, include_impact_term=True)
        gamma_S = self.wc._Gamma(self.S, self.J, include_impact_term=False)
        
        # Compute G(t, mu(R(t))) - G(0, mu(R(0)))
        mu_0 = self.R[0] / np.sum(self.R[0])
        G_0 = self.params.G(0, mu_0)
        G_diff = np.array([
            self.params.G(i, self.R[i] / np.sum(self.R[i])) - G_0
            for i in range(self.T)
        ])
        
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(self.dates, gamma_R, linewidth=1.0, label='$\\Gamma(t)$ w.r.t. $R$')
        ax.plot(self.dates, gamma_S, linewidth=1.0, label='$\\Gamma(t)$ w.r.t. $S$')
        ax.plot(self.dates, G_diff, linewidth=1.0, linestyle='--',
                label='$G(t,\\mu(t)) - G(0,\\mu(0))$')
        ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
        
        ax.set_xlabel('Date')
        ax.set_ylabel('Value')
        ax.set_title('Gamma Process and G Increment')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        self._show(fig)
        
        print(f"  Gamma w.r.t. R at T: {gamma_R[-1]:.6f}")
        print(f"  Gamma w.r.t. S at T: {gamma_S[-1]:.6f}")
        print(f"  G(T,mu(T)) - G(0,mu(0)): {G_diff[-1]:.6f}")
        print(f"  Impact correction:   {gamma_R[-1] - gamma_S[-1]:.6f}")
    
    def plot_prices(self, ranks: list = None, figsize: tuple = (14, 8)):
        """
        Plot S_k(t) and R_k(t) for selected ranks. Each rank gets two
        lines (S and R) in the same subplot.
        
        Args:
            ranks: list of ranks to plot. If None, plots ranks 0, d//2, d-1.
            figsize: figure size
        """
        if ranks is None:
            ranks = [0, self.d // 2, self.d - 1]
        
        n_ranks = len(ranks)
        fig, axes = plt.subplots(n_ranks, 1, figsize=figsize, sharex=True)
        if n_ranks == 1:
            axes = [axes]
        
        for ax, k in zip(axes, ranks):
            ax.plot(self.dates, self.S[:, k], linewidth=0.8,
                    label=f'$S_{{{k}}}(t)$ (fundamental)', color='steelblue')
            ax.plot(self.dates, self.R[:, k], linewidth=0.8, linestyle='--',
                    label=f'$R_{{{k}}}(t)$ (impacted)', color='coral')
            
            ax.set_ylabel(f'Price (rank {k})')
            ax.legend(loc='upper left', fontsize=9)
            ax.grid(True, alpha=0.3)
            
            # Print max deviation
            max_diff = np.max(np.abs(self.R[:, k] - self.S[:, k]))
            mean_diff = np.mean(np.abs(self.R[:, k] - self.S[:, k]))
            ax.set_title(f'Rank {k}: max |R-S| = {max_diff:.4e}, '
                         f'mean |R-S| = {mean_diff:.4e}', fontsize=10)
        
        axes[-1].set_xlabel('Date')
        fig.suptitle('Fundamental vs Impacted Ranked Prices', fontsize=13, y=1.01)
        
        plt.tight_layout()
        plt.show()

    def plot_holdings(self, ranks: list = None, figsize: tuple = (14, 6)):
        """
        Plot the holdings process Q_k(t) for selected ranks in one figure.
        
        Args:
            ranks: list of ranks to plot. If None, plots all.
            figsize: figure size
        """
        if ranks is None:
            ranks = list(range(self.d))
        
        fig, ax = plt.subplots(figsize=figsize)
        for k in ranks:
            ax.plot(self.dates, self.Q[:, k], linewidth=0.8, label=f'$Q_{{{k}}}(t)')
        
        ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlabel('Date')
        ax.set_ylabel('Holdings $Q_k(t)$')
        ax.set_title('Holdings Process')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        self._show(fig)
    
    def plot_impact_states(self, ranks: list = None, figsize: tuple = (14, 6)):
        """
        Plot the impact state process J_k(t) for selected ranks in one figure.
        
        Args:
            ranks: list of ranks to plot. If None, plots all.
            figsize: figure size
        """
        if ranks is None:
            ranks = list(range(self.d))
        
        fig, ax = plt.subplots(figsize=figsize)
        for k in ranks:
            ax.plot(self.dates, self.J[:, k], linewidth=0.8, label=f'$J_{{{k}}}(t)$')
        
        ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlabel('Date')
        ax.set_ylabel('Impact State $J_k(t)$')
        ax.set_title('Impact State Process')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        self._show(fig)

    def plot_holdings_by_name(self, Q: np.ndarray, dl, dates=None):
        """
        Plot holdings over time indexed by stock name (permno),
        not by rank.
        
        Args:
            Q:     (T, d) array of holdings by rank
            dl:    DataLoader instance (provides rank_permno_map)
            dates: optional array of dates for x-axis
        """
        T, d = Q.shape
        
        # Collect all permnos that ever appear
        all_permnos = set()
        for t in range(T):
            all_permnos.update(dl.get_rank_permno_map(t).values())
        all_permnos = sorted(all_permnos)
        
        # Build (T, n_permnos) array of holdings by name
        holdings = pd.DataFrame(0.0, index=range(T), columns=all_permnos)
        
        for t in range(T):
            rank_to_permno = dl.get_rank_permno_map(t)
            for rank, permno in rank_to_permno.items():
                if rank < d:
                    holdings.loc[t, permno] = Q[t, rank]
        
        # Plot
        fig, ax = plt.subplots(figsize=(14, 6))
        x_axis = dates if dates is not None else np.arange(T)
        
        for permno in all_permnos:
            series = holdings[permno].values
            if np.any(series != 0):  # only plot stocks that are actually held
                ax.plot(x_axis, series, linewidth=0.9, label=str(permno))
        
        ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlabel('Date' if dates is not None else 'Trading day')
        ax.set_ylabel('Holdings $Q_i$')
        ax.set_title('Holdings by stock name (permno)')
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    # ══════════════════════════════════════════════════════════════
    # Rank-switch diagnostic plots
    # ══════════════════════════════════════════════════════════════
    
    @staticmethod
    def _find_rank_switch_days(dl, T):
        """Returns list of day indices where the rank-permno map changed."""
        return [t for t in range(1, T)
                if dl.get_rank_permno_map(t) != dl.get_rank_permno_map(t - 1)]
    
    @staticmethod
    def _find_universe_change_days(dl, T):
        """Days where the SET of permnos in the universe changed."""
        changes = []
        for t in range(1, T):
            prev_set = set(dl.get_rank_permno_map(t - 1).values())
            curr_set = set(dl.get_rank_permno_map(t).values())
            if prev_set != curr_set:
                changes.append(t)
        return changes
    
    @staticmethod
    def _rank_to_name(arr, dl):
        """
        Convert a (T, d) rank-based array to a dict {permno: (T,) array}.
        Works for Q, J, or any rank-indexed array.
        """
        T, d = arr.shape
        all_permnos = set()
        for t in range(T):
            all_permnos.update(dl.get_rank_permno_map(t).values())
        all_permnos = sorted(all_permnos)
        
        result = {p: np.zeros(T) for p in all_permnos}
        for t in range(T):
            rank_to_permno = dl.get_rank_permno_map(t)
            for rank, permno in rank_to_permno.items():
                if rank < d:
                    result[permno][t] = arr[t, rank]
        return result
    
    @staticmethod
    def _add_markers(ax, days, x_axis, color, label, marker='o', size=20):
        """Add markers on the x-axis at specified days."""
        if len(days) == 0:
            return
        y_min = ax.get_ylim()[0]
        ax.scatter(x_axis[days], [y_min] * len(days),
                   color=color, s=size, zorder=5, marker=marker, label=label)
    
    def plot_ranked_prices_diagnostic(self, dl, figsize=(14, 6)):
        """
        Plot ranked S and ranked R with rank-switch and universe-change markers.
        
        Args:
            dl: DataLoader instance
            figsize: figure size
        """
        switch_days = self._find_rank_switch_days(dl, self.T)
        universe_days = self._find_universe_change_days(dl, self.T)
        colors = plt.cm.tab10(np.linspace(0, 1, self.d))
        
        # Figure 1: Ranked S
        fig1, ax1 = plt.subplots(figsize=figsize)
        for k in range(self.d):
            ax1.plot(self.dates, self.S[:, k], linewidth=1.0,
                     color=colors[k], label=f'Rank {k}')
        self._add_markers(ax1, switch_days, self.dates,
                          'red', f'Rank switches ({len(switch_days)})')
        self._add_markers(ax1, universe_days, self.dates,
                          'blue', f'Universe changes ({len(universe_days)})',
                          marker='x', size=40)
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Price')
        ax1.set_title('Ranked Fundamental Prices $S_k(t)$')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)
        self._show(fig1)
        
        # Figure 2: Ranked R
        fig2, ax2 = plt.subplots(figsize=figsize)
        for k in range(self.d):
            ax2.plot(self.dates, self.R[:, k], linewidth=1.0,
                     color=colors[k], label=f'Rank {k}')
        self._add_markers(ax2, switch_days, self.dates,
                          'red', f'Rank switches ({len(switch_days)})')
        self._add_markers(ax2, universe_days, self.dates,
                          'blue', f'Universe changes ({len(universe_days)})',
                          marker='x', size=40)
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Price')
        ax2.set_title('Ranked Impacted Prices $R_k(t)$')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)
        self._show(fig2)
        
        print(f"  Rank switches: {len(switch_days)}")
        print(f"  Universe changes: {len(universe_days)}")
    
    def plot_holdings_diagnostic(self, dl, figsize=(14, 6)):
        """
        Plot rank-based and name-based holdings with rank-switch
        and universe-change markers.
        
        Args:
            dl: DataLoader instance
            figsize: figure size
        """
        switch_days = self._find_rank_switch_days(dl, self.T)
        universe_days = self._find_universe_change_days(dl, self.T)
        colors = plt.cm.tab10(np.linspace(0, 1, max(self.d, 10)))
        
        # Figure 1: Rank-based Q
        fig1, ax1 = plt.subplots(figsize=figsize)
        for k in range(self.d):
            ax1.plot(self.dates, self.Q[:, k], linewidth=1.0,
                     color=colors[k], label=f'$Q_{{{k}}}$ (rank {k})')
        self._add_markers(ax1, switch_days, self.dates,
                          'red', f'Rank switches ({len(switch_days)})')
        self._add_markers(ax1, universe_days, self.dates,
                          'blue', f'Universe changes ({len(universe_days)})',
                          marker='x', size=40)
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Holdings')
        ax1.set_title('Rank-Based Holdings $Q_k(t)$')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)
        self._show(fig1)
        
        # Figure 2: Name-based Q
        name_holdings = self._rank_to_name(self.Q, dl)
        fig2, ax2 = plt.subplots(figsize=figsize)
        for i, (permno, h) in enumerate(name_holdings.items()):
            if np.any(h != 0):
                ax2.plot(self.dates, h, linewidth=0.9,
                         color=colors[i % len(colors)], label=str(permno))
        self._add_markers(ax2, switch_days, self.dates,
                          'red', f'Rank switches ({len(switch_days)})')
        self._add_markers(ax2, universe_days, self.dates,
                          'blue', f'Universe changes ({len(universe_days)})',
                          marker='x', size=40)
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Holdings')
        ax2.set_title('Name-Based Holdings')
        ax2.legend(fontsize=7, ncol=2)
        ax2.grid(True, alpha=0.3)
        self._show(fig2)
    
    def plot_impact_diagnostic(self, dl, figsize=(14, 6)):
        """
        Plot rank-based and name-based impact states with rank-switch
        and universe-change markers.
        
        Args:
            dl: DataLoader instance
            figsize: figure size
        """
        switch_days = self._find_rank_switch_days(dl, self.T)
        universe_days = self._find_universe_change_days(dl, self.T)
        colors = plt.cm.tab10(np.linspace(0, 1, max(self.d, 10)))
        
        # Figure 1: Rank-based J
        fig1, ax1 = plt.subplots(figsize=figsize)
        for k in range(self.d):
            ax1.plot(self.dates, self.J[:, k], linewidth=1.0,
                     color=colors[k], label=f'$J_{{{k}}}$ (rank {k})')
        self._add_markers(ax1, switch_days, self.dates,
                          'red', f'Rank switches ({len(switch_days)})')
        self._add_markers(ax1, universe_days, self.dates,
                          'blue', f'Universe changes ({len(universe_days)})',
                          marker='x', size=40)
        ax1.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Impact State')
        ax1.set_title('Rank-Based Impact States $J_k(t)$')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)
        self._show(fig1)
        
        # Figure 2: Name-based J
        name_impacts = self._rank_to_name(self.J, dl)
        fig2, ax2 = plt.subplots(figsize=figsize)
        for i, (permno, h) in enumerate(name_impacts.items()):
            if np.any(h != 0):
                ax2.plot(self.dates, h, linewidth=0.9,
                         color=colors[i % len(colors)], label=str(permno))
        self._add_markers(ax2, switch_days, self.dates,
                          'red', f'Rank switches ({len(switch_days)})')
        self._add_markers(ax2, universe_days, self.dates,
                          'blue', f'Universe changes ({len(universe_days)})',
                          marker='x', size=40)
        ax2.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Impact State')
        ax2.set_title('Name-Based Impact States')
        ax2.legend(fontsize=7, ncol=2)
        ax2.grid(True, alpha=0.3)
        self._show(fig2)
    
    def plot_all_prices(self, dl, figsize=(14, 6)):
        """
        Plot name-based price trajectories for all permnos that ever
        appear in the DataLoader's top d. Uses the DataLoader's rank
        mappings and ranked prices directly.
        
        Solid line = stock is in the top d on that day.
        No line = stock is not in the top d.
        
        Args:
            dl: DataLoader instance
            figsize: figure size
        """
        T = self.T
        d = self.d
        
        # Use _rank_to_name to convert ranked prices to name-based prices
        # This gives each permno its price on days it's in the top d (0 otherwise)
        name_prices = self._rank_to_name(self.S, dl)
        
        # Replace 0 with NaN for days when the stock is not in the universe
        # (0 means it wasn't in the ranking, not that its price is 0)
        for permno in name_prices:
            name_prices[permno][name_prices[permno] == 0] = np.nan
        
        # Assign colors
        permnos = sorted(name_prices.keys())
        n_permnos = len(permnos)
        colors = plt.cm.tab10(np.linspace(0, 1, max(n_permnos, 10)))
        
        fig, ax = plt.subplots(figsize=figsize)
        
        for i, permno in enumerate(permnos):
            prices = name_prices[permno]
            if np.any(~np.isnan(prices)):
                ax.plot(self.dates, prices, linewidth=2.0,
                        color=colors[i % len(colors)], alpha=1.0,
                        label=str(permno))
        
        # Add markers
        switch_days = self._find_rank_switch_days(dl, T)
        universe_days = self._find_universe_change_days(dl, T)
        self._add_markers(ax, switch_days, self.dates,
                          'red', f'Rank switches ({len(switch_days)})')
        self._add_markers(ax, universe_days, self.dates,
                          'blue', f'Universe changes ({len(universe_days)})',
                          marker='x', size=40)
        
        ax.set_xlabel('Date')
        ax.set_ylabel('Price')
        ax.set_title(f'Stock Prices by Name (solid = in top-{d}, '
                     f'{n_permnos} permnos ever in top-{d})')
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)
        self._show(fig)