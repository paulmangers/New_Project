"""
Rank Switch Diagnostic
=======================
Runs a single SDE simulation on synthetic GBM data and produces
diagnostic plots focused on rank-switch behavior.

Two modes:
  FIXED_UNIVERSE = True:  d stocks generated, all always in universe
  FIXED_UNIVERSE = False: n_total > d stocks generated, top d selected
                          daily (stocks can enter/exit the universe)

Plots:
  1. Ranked fundamental prices S with rank-switch markers
  2. Ranked impacted prices R with rank-switch markers
  3. Rank-based holdings Q with rank-switch markers
  4. Name-based holdings with rank-switch markers
  5. (Non-fixed only) All stock prices with top-d membership shaded
"""

import numpy as np
import matplotlib.pyplot as plt

from main_classes.model_library import (
    make_G_entropy, make_G_power, make_G_quadratic, make_G_paper,
    make_K_exponential, make_K_power_law,
    make_h_linear, make_h_sqrt,
    make_J0_zero, make_J0_decaying,
    build_model_params,
)
from main_classes.SDE_setup import SDESetup
from main_classes.SDE_simulator import SDESimulator


# ══════════════════════════════════════════════════════════════
# Synthetic DataLoader with non-fixed universe support
# ══════════════════════════════════════════════════════════════

class SyntheticDataLoader:
    """
    Generates n_total correlated GBMs, selects top d by price
    each day (or with reselection every m days).
    
    Parameters
    ----------
    d : int
        Number of stocks in the ranked universe.
    n_total : int
        Total number of stocks to simulate. If n_total == d,
        this is equivalent to a fixed universe.
    T_years : float
        Simulation horizon in years.
    dt : float
        Time step.
    S0 : (n_total,) array
        Initial prices.
    mu : (n_total,) array
        Drift parameters.
    sigma : (n_total,) array
        Volatility parameters.
    rho : (n_total, n_total) array
        Correlation matrix.
    reselect_every : int or None
        Reselect universe every m steps. 1=daily, None=fixed at day 0.
    """
    
    def __init__(self, d, n_total, T_years, dt, S0, mu, sigma, rho,
                 reselect_every=1):
        self.d = d
        self.n_total = n_total
        self.dt = dt
        self.reselect_every = reselect_every
        
        # Generate all n_total price paths
        N = int(round(T_years / dt))
        L = np.linalg.cholesky(rho)
        prices = np.zeros((N + 1, n_total))
        prices[0] = S0.copy()
        for i in range(N):
            Z = np.random.randn(n_total)
            dW = L @ Z * np.sqrt(dt)
            prices[i+1] = prices[i] * np.exp(
                (mu - 0.5 * sigma**2) * dt + sigma * dW
            )
        self._all_prices = prices  # (T, n_total) — all stocks
        
        self.T = len(self._all_prices)
        self.dates = np.arange(self.T)
        self.date_to_idx = {i: i for i in range(self.T)}
        
        self._precompute_rankings()
        self._precompute_increments()
        
        n_switches = sum(
            1 for i in range(1, self.T)
            if self.rank_permno_map[i] != self.rank_permno_map[i-1]
        )
        universe_str = "fixed" if (reselect_every is None or n_total == d) else f"reselect every {reselect_every}"
        print(f"SyntheticDataLoader: T={self.T}, d={d}, n_total={n_total}, "
              f"dt={dt}, universe={universe_str}, rank switches={n_switches}")
    
    def _precompute_rankings(self):
        d, T = self.d, self.T
        n = self.n_total
        
        self.rank_permno_map = {}
        self.permno_rank_map = {}
        self._ranked_prices = np.zeros((T, d))
        self._ranked_caps = np.zeros((T, d))
        self._ranked_weights = np.zeros((T, d))
        self._universe_at = {}  # day -> set of stock ids in universe
        
        current_universe = None
        
        for i in range(T):
            prices_today = self._all_prices[i]
            
            # Determine if reselection day
            is_reselection = (
                current_universe is None
                or self.reselect_every is None and i == 0
                or self.reselect_every is not None and i % self.reselect_every == 0
            )
            
            if is_reselection:
                # Select top d by price from all n_total stocks
                order_all = np.argsort(-prices_today)
                current_universe = set(order_all[:d].astype(int))
            
            self._universe_at[i] = current_universe.copy()
            
            # Rank within current universe by price
            universe_list = sorted(current_universe)
            universe_prices = prices_today[universe_list]
            rank_order = np.argsort(-universe_prices)
            ranked_ids = [universe_list[j] for j in rank_order]
            
            # Store only top d
            n_avail = min(d, len(ranked_ids))
            self.rank_permno_map[i] = {k: int(ranked_ids[k]) for k in range(n_avail)}
            self.permno_rank_map[i] = {int(ranked_ids[k]): k for k in range(n_avail)}
            
            ranked_p = np.array([prices_today[ranked_ids[k]] for k in range(n_avail)])
            self._ranked_prices[i, :n_avail] = ranked_p
            self._ranked_caps[i, :n_avail] = ranked_p
            total = ranked_p.sum()
            if total > 0:
                self._ranked_weights[i, :n_avail] = ranked_p / total
    
    def _precompute_increments(self):
        d, T = self.d, self.T
        self._dS = np.zeros((T, d))
        self._dqv = np.zeros((T, d, d))
        for i in range(1, T):
            prev = self.rank_permno_map[i - 1]
            for k in range(d):
                if k not in prev:
                    continue
                sid = prev[k]
                self._dS[i, k] = self._all_prices[i, sid] - self._all_prices[i-1, sid]
            self._dqv[i] = np.outer(self._dS[i], self._dS[i])
    
    # Public API (same as real DataLoader)
    def get_dates(self, start_date=None, end_date=None): return self.dates
    def get_ranked_prices(self, date):
        idx = date if isinstance(date, (int, np.integer)) else self.date_to_idx[date]
        return self._ranked_prices[idx].copy()
    def get_ranked_caps(self, date):
        idx = date if isinstance(date, (int, np.integer)) else self.date_to_idx[date]
        return self._ranked_caps[idx].copy()
    def get_ranked_weights(self, date):
        idx = date if isinstance(date, (int, np.integer)) else self.date_to_idx[date]
        return self._ranked_weights[idx].copy()
    def get_rank_permno_map(self, date):
        idx = date if isinstance(date, (int, np.integer)) else self.date_to_idx[date]
        return self.rank_permno_map[idx].copy()
    def get_permno_rank_map(self, date):
        idx = date if isinstance(date, (int, np.integer)) else self.date_to_idx[date]
        return self.permno_rank_map[idx].copy()
    def get_dS(self, date):
        idx = date if isinstance(date, (int, np.integer)) else self.date_to_idx[date]
        return self._dS[idx].copy()
    def get_quadratic_covariation(self, date):
        idx = date if isinstance(date, (int, np.integer)) else self.date_to_idx[date]
        return self._dqv[idx].copy()


# ══════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════

def find_rank_switch_days(dl):
    switches = []
    for t in range(1, dl.T):
        if dl.get_rank_permno_map(t) != dl.get_rank_permno_map(t - 1):
            switches.append(t)
    return switches


def find_universe_change_days(dl):
    """Days where the SET of permnos in the universe changed."""
    changes = []
    for t in range(1, dl.T):
        prev_set = set(dl.get_rank_permno_map(t - 1).values())
        curr_set = set(dl.get_rank_permno_map(t).values())
        if prev_set != curr_set:
            changes.append(t)
    return changes


def compute_name_based_holdings(Q, dl):
    T, d = Q.shape
    all_permnos = set()
    for t in range(T):
        all_permnos.update(dl.get_rank_permno_map(t).values())
    all_permnos = sorted(all_permnos)

    holdings = {p: np.zeros(T) for p in all_permnos}
    for t in range(T):
        rank_to_permno = dl.get_rank_permno_map(t)
        for rank, permno in rank_to_permno.items():
            if rank < d:
                holdings[permno][t] = Q[t, rank]
    return holdings


# ══════════════════════════════════════════════════════════════
# Plotting
# ══════════════════════════════════════════════════════════════

def add_markers(ax, days, t_axis, color, label, marker='o', size=20):
    if len(days) == 0:
        return
    y_min = ax.get_ylim()[0]
    ax.scatter(t_axis[days], [y_min] * len(days),
               color=color, s=size, zorder=5, marker=marker, label=label)


def plot_ranked_prices(S, R, t_axis, switch_days, universe_change_days, d):
    colors = plt.cm.tab10(np.linspace(0, 1, d))

    # Figure 1: S
    fig1, ax1 = plt.subplots(figsize=(14, 6))
    for k in range(d):
        ax1.plot(t_axis, S[:, k], linewidth=1.0, color=colors[k], label=f'Rank {k}')
    add_markers(ax1, switch_days, t_axis, 'red', f'Rank switches ({len(switch_days)})')
    add_markers(ax1, universe_change_days, t_axis, 'blue',
                f'Universe changes ({len(universe_change_days)})', marker='x', size=40)
    ax1.set_xlabel('Time (years)')
    ax1.set_ylabel('Price')
    ax1.set_title('Ranked Fundamental Prices $S_k(t)$')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Figure 2: R
    fig2, ax2 = plt.subplots(figsize=(14, 6))
    for k in range(d):
        ax2.plot(t_axis, R[:, k], linewidth=1.0, color=colors[k], label=f'Rank {k}')
    add_markers(ax2, switch_days, t_axis, 'red', f'Rank switches ({len(switch_days)})')
    add_markers(ax2, universe_change_days, t_axis, 'blue',
                f'Universe changes ({len(universe_change_days)})', marker='x', size=40)
    ax2.set_xlabel('Time (years)')
    ax2.set_ylabel('Price')
    ax2.set_title('Ranked Impacted Prices $R_k(t)$')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_holdings(Q, dl, t_axis, switch_days, universe_change_days):
    T, d = Q.shape
    colors = plt.cm.tab10(np.linspace(0, 1, max(d, 10)))

    # Figure 3: Rank-based
    fig3, ax3 = plt.subplots(figsize=(14, 6))
    for k in range(d):
        ax3.plot(t_axis, Q[:, k], linewidth=1.0, color=colors[k], label=f'$Q_{{{k}}}$ (rank {k})')
    add_markers(ax3, switch_days, t_axis, 'red', f'Rank switches ({len(switch_days)})')
    add_markers(ax3, universe_change_days, t_axis, 'blue',
                f'Universe changes ({len(universe_change_days)})', marker='x', size=40)
    ax3.set_xlabel('Time (years)')
    ax3.set_ylabel('Holdings')
    ax3.set_title('Rank-Based Holdings $Q_k(t)$')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Figure 4: Name-based
    name_holdings = compute_name_based_holdings(Q, dl)
    fig4, ax4 = plt.subplots(figsize=(14, 6))
    for i, (permno, h) in enumerate(name_holdings.items()):
        if np.any(h != 0):
            ax4.plot(t_axis, h, linewidth=1.0, color=colors[i % len(colors)],
                     label=f'Stock {permno}')
    add_markers(ax4, switch_days, t_axis, 'red', f'Rank switches ({len(switch_days)})')
    add_markers(ax4, universe_change_days, t_axis, 'blue',
                f'Universe changes ({len(universe_change_days)})', marker='x', size=40)
    ax4.set_xlabel('Time (years)')
    ax4.set_ylabel('Holdings')
    ax4.set_title('Name-Based Holdings')
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_impact_states(J, dl, t_axis, switch_days, universe_change_days):
    """Plot rank-based and name-based impact states with rank switch markers."""
    T, d = J.shape
    colors = plt.cm.tab10(np.linspace(0, 1, max(d, 10)))

    # Figure 5: Rank-based impact states
    fig5, ax5 = plt.subplots(figsize=(14, 6))
    for k in range(d):
        ax5.plot(t_axis, J[:, k], linewidth=1.0, color=colors[k], label=f'$J_{{{k}}}$ (rank {k})')
    add_markers(ax5, switch_days, t_axis, 'red', f'Rank switches ({len(switch_days)})')
    add_markers(ax5, universe_change_days, t_axis, 'blue',
                f'Universe changes ({len(universe_change_days)})', marker='x', size=40)
    ax5.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax5.set_xlabel('Time (years)')
    ax5.set_ylabel('Impact State')
    ax5.set_title('Rank-Based Impact States $J_k(t)$')
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Figure 6: Name-based impact states
    name_impacts = compute_name_based_holdings(J, dl)  # same logic works for J
    fig6, ax6 = plt.subplots(figsize=(14, 6))
    for i, (permno, h) in enumerate(name_impacts.items()):
        if np.any(h != 0):
            ax6.plot(t_axis, h, linewidth=1.0, color=colors[i % len(colors)],
                     label=f'Stock {permno}')
    add_markers(ax6, switch_days, t_axis, 'red', f'Rank switches ({len(switch_days)})')
    add_markers(ax6, universe_change_days, t_axis, 'blue',
                f'Universe changes ({len(universe_change_days)})', marker='x', size=40)
    ax6.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax6.set_xlabel('Time (years)')
    ax6.set_ylabel('Impact State')
    ax6.set_title('Name-Based Impact States')
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_all_prices_with_universe(dl, t_axis, d):
    """
    Plot ALL stock prices, highlighting which are in the top-d universe.
    Only meaningful when n_total > d.
    """
    if not hasattr(dl, '_all_prices'):
        return
    
    n_total = dl.n_total
    T = dl.T
    colors_in = plt.cm.tab10(np.linspace(0, 1, n_total))
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    for sid in range(n_total):
        prices = dl._all_prices[:, sid]
        
        # Split into segments: in universe vs out
        in_universe = np.zeros(T, dtype=bool)
        for t in range(T):
            in_universe[t] = sid in dl._universe_at.get(t, set())
        
        # Plot in-universe segments solid, out-of-universe dashed/faded
        ax.plot(t_axis, prices, linewidth=0.5, color=colors_in[sid], alpha=0.3)
        
        # Overlay solid where in universe
        masked = prices.copy()
        masked[~in_universe] = np.nan
        ax.plot(t_axis, masked, linewidth=2.0, color=colors_in[sid],
                label=f'Stock {sid}')
    
    ax.set_xlabel('Time (years)')
    ax.set_ylabel('Price')
    ax.set_title(f'All {n_total} Stock Prices (solid = in top-{d} universe)')
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# ══════════════════════════════════════════════════════════════
# Settings
# ══════════════════════════════════════════════════════════════

TOP_D = 3
W0 = 1000000.0
T_YEARS = 1.0
DT_DAILY = 1.0 / 250
N_RAMP = 20

# Toggle: fixed vs non-fixed universe
FIXED_UNIVERSE = False

if FIXED_UNIVERSE:
    # Fixed universe: d stocks, all always in
    N_TOTAL = TOP_D
    S0 = np.array([100.0, 98.0, 96.0])
    MU = np.array([0.05, 0.07, 0.06])
    SIGMA = np.array([0.25, 0.25, 0.25])
    RHO = np.array([
        [1.0, 0.5, 0.3],
        [0.5, 1.0, 0.4],
        [0.3, 0.4, 1.0],
    ])
    RESELECT_EVERY = 1  # doesn't matter, all stocks always in top d
else:
    # Non-fixed: 6 stocks, only top 3 selected daily
    N_TOTAL = 6
    # Starting prices: 3 in the top, 3 just below — close enough to swap
    S0 = np.array([100.0, 98.0, 96.0, 94.0, 92.0, 90.0])
    MU = np.array([0.03, 0.07, 0.05, 0.08, 0.04, 0.06])
    SIGMA = np.array([0.25, 0.25, 0.25, 0.25, 0.25, 0.25])
    # Simple correlation structure
    RHO = np.eye(N_TOTAL) * 0.5 + 0.5  # all pairwise corr = 0.5
    np.fill_diagonal(RHO, 1.0)
    RESELECT_EVERY = 1  # daily reselection

np.random.seed(42)

# ══════════════════════════════════════════════════════════════
# Model
# ══════════════════════════════════════════════════════════════

T_TOTAL = int(round(T_YEARS / DT_DAILY)) + 1

G_tuple = make_G_entropy(N=N_RAMP, T_total=T_TOTAL)
K_tuple = make_K_exponential(kappa=0.1)
H_tuple = make_h_linear(lam=1e-4)
J0_tuple = make_J0_zero()

params = build_model_params(TOP_D, G_tuple, K_tuple, H_tuple, J0_tuple, W0)

# ══════════════════════════════════════════════════════════════
# Run
# ══════════════════════════════════════════════════════════════

print("=" * 60)
print(f"RANK SWITCH DIAGNOSTIC ({'fixed' if FIXED_UNIVERSE else 'non-fixed'} universe)")
print("=" * 60)

dl = SyntheticDataLoader(
    d=TOP_D, n_total=N_TOTAL, T_years=T_YEARS, dt=DT_DAILY,
    S0=S0, mu=MU, sigma=SIGMA, rho=RHO,
    reselect_every=RESELECT_EVERY,
)

sde = SDESetup(params)
sim = SDESimulator(sde, dl)
R, Q, J = sim.simulate(None, None)
T_sim = len(R)

S = np.array([dl.get_ranked_prices(i) for i in range(T_sim)])
t_axis = np.arange(T_sim) * DT_DAILY

# Find events
switch_days = find_rank_switch_days(dl)
universe_change_days = find_universe_change_days(dl)

print(f"Rank switches: {len(switch_days)}")
print(f"Universe changes (stock entered/exited): {len(universe_change_days)}")
print(f"  of which are pure rank swaps (no entry/exit): "
      f"{len(switch_days) - len(universe_change_days)}")

# Print details at universe changes
if len(universe_change_days) > 0:
    print(f"\nFirst 15 universe changes:")
    print(f"{'Day':>5s} | {'Time':>6s} | {'Exited':>15s} | {'Entered':>15s} | {'Q before':>30s}")
    print("-" * 85)
    for t in universe_change_days[:15]:
        prev_set = set(dl.get_rank_permno_map(t - 1).values())
        curr_set = set(dl.get_rank_permno_map(t).values())
        exited = prev_set - curr_set
        entered = curr_set - prev_set
        q_str = np.array2string(Q[t-1], precision=1, separator=', ')
        print(f"{t:>5d} | {t*DT_DAILY:>6.3f} | {str(exited):>15s} | "
              f"{str(entered):>15s} | {q_str}")

# ══════════════════════════════════════════════════════════════
# Plots
# ══════════════════════════════════════════════════════════════

plot_ranked_prices(S, R, t_axis, switch_days, universe_change_days, TOP_D)
plot_holdings(Q, dl, t_axis, switch_days, universe_change_days)
plot_impact_states(J, dl, t_axis, switch_days, universe_change_days)

# Extra plot for non-fixed universe: all prices with membership
if not FIXED_UNIVERSE:
    plot_all_prices_with_universe(dl, t_axis, TOP_D)