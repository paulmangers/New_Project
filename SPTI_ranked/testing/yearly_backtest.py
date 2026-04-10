"""
Yearly Rolling Backtest
========================
Runs the SDE simulation independently for each calendar year,
then plots averaged results (mean + 5th/95th percentile bands)
across years, similar to a Monte Carlo analysis.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from main_classes.model_library import (
    make_G_entropy, make_G_power, make_G_paper,
    make_K_exponential,
    make_h_linear,
    make_J0_zero,
    build_model_params,
)
from main_classes.SDE_setup import SDESetup
from main_classes.SDE_simulator import SDESimulator
from main_classes.Dataloader import DataLoader
from main_classes.wealth import WealthCalculator


# ══════════════════════════════════════════════════════════════
# 1. Settings
# ══════════════════════════════════════════════════════════════

TOP_D = 10
W0 = 1000.0
N_RAMP = 20
DATA_PATH = "top10_dataset_patched.parquet"
RANK_BY = 'price'
FIXED_UNIVERSE = True

# Impact parameters
KAPPA = 0.01
LAMBDA = 1e-3

K_tuple = make_K_exponential(kappa=KAPPA)
H_tuple = make_h_linear(lam=LAMBDA)
J0_tuple = make_J0_zero()

# ══════════════════════════════════════════════════════════════
# 2. Determine year boundaries from data
# ══════════════════════════════════════════════════════════════

# Load data once to find available years
df_temp = pd.read_parquet(DATA_PATH).reset_index()
df_temp['dlycaldt'] = pd.to_datetime(df_temp['dlycaldt'])
all_dates = df_temp['dlycaldt'].sort_values().unique()
years = sorted(y for y in set(pd.to_datetime(all_dates).year) if y >= 1990)
del df_temp

# Build (start, end) for each full calendar year
year_windows = []
for y in years:
    y_dates = all_dates[(pd.to_datetime(all_dates).year == y)]
    if len(y_dates) < 50:  # skip incomplete years
        continue
    year_windows.append((str(y_dates[0].date()), str(y_dates[-1].date()), y))

print(f"Found {len(year_windows)} full years: {[w[2] for w in year_windows]}")

# ══════════════════════════════════════════════════════════════
# 3. Run simulation for each year
# ══════════════════════════════════════════════════════════════

all_rel_R = []
all_rel_S = []
all_gamma_R = []
all_gamma_S = []
all_G_diff = []
year_labels = []



for start, end, year in year_windows:
    print(f"\n{'─'*60}")
    print(f"Year {year}: {start} to {end}")
    print(f"{'─'*60}")
    
    # Create DataLoader for this year
    dl = DataLoader(DATA_PATH, TOP_D, start, end,
                    rank_by=RANK_BY, fixed_universe=FIXED_UNIVERSE)
    
    # Build G with this year's T_total
    #G_tuple = make_G_paper(N=N_RAMP, T_total=dl.T)
    G_tuple = make_G_entropy(N=N_RAMP, T_total=dl.T)
    
    params = build_model_params(TOP_D, G_tuple, K_tuple, H_tuple, J0_tuple, W0)
    
    # Run SDE
    sde = SDESetup(params)
    sim = SDESimulator(sde, dl)
    R, Q, J = sim.simulate(start, end)
    T_sim = len(R)
    S = np.array([dl.get_ranked_prices(i) for i in range(T_sim)])
    wc = WealthCalculator(params=params, R=R, Q=Q, J=J, S=S, dates=dl.dates)
    
    # Collect results
    all_rel_R.append(wc.theoretical_rel_R_wealth())
    all_rel_S.append(wc.theoretical_rel_S_wealth())
    all_gamma_R.append(wc._Gamma(R, J, include_impact_term=True))
    all_gamma_S.append(wc._Gamma(S, J, include_impact_term=False))

    mu_0 = R[0] / np.sum(R[0])
    G_0 = params.G(0, mu_0)
    G_diff = np.array([params.G(i, R[i] / np.sum(R[i])) - G_0 for i in range(T_sim)])
    all_G_diff.append(G_diff)
    
    year_labels.append(year)
    
    print(f"  T={T_sim}, Rel wealth R at T: {all_rel_R[-1][-1]:.4f}, "
          f"Rel wealth S at T: {all_rel_S[-1][-1]:.4f}")

# ══════════════════════════════════════════════════════════════
# 4. Truncate to shortest year and stack
# ══════════════════════════════════════════════════════════════

T_min = min(len(r) for r in all_rel_R)
print(f"\nTruncating all years to T_min = {T_min} days")

rel_R = np.array([r[:T_min] for r in all_rel_R])      # (n_years, T_min)
rel_S = np.array([r[:T_min] for r in all_rel_S])
gamma_R = np.array([r[:T_min] for r in all_gamma_R])
gamma_S = np.array([r[:T_min] for r in all_gamma_S])
G_diff = np.array([r[:T_min] for r in all_G_diff])

n_years = len(year_labels)
t_axis = np.arange(T_min)

# ══════════════════════════════════════════════════════════════
# 5. Plot averaged results
# ══════════════════════════════════════════════════════════════

def plot_band(ax, data, label, color, linestyle='-'):
    mean = np.mean(data, axis=0)
    p5 = np.percentile(data, 5, axis=0)
    p95 = np.percentile(data, 95, axis=0)
    ax.plot(t_axis, mean, linewidth=1.5, color=color, label=label, linestyle=linestyle)
    ax.fill_between(t_axis, p5, p95, alpha=0.2, color=color)

# --- Relative wealth ---
fig1, ax1 = plt.subplots(figsize=(14, 6))
plot_band(ax1, rel_R, 'Rel wealth w.r.t. $R$ (impacted)', 'tab:blue')
plot_band(ax1, rel_S, 'Rel wealth w.r.t. $S$ (fundamental)', 'tab:orange')
ax1.axhline(1.0, color='gray', linestyle='--', alpha=0.5, label='Market (=1)')
ax1.set_xlabel('Trading day')
ax1.set_ylabel('Relative Wealth')
ax1.set_title(f'Relative Wealth — averaged over {n_years} years ({year_labels[0]}–{year_labels[-1]})')
ax1.legend()
ax1.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# --- Gamma + G increment ---
fig2, ax2 = plt.subplots(figsize=(14, 6))
plot_band(ax2, gamma_R, '$\\Gamma$ w.r.t. $R$', 'tab:blue')
plot_band(ax2, gamma_S, '$\\Gamma$ w.r.t. $S$', 'tab:orange')
plot_band(ax2, G_diff, '$G(t,\\mu) - G(0,\\mu_0)$', 'tab:green', linestyle='--')
ax2.axhline(0, color='gray', linestyle='--', alpha=0.5)
ax2.set_xlabel('Trading day')
ax2.set_ylabel('Value')
ax2.set_title(f'Gamma and G Increment — averaged over {n_years} years')
ax2.legend()
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# --- Individual year relative wealth (for comparison) ---
fig3, ax3 = plt.subplots(figsize=(14, 6))
for i, year in enumerate(year_labels):
    ax3.plot(t_axis, rel_S[i], linewidth=0.8, alpha=0.6, label=str(year))
ax3.axhline(1.0, color='gray', linestyle='--', alpha=0.5)
ax3.set_xlabel('Trading day')
ax3.set_ylabel('Relative Wealth w.r.t. S')
ax3.set_title('Relative Wealth (fundamental) — individual years')
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ══════════════════════════════════════════════════════════════
# 6. Summary
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("YEARLY BACKTEST SUMMARY")
print("=" * 60)
print(f"Years: {year_labels}")
print(f"Days per year (truncated): {T_min}")
print(f"\n{'Year':>6s} | {'Rel R(T)':>10s} | {'Rel S(T)':>10s} | {'Gamma R(T)':>12s} | {'Gamma S(T)':>12s}")
print("─" * 60)
for i, year in enumerate(year_labels):
    print(f"{year:>6d} | {rel_R[i,-1]:>10.4f} | {rel_S[i,-1]:>10.4f} | "
          f"{gamma_R[i,-1]:>12.6f} | {gamma_S[i,-1]:>12.6f}")

print(f"\nAverages:")
print(f"  Rel wealth R: {rel_R[:,-1].mean():.4f} ± {rel_R[:,-1].std():.4f}")
print(f"  Rel wealth S: {rel_S[:,-1].mean():.4f} ± {rel_S[:,-1].std():.4f}")
print(f"  Gamma R:      {gamma_R[:,-1].mean():.6f} ± {gamma_R[:,-1].std():.6f}")
print(f"  Gamma S:      {gamma_S[:,-1].mean():.6f} ± {gamma_S[:,-1].std():.6f}")