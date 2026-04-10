"""
Playground
==========
Set parameters, run SDE simulation, analyze results.

Requires pre-built datasets (run build_datasets.py first):
  - top500_by_cap.parquet
  - top500_by_price.parquet
  - top500_by_vol.parquet
"""

import numpy as np
import pandas as pd
from main_classes.model_library import (
    make_G_entropy, make_G_power, make_G_quadratic, make_G_paper,
    make_K_exponential, make_K_power_law,
    make_h_linear, make_h_sqrt,
    make_J0_zero, make_J0_decaying,
    build_model_params,
)
from main_classes.SDE_setup import SDESetup
from main_classes.SDE_simulator import SDESimulator
from main_classes.Dataloader import DataLoader
from data_analysis.result_analysis import ResultsAnalysis
from data_analysis.rank_switches import analyze_rank_switches
from data_analysis.analysis_plots import DataAnalysis

# ══════════════════════════════════════════════════════════════
# 1. Settings
# ══════════════════════════════════════════════════════════════

TOP_D = 5
W0 = 10000000.0
START_DATE = "2018-01-02"
END_DATE = "2018-12-31"

# Choose dataset (determines the universe of available stocks):
#   'top500_by_cap.parquet'   — stocks ever in top 500 by market cap
#   'top500_by_price.parquet' — stocks ever in top 500 by price
#   'top500_by_vol.parquet'   — stocks ever in top 500 by volume
DATA_PATH = "top500_by_cap.parquet"

RANK_BY = 'price'
RESELECT_EVERY = None # 1=daily, None=fixed, or any int for every m days

# ══════════════════════════════════════════════════════════════
# 2. Choose model components (uncomment one per category)
# ══════════════════════════════════════════════════════════════
dl = DataLoader(DATA_PATH, TOP_D, START_DATE, END_DATE,
                rank_by=RANK_BY, reselect_every=RESELECT_EVERY)

# --- G ---
#G_tuple = make_G_paper(N=40, T_total=dl.T)
G_tuple = make_G_entropy(N=40, T_total=dl.T)
#G_tuple = make_G_power(N=40, p=1, T_total=dl.T)
#G_tuple = make_G_quadratic(-np.eye(TOP_D))

# --- Kernel ---
K_tuple = make_K_exponential(kappa=0.1)
#K_tuple = make_K_power_law(alpha=0.5, epsilon=2.5)

# --- Impact shape ---
H_tuple = make_h_linear(lam=4.5*1e-8)
#H_tuple = make_h_sqrt(lam=4.5*1e-8)

# --- Initial impact ---
J0_tuple = make_J0_zero()
# J0_tuple = make_J0_decaying(J_init=0.1, decay_rate=1.0)

# ══════════════════════════════════════════════════════════════
# 3. Build model and simulate
# ══════════════════════════════════════════════════════════════

params = build_model_params(TOP_D, G_tuple, K_tuple, H_tuple, J0_tuple, W0)

sde = SDESetup(params)
sim = SDESimulator(sde, dl)

print("Running SDE simulation...")
R, Q, J = sim.simulate(START_DATE, END_DATE)
print(f"Done: T={R.shape[0]}, d={R.shape[1]}")

# ══════════════════════════════════════════════════════════════
# 4. Analyze results
# ══════════════════════════════════════════════════════════════

S = np.array([dl.get_ranked_prices(i) for i in range(len(R))])

da = DataAnalysis("top500_by_cap.parquet")

# Cap distribution snapshots
da.plot_capital_distribution_snapshots(
    rank_by='cap', top_d=500,
    log_x=True, log_y=True, seed=40, n_days_per_year=30
)

# Price distribution snapshots
da.plot_capital_distribution_snapshots(
    rank_by='price', top_d=500,
    log_x=True, log_y=True, seed=40, n_days_per_year=30
)

'''
ra = ResultsAnalysis(params=params, R=R, Q=Q, J=J, S=S, dates=dl.dates)
ra.plot_ranked_prices_diagnostic(dl)
ra.plot_all_prices(dl)
ra.plot_holdings_diagnostic(dl)
ra.plot_impact_diagnostic(dl)


ra = ResultsAnalysis(params=params, R=R, Q=Q, J=J, S=S, dates=dl.dates)
ra.plot_relative_wealth()
ra.plot_prices(ranks=[0, 1])
ra.plot_holdings(ranks=[0, 1])
ra.plot_holdings_by_name(Q=Q, dl=dl, dates=dl.dates)
ra.plot_impact_states(ranks=[0, 1, 2])
ra.plot_gamma()




da = DataAnalysis("top500_by_cap.parquet")

# Capital distribution curve 
da.plot_capital_distribution(
    rank_by='cap',
    top_d=500,
    log_x=False,
    log_y=True
)

# Price distribution curve
da.plot_capital_distribution(
    rank_by='price',
    top_d=500,
    show_fit=True,
    log_x=False,
    log_y=True
)


# ══════════════════════════════════════════════════════════════
# 5. Self-financing diagnostic
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("SELF-FINANCING DIAGNOSTIC")
print("=" * 70)

T = R.shape[0]

# Theoretical wealth: w + int Q dR + 0.5 [I, Q]
theo_abs_R = ra.wc.theoretical_abs_R_wealth()

# Empirical: Q^T R (no cash tracking)
emp_QR = np.array([np.dot(Q[i], R[i]) for i in range(T)])

# Empirical with cash: Q^T R + Cash
cash = W0 - np.dot(Q[0], R[0])
emp_with_cash = np.zeros(T)
emp_with_cash[0] = np.dot(Q[0], R[0]) + cash
for i in range(1, T):
    dQ = Q[i] - Q[i-1]
    cash -= np.dot(R[i], dQ)
    emp_with_cash[i] = np.dot(Q[i], R[i]) + cash

# Decompose theoretical into integral + QV correction
I_proc = np.array([[params.impact.h[k](i, J[i, k]) for k in range(R.shape[1])] for i in range(T)])
cumul_integral = 0.0
cumul_IQ_qv = np.zeros(R.shape[1])
integral_only = np.zeros(T)
qv_correction = np.zeros(T)
integral_only[0] = W0
for i in range(1, T):
    dR = R[i] - R[i-1]
    dQ = Q[i] - Q[i-1]
    dI = I_proc[i] - I_proc[i-1]
    cumul_integral += np.dot(Q[i-1], dR)
    cumul_IQ_qv += dI * dQ
    integral_only[i] = W0 + cumul_integral
    qv_correction[i] = 0.5 * np.sum(cumul_IQ_qv)

# Rebalancing cost
cumul_rebal = 0.0
rebal_cost = np.zeros(T)
for i in range(1, T):
    dQ = Q[i] - Q[i-1]
    cumul_rebal += np.dot(R[i], dQ)
    rebal_cost[i] = cumul_rebal

# Print summary at key time points
print(f"\n{'Step':>6s} | {'Q^T R':>12s} | {'Q^T R+Cash':>12s} | {'Theo':>12s} | {'Q^T R - Theo':>12s} | {'Cash':>12s}")
print("─" * 85)
steps = [0, 1, 5, 10, T//4, T//2, 3*T//4, T-1]
for i in steps:
    diff = emp_QR[i] - theo_abs_R[i]
    c = emp_with_cash[i] - np.dot(Q[i], R[i])  # just the cash part
    print(f"{i:>6d} | {emp_QR[i]:>12.4f} | {emp_with_cash[i]:>12.4f} | {theo_abs_R[i]:>12.4f} | {diff:>12.4e} | {c:>12.4f}")

print(f"\nAt terminal time T={T-1}:")
print(f"  Q^T R:             {emp_QR[-1]:.6f}")
print(f"  Q^T R + Cash:      {emp_with_cash[-1]:.6f}")
print(f"  Theoretical:       {theo_abs_R[-1]:.6f}")
print(f"  |Q^T R - Theo|:    {abs(emp_QR[-1] - theo_abs_R[-1]):.6e}")
print(f"  |WithCash - Theo|: {abs(emp_with_cash[-1] - theo_abs_R[-1]):.6e}")
print(f"  Integral only:     {integral_only[-1]:.6f}")
print(f"  QV correction:     {qv_correction[-1]:.6e}")
print(f"  Cumul rebal cost:  {rebal_cost[-1]:.6f}")
print(f"  Budget at t=0:     Q[0]^T R[0] = {np.dot(Q[0], R[0]):.6f} (should be {W0})")

# Count rank changes
n_rc = sum(1 for i in range(1, dl.T) 
           if dl.rank_permno_map[i] != dl.rank_permno_map[i-1])
print(f"\n  Rank changes: {n_rc}")
print(f"  SF error per rank change: {abs(emp_QR[-1] - theo_abs_R[-1]) / max(n_rc, 1):.6e}")
'''