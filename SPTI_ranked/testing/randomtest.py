import pandas as pd
import numpy as np
from main_classes.Dataloader import DataLoader
from main_classes.model_library import (
    make_G_entropy, make_K_exponential, make_h_linear,
    make_J0_zero, build_model_params,
)
from main_classes.SDE_setup import SDESetup
from main_classes.SDE_simulator import SDESimulator

TOP_D = 10
W0 = 1000000.0
START_DATE = "2009-01-02"
END_DATE = "2009-06-30"

dl = DataLoader("top500_by_cap.parquet", TOP_D, START_DATE, END_DATE,
                rank_by='cap', reselect_every=1)

# Find when 87031 leaves
last_in = None
first_out = None
for t in range(dl.T):
    rm = dl.get_rank_permno_map(t)
    if 87031 in rm.values():
        last_in = t
    elif last_in is not None and first_out is None:
        first_out = t
        break

print(f"87031 last in top 10: day {last_in} ({pd.Timestamp(dl.dates[last_in]).date()})")
print(f"87031 first out:      day {first_out} ({pd.Timestamp(dl.dates[first_out]).date()})")

# Show transition
for t in range(last_in - 1, min(dl.T, first_out + 2)):
    rm = dl.get_rank_permno_map(t)
    rank_of_87031 = [k for k, v in rm.items() if v == 87031]
    print(f"\nDay {t} ({pd.Timestamp(dl.dates[t]).date()}):")
    print(f"  87031 at rank: {rank_of_87031}")
    print(f"  Full map: {rm}")
    print(f"  Prices: {np.array2string(dl.get_ranked_prices(t), precision=2, separator=', ')}")

# Run SDE
G_tuple = make_G_entropy(N=20, T_total=dl.T)
K_tuple = make_K_exponential(kappa=0.1)
H_tuple = make_h_linear(lam=1e-6)
J0_tuple = make_J0_zero()
params = build_model_params(TOP_D, G_tuple, K_tuple, H_tuple, J0_tuple, W0)

sde = SDESetup(params)
sim = SDESimulator(sde, dl)
R, Q, J = sim.simulate(START_DATE, END_DATE)

# Show Q, J around the delisting
print(f"\n{'='*60}")
print(f"Q and J around delisting:")
print(f"{'='*60}")
for t in range(last_in - 1, min(dl.T, first_out + 2)):
    rm = dl.get_rank_permno_map(t)
    rank_87031 = [k for k, v in rm.items() if v == 87031]
    
    # What permno replaced 87031?
    if t == first_out:
        prev_rm = dl.get_rank_permno_map(t - 1)
        old_rank = [k for k, v in prev_rm.items() if v == 87031][0]
        new_permno = rm[old_rank]
        print(f"\n  *** REPLACEMENT: rank {old_rank}: 87031 -> {new_permno}")
    
    print(f"\nDay {t} ({pd.Timestamp(dl.dates[t]).date()}):")
    print(f"  87031 at rank: {rank_87031}")
    print(f"  Q = {np.array2string(Q[t], precision=2, separator=', ')}")
    print(f"  J = {np.array2string(J[t], precision=2, separator=', ')}")
    print(f"  R = {np.array2string(R[t], precision=2, separator=', ')}")

# Wealth impact
print(f"\n{'='*60}")
print(f"Wealth around delisting:")
print(f"{'='*60}")
for t in range(last_in - 1, min(dl.T, first_out + 2)):
    emp_wealth = np.dot(Q[t], R[t])
    print(f"  Day {t}: Q^T R = {emp_wealth:.2f}")