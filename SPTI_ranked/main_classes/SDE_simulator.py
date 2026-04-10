
from typing import Tuple, Optional
import numpy as np
from main_classes.SDE_setup import SDESetup
from main_classes.Dataloader import DataLoader

class SDESimulator:
    """
    Euler scheme for the (R, Q, J) SDE system (Eq. 4.21).
    Driven by ranked price increments dS and cross quadratic covariation d[S].
    """
    
    def __init__(self, sde_setup: SDESetup, dataloader: DataLoader):
        self.sde = sde_setup
        self.data = dataloader
        self.d = sde_setup.d
        
        self.R = None
        self.Q = None
        self.J = None
        self.dates = None
    
    def simulate(self, start_date, end_date, seed: Optional[int] = None
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Euler simulation of the (R, Q, J) system.
        
        Returns:
            R: (T, d) impacted ranked prices
            Q: (T, d) holdings
            J: (T, d) impact states
        """
        dates = self.data.get_dates(start_date, end_date)
        T = len(dates)
        d = self.d
        sde = self.sde
        
        R = np.zeros((T, d))
        Q = np.zeros((T, d))
        J = np.zeros((T, d))
        
        # Initial conditions
        S0 = self.data.get_ranked_prices(dates[0])
        R[0] = S0.copy()
        r0 = R[0].copy()  # fixed throughout simulation
        
        # Q(0) from Eq. 4.12: q0_i = (w/Rbar(r0)) * (center_vector(G_x, mu(r0))_i + 1)
        mu_r0 = sde.mu(r0)
        Rbar_r0 = sde.Rbar(r0)
        G_x_0 = sde.params.G_x(0.0, mu_r0)
        Q[0] = (sde.params.w0 / Rbar_r0) * (sde.center_vector(G_x_0, mu_r0) + 1.0)
        
        J[0] = np.array([sde.params.impact.J0[k](0.0) for k in range(d)])
        
        # Time array (will be used for integrals in b^J)
        time_floats = np.arange(T, dtype=float)
        
        # Euler loop: dX = alpha dt + beta @ dS + gamma ⊗ d[S]
        for i in range(1, T):
            t = time_floats[i]
            dt = 1.0
            
            S_prev = self.data.get_ranked_prices(dates[i - 1])
            S_curr = self.data.get_ranked_prices(dates[i])
            dS = S_curr - S_prev                                  # (d,)
            dqv = self.data.get_quadratic_covariation(dates[i])   # (d, d)
            
            times_so_far = time_floats[:i]  # for Q path integral
            
            # STEP 1: Update Q first (predictable — based on state at i-1)
            Q_path = Q[:i]  # (i, d)
            
            a_Q = sde.alpha_Q(t, R[i-1], J[i-1], r0, Q_path, times_so_far)
            b_Q = sde.beta_Q(t, R[i-1], J[i-1], r0)               # (d, d)
            c_Q = sde.gamma_Q(t, R[i-1], J[i-1], r0)              # (d, d, d)
            
            Q[i] = Q[i-1] + a_Q * dt + b_Q @ dS + np.einsum('ijk,jk->i', c_Q, dqv)
            
            # STEP 2: Update R and J using Q[i] (now known/decided)
            Q_path_updated = Q[:i+1]  # (i+1, d)
            times_updated = time_floats[:i+1]
            
            a_R = sde.alpha_R(t, R[i-1], J[i-1], r0, Q_path_updated, times_updated)
            b_R = sde.beta_R(t, R[i-1], J[i-1], r0)               # (d, d)
            c_R = sde.gamma_R(t, R[i-1], J[i-1], r0)              # (d, d, d)
            
            R[i] = R[i-1] + a_R * dt + b_R @ dS + np.einsum('ijk,jk->i', c_R, dqv)
            
            a_J = sde.alpha_J(t, R[i-1], J[i-1], r0, Q_path_updated, times_updated)
            b_J = sde.beta_J(t, R[i-1], J[i-1], r0)               # (d, d)
            c_J = sde.gamma_J(t, R[i-1], J[i-1], r0)              # (d, d, d)
            
            J[i] = J[i-1] + a_J * dt + b_J @ dS + np.einsum('ijk,jk->i', c_J, dqv)
        
        self.R, self.Q, self.J, self.dates = R, Q, J, dates
        return R, Q, J
    
    def compute_wealth_R(self) -> np.ndarray:
        """
        Wealth process using impacted ranked prices R.
        Requires simulate() to have been called.
        Returns: (T,) wealth process
        """
        assert self.R is not None, "Run simulate() first"
        # TODO: implement wealth formula from paper
        raise NotImplementedError
    
    def compute_wealth_S(self) -> np.ndarray:
        """
        Wealth process using fundamental ranked prices S (from data).
        Depends on Q (holdings) only — S is unimpacted.
        Returns: (T,) wealth process
        """
        assert self.Q is not None, "Run simulate() first"
        # TODO: implement wealth formula from paper (depends on Q and S only)
        raise NotImplementedError
    
    def compute_distance_R_to_S(self) -> np.ndarray:
        """
        Process RS_distance(t) = R(t) - S(t) for each rank.
        Returns: (T, d) distance process
        """
        assert self.R is not None, "Run simulate() first"
        S = np.array([self.data.get_ranked_prices(d) for d in self.dates])
        return self.R - S