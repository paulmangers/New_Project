"""
Wealth Computations
===================
All wealth-related calculations: market wealth, relative and absolute
wealth w.r.t. both R (impacted) and S (fundamental) price processes.

Each quantity has a theoretical version (from paper formulas) and an
empirical version (from first principles) as a sanity check.
"""

import numpy as np


class WealthCalculator:
    """
    Computes wealth processes from SDE solution (R, Q, J) and market data.
    
    Args:
        params:    ModelParams (contains w0, G, impact parameters)
        R:         (T, d) impacted ranked prices from SDE simulation
        Q:         (T, d) holdings from SDE simulation
        J:         (T, d) impact states from SDE simulation
        S:         (T, d) fundamental ranked prices from data
        dates:     (T,) array of dates
    """
    
    def __init__(self, params, R: np.ndarray, Q: np.ndarray,
                 J: np.ndarray, S: np.ndarray, dates: np.ndarray):
        self.params = params
        self.R = R
        self.Q = Q
        self.J = J
        self.S = S
        self.dates = dates
        self.T, self.d = R.shape
        self.w0 = params.w0
    
    # ──────────────────────────────────────────────────────────────
    # Helper: Rbar and Sbar (total portfolio values, since N_k = 1)
    # ──────────────────────────────────────────────────────────────
    
    def Rbar(self, t_idx: int) -> float:
        """sum_k R_k(t)"""
        return np.sum(self.R[t_idx])
    
    def Sbar(self, t_idx: int) -> float:
        """sum_k S_k(t)"""
        return np.sum(self.S[t_idx])
    
    # ──────────────────────────────────────────────────────────────
    # Market wealth
    # ──────────────────────────────────────────────────────────────
    
    def market_wealth_R(self) -> np.ndarray:
        """
        W^M(t) = w * Rbar(t) / Rbar(0)
        Market wealth using impacted prices.
        Returns: (T,)
        """
        Rbar_0 = self.Rbar(0)
        return np.array([self.w0 * self.Rbar(i) / Rbar_0 for i in range(self.T)])
    
    def market_wealth_S(self) -> np.ndarray:
        """
        W^M(t) = w * Sbar(t) / Sbar(0)
        Market wealth using fundamental prices.
        Returns: (T,)
        """
        Sbar_0 = self.Sbar(0)
        return np.array([self.w0 * self.Sbar(i) / Sbar_0 for i in range(self.T)])
    
    # ──────────────────────────────────────────────────────────────
    # Helper: Gamma(t) for relative wealth
    # ──────────────────────────────────────────────────────────────
    
    def _Gamma(self, prices: np.ndarray, J: np.ndarray,
               include_impact_term: bool) -> np.ndarray:
        """
        Gamma(t) = - int_0^t G_t(s, mu(s)) ds
                   - 0.5 int_0^t sum_{i,j} G_xx_{ij}(s, mu(s)) d[mu_i, mu_j](s)
                   + 0.5 int_0^t sum_i (w / (Rbar(0)*Rbar(s))) * h_J[i] * K_i(s,s)
                     * d[partial_i G + G - (nabla G)^T mu](s)
        
        The third term is only included if include_impact_term=True
        (i.e., for R-wealth, not S-wealth).
        
        Args:
            prices: (T, d) — R or S depending on which wealth
            J:      (T, d) — impact states (only used if include_impact_term)
            include_impact_term: whether to include the third (impact) term
        Returns:
            (T,) Gamma process
        """
        T, d = self.T, self.d
        w = self.w0
        Gamma = np.zeros(T)
        
        # Precompute mu(s) for all s
        mu = np.zeros((T, d))
        for s in range(T):
            pbar = np.sum(prices[s])
            if pbar > 0:
                mu[s] = prices[s] / pbar
        
        Rbar_0 = np.sum(prices[0])
        
        # Accumulate Gamma
        cumul_term1 = 0.0  # - int G_t ds
        cumul_term2 = 0.0  # - 0.5 int sum G_xx d[mu_i, mu_j]
        cumul_term3 = 0.0  # + 0.5 int impact term
        
        # For term 3, precompute the scalar process
        # f_i(s) = partial_i G(s, mu(s)) + G(s, mu(s)) - nabla G(s, mu(s))^T mu(s)
        if include_impact_term:
            f = np.zeros((T, d))
            for s in range(T):
                G_val = self.params.G(s, mu[s])
                G_x_val = self.params.G_x(s, mu[s])
                for i in range(d):
                    f[s, i] = G_x_val[i] + G_val - np.dot(G_x_val, mu[s])
        
        for s in range(1, T):
            dt = 1.0
            
            # Term 1: - G_t(s, mu(s)) * dt
            cumul_term1 -= self.params.G_t(s, mu[s]) * dt
            
            # Term 2: - 0.5 * sum_{i,j} G_xx_{ij} * d[mu_i, mu_j]
            G_xx_val = self.params.G_xx(s, mu[s])  # (d, d)
            dmu = mu[s] - mu[s-1]                   # (d,)
            dmu_qv = np.outer(dmu, dmu)              # (d, d)
            cumul_term2 -= 0.5 * np.sum(G_xx_val * dmu_qv)
            
            # Term 3: impact correction (only for R-wealth)
            if include_impact_term:
                Rbar_s = np.sum(prices[s])
                df = f[s] - f[s-1]  # (d,) increments of f_i
                df_qv = df * df     # (d,) quadratic variation of f_i with itself
                
                for i in range(d):
                    h_J_i = self.params.impact.h_J[i](s, J[s, i])
                    K_i_ss = self.params.impact.K[i](s, s)
                    pref = w / (Rbar_0 * Rbar_s) * h_J_i * K_i_ss
                    cumul_term3 += 0.5 * pref * df_qv[i]
            
            Gamma[s] = cumul_term1 + cumul_term2 + cumul_term3
        
        return Gamma
    
    # ──────────────────────────────────────────────────────────────
    # Relative wealth w.r.t. R
    # ──────────────────────────────────────────────────────────────
    
    def theoretical_rel_R_wealth(self) -> np.ndarray:
        """
        V^Q(t) = 1 + G(t, mu(R(t))) - G(0, mu(R(0))) + Gamma(t)
        
        where Gamma includes the impact correction term.
        Returns: (T,)
        """
        mu_0 = self.R[0] / np.sum(self.R[0])
        G_0 = self.params.G(0, mu_0)
        
        Gamma = self._Gamma(self.R, self.J, include_impact_term=True)
        
        V = np.zeros(self.T)
        for t in range(self.T):
            mu_t = self.R[t] / np.sum(self.R[t])
            G_t = self.params.G(t, mu_t)
            V[t] = 1.0 + G_t - G_0 + Gamma[t]
        
        return V
    
    def empirical_rel_R_wealth(self) -> np.ndarray:
        """
        Empirical relative wealth w.r.t. R:
            emp_abs_R_wealth(t) / market_wealth_R(t)
        Returns: (T,)
        """
        return self.empirical_abs_R_wealth() / self.market_wealth_R()
    
    # ──────────────────────────────────────────────────────────────
    # Relative wealth w.r.t. S
    # ──────────────────────────────────────────────────────────────
    
    def theoretical_rel_S_wealth(self) -> np.ndarray:
        """
        V^Q(t) = 1 + G(t, mu(S(t))) - G(0, mu(S(0))) + Gamma(t)
        
        where Gamma does NOT include the impact correction term.
        Returns: (T,)
        """
        mu_0 = self.S[0] / np.sum(self.S[0])
        G_0 = self.params.G(0, mu_0)
        
        Gamma = self._Gamma(self.S, self.J, include_impact_term=False)
        
        V = np.zeros(self.T)
        for t in range(self.T):
            mu_t = self.S[t] / np.sum(self.S[t])
            G_t = self.params.G(t, mu_t)
            V[t] = 1.0 + G_t - G_0 + Gamma[t]
        
        return V
    
    def empirical_rel_S_wealth(self) -> np.ndarray:
        """
        Empirical relative wealth w.r.t. S:
            emp_abs_S_wealth(t) / market_wealth_S(t)
        Returns: (T,)
        """
        return self.empirical_abs_S_wealth() / self.market_wealth_S()
    
    # ──────────────────────────────────────────────────────────────
    # Absolute wealth w.r.t. R
    # ──────────────────────────────────────────────────────────────
    
    def theoretical_abs_R_wealth(self) -> np.ndarray:
        """
        W^Q_R(t) = w + int_0^t Q(s)^T dR(s) + 0.5 * sum_i [I_i, Q_i](t)
        
        where I_i(t) = h_i(t, J_i(t)) and
        [I_i, Q_i](t) = sum_{s=1}^{t} dI_i(s) * dQ_i(s)
        
        Returns: (T,) wealth process
        """
        T, d = self.T, self.d
        W = np.zeros(T)
        W[0] = self.w0
        
        cumul_integral = 0.0
        cumul_IQ_qv = np.zeros(d)  # [I_i, Q_i](t) accumulated
        
        # Precompute I_i(t) = h_i(t, J_i(t)) for all t
        I = np.array([[self.params.impact.h[k](i, self.J[i, k])
                        for k in range(d)] for i in range(T)])  # (T, d)
        
        for i in range(1, T):
            dR = self.R[i] - self.R[i-1]
            dQ = self.Q[i] - self.Q[i-1]
            dI = I[i] - I[i-1]
            
            # Ito integral: Q(t-1)^T dR(t)
            cumul_integral += np.dot(self.Q[i-1], dR)
            
            # Accumulate [I_i, Q_i](t) = sum dI_i * dQ_i
            cumul_IQ_qv += dI * dQ
            
            W[i] = self.w0 + cumul_integral + 0.5 * np.sum(cumul_IQ_qv)
        
        return W
    
    def empirical_abs_R_wealth(self) -> np.ndarray:
        """
        W(t) = Q(t)^T R(t)
        Direct portfolio value using holdings and impacted prices.
        
        Returns: (T,) wealth process
        """
        return np.array([np.dot(self.Q[i], self.R[i]) for i in range(self.T)])
    
    # ──────────────────────────────────────────────────────────────
    # Absolute wealth w.r.t. S
    # ──────────────────────────────────────────────────────────────
    
    def theoretical_abs_S_wealth(self) -> np.ndarray:
        """
        W^Q_S(t) = w + int_0^t Q(s)^T dS(s)
        No impact correction term since S is the fundamental price.
        
        Returns: (T,) wealth process
        """
        T = self.T
        W = np.zeros(T)
        W[0] = self.w0
        
        cumul_integral = 0.0
        
        for i in range(1, T):
            dS = self.S[i] - self.S[i-1]  # (d,)
            cumul_integral += np.dot(self.Q[i-1], dS)
            W[i] = self.w0 + cumul_integral
        
        return W
    
    def empirical_abs_S_wealth(self) -> np.ndarray:
        """
        W(t) = Q(t)^T S(t)
        Direct portfolio value using holdings and fundamental prices.
        
        Returns: (T,) wealth process
        """
        return np.array([np.dot(self.Q[i], self.S[i]) for i in range(self.T)])