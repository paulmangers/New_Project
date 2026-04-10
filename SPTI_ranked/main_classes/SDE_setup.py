from main_classes.model import ModelParams
import numpy as np


class SDESetup:
    """
    Computes all coefficients for the (R, Q, J) SDE system (Eq. 4.21).
    """
    
    def __init__(self, params: ModelParams):
        self.params = params
        self.d = params.impact.d
    
    # ──────────────────────────────────────────────────────────────
    # Centering operations (Eq. 4.13)
    # ──────────────────────────────────────────────────────────────
    
    @staticmethod
    def center_vector(phi: np.ndarray, x: np.ndarray) -> np.ndarray:
        """phi^x_i = phi_i - phi^T x"""
        return phi - np.dot(phi, x)
    
    @staticmethod
    def center_matrix(M: np.ndarray, x: np.ndarray) -> np.ndarray:
        """M^x_ij = M_ij - (Mx)_i - (Mx)_j + x^T M x"""
        Mx = M @ x
        xMx = x @ Mx
        return M - Mx[:, None] - Mx[None, :] + xMx
    
    @staticmethod
    def center_tensor(T: np.ndarray, x: np.ndarray) -> np.ndarray:
        """T^x_ijk — three-sided centering of a 3-tensor."""
        c1_0 = np.einsum('ljk,l->jk', T, x)
        c1_1 = np.einsum('ilk,l->ik', T, x)
        c1_2 = np.einsum('ijl,l->ij', T, x)
        single = c1_0[None, :, :] + c1_1[:, None, :] + c1_2[:, :, None]
        
        c2_0 = np.einsum('ilm,l,m->i', T, x, x)
        c2_1 = np.einsum('ljm,l,m->j', T, x, x)
        c2_2 = np.einsum('lmk,l,m->k', T, x, x)
        double = c2_0[:, None, None] + c2_1[None, :, None] + c2_2[None, None, :]
        
        triple = np.einsum('lmn,l,m,n->', T, x, x, x)
        
        return T - single + double - triple
    
    # ──────────────────────────────────────────────────────────────
    # Basic functions
    # ──────────────────────────────────────────────────────────────
    
    def Rbar(self, r: np.ndarray) -> float:
        """Rbar(r) = sum_k r_k  (since N_k = 1)."""
        return np.sum(r)
    
    def mu(self, r: np.ndarray) -> np.ndarray:
        """mu_k(r) = r_k / Rbar(r)."""
        return r / self.Rbar(r)
    
    def _K_tt_diag(self, t: float) -> np.ndarray:
        """(d,) vector of K_k(t,t) for each rank."""
        return np.array([self.params.impact.K[k](t, t) for k in range(self.d)])
    
    def _h_J_vals(self, t: float, J: np.ndarray) -> np.ndarray:
        """(d,) vector of h_J[k](t, J_k) for each rank."""
        return np.array([self.params.impact.h_J[k](t, J[k]) for k in range(self.d)])
    
    def _h_JJ_vals(self, t: float, J: np.ndarray) -> np.ndarray:
        """(d,) vector of h_JJ[k](t, J_k) for each rank."""
        return np.array([self.params.impact.h_JJ[k](t, J[k]) for k in range(self.d)])
    
    def _h_t_vals(self, t: float, J: np.ndarray) -> np.ndarray:
        """(d,) vector of h_t[k](t, J_k) for each rank."""
        return np.array([self.params.impact.h_t[k](t, J[k]) for k in range(self.d)])
    
    # ──────────────────────────────────────────────────────────────
    # Building blocks: A^R, A^Q (Eq. 4.15, 4.16)
    # ──────────────────────────────────────────────────────────────
    
    def A_R(self, t: float, r: np.ndarray, J: np.ndarray,
            r0: np.ndarray) -> np.ndarray:
        """Eq. 4.15: A^R_kj. Returns (d, d). NOT symmetric."""
        d = self.d
        w = self.params.w0
        mu_r = self.mu(r)
        
        G_xx_centered = self.center_matrix(self.params.G_xx(t, mu_r), mu_r)
        prefactor = (w * self._h_J_vals(t, J) * self._K_tt_diag(t)
                     / (self.Rbar(r0) * self.Rbar(r)))
        
        return np.eye(d) - prefactor[:, None] * G_xx_centered
    
    def A_Q(self, t: float, r: np.ndarray, r0: np.ndarray) -> np.ndarray:
        """Eq. 4.16: A^Q_kj. Returns (d, d). No J dependence."""
        mu_r = self.mu(r)
        G_xx_centered = self.center_matrix(self.params.G_xx(t, mu_r), mu_r)
        return (self.params.w0 / (self.Rbar(r0) * self.Rbar(r))) * G_xx_centered
    
    # ──────────────────────────────────────────────────────────────
    # Building blocks: B, Upsilon (Eq. 4.17, 4.18)
    # ──────────────────────────────────────────────────────────────
    
    def B(self, t: float, r: np.ndarray, J: np.ndarray,
          r0: np.ndarray) -> np.ndarray:
        """Eq. 4.17: B_jk. Returns (d, d)."""
        d = self.d
        w = self.params.w0
        mu_r = self.mu(r)
        
        G_xx_val = self.params.G_xx(t, mu_r)
        centered_rows = np.array([self.center_vector(G_xx_val[j, :], mu_r)
                                  for j in range(d)])
        
        pref = (w**2 / (self.Rbar(r0) * self.Rbar(r))) * self._h_J_vals(t, J) * self._K_tt_diag(t)
        second_term = centered_rows @ np.diag(pref) @ centered_rows.T
        
        return -2.0 * G_xx_val + second_term
    
    def Upsilon(self, t: float, r: np.ndarray, J: np.ndarray,
                r0: np.ndarray) -> np.ndarray:
        """Eq. 4.18: Upsilon_ilm. Returns (d, d, d)."""
        mu_r = self.mu(r)
        prefactor = self.params.w0 / (self.Rbar(r0) * self.Rbar(r)**2)
        
        G_xx_centered = self.center_matrix(self.params.G_xx(t, mu_r), mu_r)
        G_xxx_centered = self.center_tensor(self.params.G_xxx(t, mu_r), mu_r)
        B_centered = self.center_matrix(self.B(t, r, J, r0), mu_r)
        
        term1 = -G_xx_centered[:, None, :]       # (d, 1, d) -> (i, _, m)
        term2 = 0.5 * G_xxx_centered             # (d, d, d) -> (i, l, m)
        term3 = 0.5 * B_centered[None, :, :]     # (1, d, d) -> (_, l, m)
        
        return prefactor * (term1 + term2 + term3)
    
    # ──────────────────────────────────────────────────────────────
    # Building block: b^J (path-dependent drift of J)
    # ──────────────────────────────────────────────────────────────
    
    def b_J(self, t: float, k: int, omega_path: np.ndarray,
            times: np.ndarray) -> float:
        """
        b^J_k(t, omega) = J0_t[k](t) + K_t[k](t,t)*omega_k(t)
                         - K_t[k](t,0)*omega_k(0)
                         - integral_0^t K_st[k](t,s)*omega_k(s) ds
        """
        imp = self.params.impact
        term1 = imp.J0_t[k](t)
        term2 = imp.K_t[k](t, t) * omega_path[-1]
        term3 = -imp.K_t[k](t, 0.0) * omega_path[0]
        
        integrand = np.array([imp.K_st[k](t, s) * omega_path[i]
                              for i, s in enumerate(times)])
        term4 = -np.trapz(integrand, times)
        
        return term1 + term2 + term3 + term4
    
    def b_J_vec(self, t: float, omega_paths: np.ndarray,
                times: np.ndarray) -> np.ndarray:
        """Vectorized b^J for all ranks. Returns (d,)."""
        return np.array([self.b_J(t, k, omega_paths[:, k], times)
                         for k in range(self.d)])
    
    # ──────────────────────────────────────────────────────────────
    # Beta coefficients (dS terms)
    # ──────────────────────────────────────────────────────────────
    
    def beta_R(self, t: float, r: np.ndarray, J: np.ndarray,
               r0: np.ndarray) -> np.ndarray:
        """beta^R = (A^R)^{-1}. Returns (d, d)."""
        return np.linalg.inv(self.A_R(t, r, J, r0))
    
    def beta_Q(self, t: float, r: np.ndarray, J: np.ndarray,
               r0: np.ndarray) -> np.ndarray:
        """beta^Q = A^Q @ beta^R. Returns (d, d)."""
        return self.A_Q(t, r, r0) @ self.beta_R(t, r, J, r0)
    
    def beta_J(self, t: float, r: np.ndarray, J: np.ndarray,
               r0: np.ndarray) -> np.ndarray:
        """beta^J = diag(K(t,t)) @ beta^Q. Returns (d, d)."""
        K_diag = self._K_tt_diag(t)
        return K_diag[:, None] * self.beta_Q(t, r, J, r0)
    
    # ──────────────────────────────────────────────────────────────
    # Alpha coefficients (dt terms — path-dependent via Q)
    # ──────────────────────────────────────────────────────────────
    
    def alpha_R(self, t: float, r: np.ndarray, J: np.ndarray,
                r0: np.ndarray, Q_path: np.ndarray,
                times: np.ndarray) -> np.ndarray:
        """
        alpha^R = beta^R @ (h_t + h_J ∘ b^J
            + (w/Rbar(r0)) * h_J ∘ K(t,t) ∘ center_vector(G_tx, mu(r)))
        Returns (d,).
        """
        d = self.d
        w = self.params.w0
        mu_r = self.mu(r)
        
        h_t = self._h_t_vals(t, J)
        h_J = self._h_J_vals(t, J)
        K_tt = self._K_tt_diag(t)
        bJ = self.b_J_vec(t, Q_path, times)
        
        G_tx_centered = self.center_vector(self.params.G_tx(t, mu_r), mu_r)
        
        line1 = h_t + h_J * bJ
        line2 = (w / self.Rbar(r0)) * h_J * K_tt * G_tx_centered
        
        return self.beta_R(t, r, J, r0) @ (line1 + line2)
    
    def alpha_Q(self, t: float, r: np.ndarray, J: np.ndarray,
                r0: np.ndarray, Q_path: np.ndarray,
                times: np.ndarray) -> np.ndarray:
        """alpha^Q = A^Q @ alpha^R + (w/Rbar(r0)) * center_vector(G_tx, mu(r)). Returns (d,)."""
        mu_r = self.mu(r)
        G_tx_centered = self.center_vector(self.params.G_tx(t, mu_r), mu_r)
        
        aR = self.alpha_R(t, r, J, r0, Q_path, times)
        return self.A_Q(t, r, r0) @ aR + (self.params.w0 / self.Rbar(r0)) * G_tx_centered
    
    def alpha_J(self, t: float, r: np.ndarray, J: np.ndarray,
                r0: np.ndarray, Q_path: np.ndarray,
                times: np.ndarray) -> np.ndarray:
        """alpha^J = diag(K(t,t)) @ alpha^Q + b^J. Returns (d,)."""
        K_diag = self._K_tt_diag(t)
        aQ = self.alpha_Q(t, r, J, r0, Q_path, times)
        bJ = self.b_J_vec(t, Q_path, times)
        return K_diag * aQ + bJ
    
    # ──────────────────────────────────────────────────────────────
    # Gamma coefficients (d[S] terms)
    # ──────────────────────────────────────────────────────────────
    
    def gamma_R(self, t: float, r: np.ndarray, J: np.ndarray,
                r0: np.ndarray) -> np.ndarray:
        """gamma^R_{ijk} = sum_n beta^R_{in} * gamma_tilde^R_{njk}. Returns (d,d,d)."""
        d = self.d
        
        beta = self.beta_R(t, r, J, r0)
        Ups = self.Upsilon(t, r, J, r0)
        AQ_beta = self.A_Q(t, r, r0) @ beta
        
        h_J = self._h_J_vals(t, J)
        h_JJ = self._h_JJ_vals(t, J)
        K_tt = self._K_tt_diag(t)
        
        Ups_contracted = np.einsum('ilm,jl,km->ijk', Ups, beta, beta)
        term1 = (h_J * K_tt)[:, None, None] * Ups_contracted
        term2 = (0.5 * h_JJ * K_tt**2)[:, None, None] * AQ_beta[:, :, None] * AQ_beta[:, None, :]
        
        gamma_tilde = term1 + term2
        return np.einsum('in,njk->ijk', beta, gamma_tilde)
    
    def gamma_Q(self, t: float, r: np.ndarray, J: np.ndarray,
                r0: np.ndarray) -> np.ndarray:
        """gamma^Q_{ijk} = (A^Q @ gamma^R_{.jk})_i + sum_{l,m} Ups_{ilm} beta_{jl} beta_{km}. Returns (d,d,d)."""
        AQ = self.A_Q(t, r, r0)
        gR = self.gamma_R(t, r, J, r0)
        Ups = self.Upsilon(t, r, J, r0)
        beta = self.beta_R(t, r, J, r0)
        
        term1 = np.einsum('in,njk->ijk', AQ, gR)
        term2 = np.einsum('ilm,jl,km->ijk', Ups, beta, beta)
        return term1 + term2
    
    def gamma_J(self, t: float, r: np.ndarray, J: np.ndarray,
                r0: np.ndarray) -> np.ndarray:
        """gamma^J_{ijk} = diag(K(t,t))_i * gamma^Q_{ijk}. Returns (d,d,d)."""
        K_diag = self._K_tt_diag(t)
        return K_diag[:, None, None] * self.gamma_Q(t, r, J, r0)
