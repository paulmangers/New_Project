"""
Model Library
=============
Pre-defined generating functions G, propagator kernels K,
impact shape functions h, and initial impact trajectories J0.

Each comes with all required derivatives, analytically computed.
All functions are factory functions that take parameters and return callables.

Usage:
    G, G_t, G_tx, G_x, G_xx, G_xxx = make_G_entropy(d)
    K, K_t, K_st = make_K_exponential(kappa)
    h, h_t, h_J, h_JJ = make_h_linear(lam)
    J0, J0_t = make_J0_zero()
"""

import numpy as np


# ══════════════════════════════════════════════════════════════════════
# GENERATING FUNCTIONS G(t, x)
# ══════════════════════════════════════════════════════════════════════
def make_psi(N=None, T_total=None):
    if N is None or T_total is None:
        return lambda t: 1.0, lambda t: 0.0
    
    T0 = N
    T1 = T_total - N
    T = T_total
    
    def chi(u):
        if u >= 1.0: return 1.0
        return 3.0 * u**2 - 2.0 * u**3
    
    def chi_prime(u):
        if u >= 1.0: return 0.0
        return 6.0 * u - 6.0 * u**2
    
    def psi(t):
        if t <= T0:
            return chi(t / T0) if T0 > 0 else 1.0
        elif t < T1:
            return 1.0
        else:
            return 1.0 - chi((t - T1) / (T - T1)) if T > T1 else 0.0
    
    def psi_prime(t):
        if t <= T0:
            return chi_prime(t / T0) / T0 if T0 > 0 else 0.0
        elif t < T1:
            return 0.0
        else:
            return -chi_prime((t - T1) / (T - T1)) / (T - T1) if T > T1 else 0.0
    
    return psi, psi_prime

def make_G_entropy(N=None, T_total=None):
    psi, psi_prime = make_psi(N, T_total)
    
    def H(x):
        x_s = np.clip(x, 1e-15, None)
        return -np.sum(x_s * np.log(x_s))
    def H_x(x):
        x_s = np.clip(x, 1e-15, None)
        return -np.log(x_s) - 1.0
    def H_xx(x):
        x_s = np.clip(x, 1e-15, None)
        return -np.diag(1.0 / x_s)
    def H_xxx(x):
        d = len(x)
        x_s = np.clip(x, 1e-15, None)
        T = np.zeros((d, d, d))
        for i in range(d):
            T[i, i, i] = 1.0 / x_s[i]**2
        return T
    
    def G(t, x):     return psi(t) * H(x)
    def G_t(t, x):   return psi_prime(t) * H(x)
    def G_tx(t, x):  return psi_prime(t) * H_x(x)
    def G_x(t, x):   return psi(t) * H_x(x)
    def G_xx(t, x):  return psi(t) * H_xx(x)
    def G_xxx(t, x): return psi(t) * H_xxx(x)
    
    return G, G_t, G_tx, G_x, G_xx, G_xxx

def make_G_power(p, N=None, T_total=None):
    psi, psi_prime = make_psi(N, T_total)
    
    def H(x):
        x_s = np.clip(x, 1e-15, None)
        return np.sum(x_s**p)**(1.0 / p)
    def H_x(x):
        x_s = np.clip(x, 1e-15, None)
        S = np.sum(x_s**p)
        return S**(1.0/p - 1) * x_s**(p - 1)
    def H_xx(x):
        x_s = np.clip(x, 1e-15, None)
        S = np.sum(x_s**p)
        a = 1.0/p - 1
        f = x_s**(p - 1)
        Hess = a * S**(a - 1) * p * np.outer(f, f)
        Hess += S**a * (p - 1) * np.diag(x_s**(p - 2))
        return Hess
    def H_xxx(x):
        d = len(x)
        x_s = np.clip(x, 1e-15, None)
        S = np.sum(x_s**p)
        a = 1.0/p - 1
        f = x_s**(p - 1)
        g = x_s**(p - 2)
        T = np.zeros((d, d, d))
        c1 = a * (a - 1) * S**(a - 2) * p**2
        for i in range(d):
            for j in range(d):
                for k in range(d):
                    T[i, j, k] += c1 * f[i] * f[j] * f[k]
        c23 = a * S**(a - 1) * p * (p - 1)
        for i in range(d):
            for j in range(d):
                T[i, j, i] += c23 * g[i] * f[j]
                T[i, j, j] += c23 * f[i] * g[j]
        c4 = a * S**(a - 1) * p * (p - 1)
        for i in range(d):
            for k in range(d):
                T[i, i, k] += c4 * f[k] * g[i]
        c5 = S**a * (p - 1) * (p - 2)
        for i in range(d):
            T[i, i, i] += c5 * x_s[i]**(p - 3)
        return T
    
    def G(t, x):     return psi(t) * H(x)
    def G_t(t, x):   return psi_prime(t) * H(x)
    def G_tx(t, x):  return psi_prime(t) * H_x(x)
    def G_x(t, x):   return psi(t) * H_x(x)
    def G_xx(t, x):  return psi(t) * H_xx(x)
    def G_xxx(t, x): return psi(t) * H_xxx(x)
    
    return G, G_t, G_tx, G_x, G_xx, G_xxx

def make_G_paper(N, T_total):
    psi, psi_prime = make_psi(N, T_total)
    
    def H(mu):      return 1.0 - 0.5 * np.sum(mu**2)
    def H_x(mu):    return -mu
    def H_xx(mu):   return -np.eye(len(mu))
    def H_xxx(mu):  return np.zeros((len(mu), len(mu), len(mu)))
    
    def G(t, mu):     return psi(t) * H(mu)
    def G_t(t, mu):   return psi_prime(t) * H(mu)
    def G_tx(t, mu):  return psi_prime(t) * H_x(mu)
    def G_x(t, mu):   return psi(t) * H_x(mu)
    def G_xx(t, mu):  return psi(t) * H_xx(mu)
    def G_xxx(t, mu): return psi(t) * H_xxx(mu)
    
    return G, G_t, G_tx, G_x, G_xx, G_xxx

def make_G_quadratic(A, N=None, T_total=None):
    A = np.array(A, dtype=float)
    psi, psi_prime = make_psi(N, T_total)
    
    def H(x):     return 0.5 * x @ A @ x
    def H_x(x):   return A @ x
    def H_xx(x):  return A.copy()
    def H_xxx(x): return np.zeros((len(x), len(x), len(x)))
    
    def G(t, x):     return psi(t) * H(x)
    def G_t(t, x):   return psi_prime(t) * H(x)
    def G_tx(t, x):  return psi_prime(t) * H_x(x)
    def G_x(t, x):   return psi(t) * H_x(x)
    def G_xx(t, x):  return psi(t) * H_xx(x)
    def G_xxx(t, x): return psi(t) * H_xxx(x)
    
    return G, G_t, G_tx, G_x, G_xx, G_xxx


# ══════════════════════════════════════════════════════════════════════
# PROPAGATOR KERNELS K_k(t, s)
# ══════════════════════════════════════════════════════════════════════

def make_K_exponential(kappa):
    """
    K(t, s) = exp(-kappa * (t - s))
    
    Exponential decay kernel. Impact decays with half-life ln(2)/kappa.
    
    Derivatives:
        K_t(t,s)  = -kappa * exp(-kappa*(t-s))
        K_st(t,s) = -kappa^2 * exp(-kappa*(t-s))
    
    Args:
        kappa: decay rate (> 0)
    
    Returns: (K, K_t, K_st)
    """
    def K(t, s):
        return np.exp(-kappa * (t - s))
    
    def K_t(t, s):
        return -kappa * np.exp(-kappa * (t - s))
    
    def K_st(t, s):
        return -kappa**2 * np.exp(-kappa * (t - s))
    
    return K, K_t, K_st


def make_K_power_law(alpha, epsilon=1e-3):
    """
    K(t, s) = (epsilon + t - s)^{-alpha}
    
    Power-law decay kernel. Impact decays more slowly than exponential.
    Common in empirical market microstructure (alpha ~ 0.5).
    epsilon > 0 avoids singularity at t=s.
    
    Derivatives:
        K_t(t,s)  = -alpha * (epsilon + t - s)^{-alpha-1}
        K_st(t,s) = -alpha * (alpha+1) * (epsilon + t - s)^{-alpha-2}
    
    Args:
        alpha:   decay exponent (> 0)
        epsilon: regularization (> 0)
    
    Returns: (K, K_t, K_st)
    """
    def K(t, s):
        return (epsilon + t - s)**(-alpha)
    
    def K_t(t, s):
        return -alpha * (epsilon + t - s)**(-alpha - 1)
    
    def K_st(t, s):
        return -alpha * (alpha + 1) * (epsilon + t - s)**(-alpha - 2)
    
    return K, K_t, K_st


# ══════════════════════════════════════════════════════════════════════
# IMPACT SHAPE FUNCTIONS h_k(t, J)
# ══════════════════════════════════════════════════════════════════════

def make_h_linear(lam):
    """
    h(t, J) = lambda * J
    
    Linear impact. Simple and tractable.
    
    Derivatives:
        h_t  = 0
        h_J  = lambda
        h_JJ = 0
    
    Args:
        lam: impact intensity
    
    Returns: (h, h_t, h_J, h_JJ)
    """
    def h(t, J):
        return lam * J
    
    def h_t(t, J):
        return 0.0
    
    def h_J(t, J):
        return lam
    
    def h_JJ(t, J):
        return 0.0
    
    return h, h_t, h_J, h_JJ


def make_h_sqrt(lam):
    """
    h(t, J) = lambda * sign(J) * sqrt(|J|)
    
    Square-root impact. Concave in |J|, consistent with the empirical
    finding that impact is concave in order size.
    
    Derivatives:
        h_t  = 0
        h_J  = lambda / (2 * sqrt(|J|))  (with regularization)
        h_JJ = -lambda * sign(J) / (4 * |J|^{3/2})
    
    Args:
        lam: impact intensity
    
    Returns: (h, h_t, h_J, h_JJ)
    """
    eps = 1e-10  # regularization to avoid division by zero
    
    def h(t, J):
        return lam * np.sign(J) * np.sqrt(np.abs(J) + eps)
    
    def h_t(t, J):
        return 0.0
    
    def h_J(t, J):
        return lam / (2.0 * np.sqrt(np.abs(J) + eps))
    
    def h_JJ(t, J):
        return -lam * np.sign(J) / (4.0 * (np.abs(J) + eps)**1.5)
    
    return h, h_t, h_J, h_JJ


# ══════════════════════════════════════════════════════════════════════
# INITIAL IMPACT TRAJECTORIES J0_k(t)
# ══════════════════════════════════════════════════════════════════════

def make_J0_zero():
    """
    J0(t) = 0  (no pre-existing impact)
    
    Returns: (J0, J0_t)
    """
    def J0(t):
        return 0.0
    
    def J0_t(t):
        return 0.0
    
    return J0, J0_t


def make_J0_decaying(J_init, decay_rate):
    """
    J0(t) = J_init * exp(-decay_rate * t)
    
    Pre-existing impact that decays exponentially.
    Models the residual impact from trading activity before t=0.
    
    Derivatives:
        J0_t(t) = -decay_rate * J_init * exp(-decay_rate * t)
    
    Args:
        J_init:     initial impact level at t=0
        decay_rate: exponential decay rate
    
    Returns: (J0, J0_t)
    """
    def J0(t):
        return J_init * np.exp(-decay_rate * t)
    
    def J0_t(t):
        return -decay_rate * J_init * np.exp(-decay_rate * t)
    
    return J0, J0_t


# ══════════════════════════════════════════════════════════════════════
# HELPER: Build full parameter objects from library choices
# ══════════════════════════════════════════════════════════════════════

def build_impact_params(d, kernel_tuple, shape_tuple, j0_tuple):
    """
    Build ImpactModelParams from library tuples.
    
    Args:
        d:             number of stocks
        kernel_tuple:  (K, K_t, K_st) from make_K_*
        shape_tuple:   (h, h_t, h_J, h_JJ) from make_h_*
        j0_tuple:      (J0, J0_t) from make_J0_*
    
    Returns:
        ImpactModelParams
    """
    from main_classes.model import ImpactModelParams
    
    K, K_t, K_st = kernel_tuple
    h, h_t, h_J, h_JJ = shape_tuple
    J0, J0_t = j0_tuple
    
    return ImpactModelParams(
        d=d,
        K=[K] * d,
        K_t=[K_t] * d,
        K_st=[K_st] * d,
        h=[h] * d,
        h_t=[h_t] * d,
        h_J=[h_J] * d,
        h_JJ=[h_JJ] * d,
        J0=[J0] * d,
        J0_t=[J0_t] * d,
    )


def build_model_params(d, G_tuple, kernel_tuple, shape_tuple, j0_tuple, w0):
    """
    Build ModelParams from library tuples.
    
    Args:
        d:             number of stocks
        G_tuple:       (G, G_t, G_tx, G_x, G_xx, G_xxx) from make_G_*
        kernel_tuple:  (K, K_t, K_st) from make_K_*
        shape_tuple:   (h, h_t, h_J, h_JJ) from make_h_*
        j0_tuple:      (J0, J0_t) from make_J0_*
        w0:            initial wealth
    
    Returns:
        ModelParams
    """
    from main_classes.model import ModelParams
    
    G, G_t, G_tx, G_x, G_xx, G_xxx = G_tuple
    impact = build_impact_params(d, kernel_tuple, shape_tuple, j0_tuple)
    
    return ModelParams(
        impact=impact,
        G=G, G_t=G_t, G_tx=G_tx, G_x=G_x, G_xx=G_xx, G_xxx=G_xxx,
        w0=w0,
    )