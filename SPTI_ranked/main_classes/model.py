import numpy as np
from dataclasses import dataclass
from typing import List, Callable

@dataclass
class ImpactModelParams:
    """
    Impact model parameters. All function fields are lists of length d
    (one callable per rank k=0,...,d-1).
    
    K[k](t, s)       — propagator kernel for rank k
    K_t[k](t, s)     — ∂K_k/∂t
    h[k](t, J)       — impact shape function for rank k
    h_t[k](t, J)     — ∂h_k/∂t
    h_J[k](t, J)     — ∂h_k/∂J  (scalar gradient)
    h_JJ[k](t, J)    — ∂²h_k/∂J² (scalar second derivative)
    J0[k](t)         — initial impact state for rank k
    """
    d: int
    K: List[Callable]       # K[k](t, s) -> float
    K_t: List[Callable]     # K_t[k](t, s) -> float
    K_st: List[Callable]    # K_st[k](t, s) -> float
    h: List[Callable]       # h[k](t, J) -> float
    h_t: List[Callable]     # h_t[k](t, J) -> float
    h_J: List[Callable]     # h_J[k](t, J) -> float
    h_JJ: List[Callable]    # h_JJ[k](t, J) -> float
    J0: List[Callable]      # J0[k](t) -> float
    J0_t: List[Callable]    # J0_t[k](t) -> float


@dataclass
class ModelParams:
    """
    Full model parameters combining impact model with the function G
    and its derivatives.
    
    G(t, x)        — where x is a d-vector
    G_t(t, x)      — ∂G/∂t
    G_x(t, x)      — gradient ∇_x G, returns d-vector
    G_xx(t, x)     — Hessian ∇²_x G, returns (d, d) matrix
    G_xxx(t, x)    — third derivative tensor ∇³_x G, returns (d, d, d) tensor
    w0             — initial wealth (scalar)
    """
    impact: ImpactModelParams
    G: Callable             # G(t, x) -> float
    G_t: Callable           # G_t(t, x) -> float
    G_tx: Callable          # G_tx(t, x) -> np.ndarray (d,)
    G_x: Callable           # G_x(t, x) -> np.ndarray (d,)
    G_xx: Callable          # G_xx(t, x) -> np.ndarray (d, d)
    G_xxx: Callable         # G_xxx(t, x) -> np.ndarray (d, d, d)
    w0: float               # initial wealth
