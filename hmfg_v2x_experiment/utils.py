"""
Utility functions for HMFG V2X experiments.
Includes Wasserstein distance computation and helper functions.
"""

import numpy as np
from scipy import stats
from typing import Tuple, List


def wasserstein_2_1d(rho1: np.ndarray, rho2: np.ndarray, 
                      q_grid: np.ndarray) -> float:
    """
    Compute W_2 distance between two 1D distributions on a grid.
    
    In 1D, W_2^2 = ∫_0^1 |F_1^{-1}(u) - F_2^{-1}(u)|^2 du
    (Appendix, Eq. 47)
    
    Parameters:
        rho1, rho2: Probability densities on q_grid (normalized)
        q_grid: Spatial discretization points
    
    Returns:
        W_2 distance (float)
    """
    dq = q_grid[1] - q_grid[0]
    
    # Normalize to ensure they are proper probability densities
    rho1_norm = np.maximum(rho1, 0)
    rho2_norm = np.maximum(rho2, 0)
    
    mass1 = np.sum(rho1_norm) * dq
    mass2 = np.sum(rho2_norm) * dq
    
    if mass1 < 1e-15 or mass2 < 1e-15:
        return 0.0
    
    rho1_norm = rho1_norm / mass1
    rho2_norm = rho2_norm / mass2
    
    # Compute CDFs
    cdf1 = np.cumsum(rho1_norm) * dq
    cdf2 = np.cumsum(rho2_norm) * dq
    
    # Normalize CDF endpoints to exactly 1
    cdf1 = cdf1 / cdf1[-1]
    cdf2 = cdf2 / cdf2[-1]
    
    # Compute quantile functions via interpolation
    # F^{-1}(u) for uniform u ∈ [0,1]
    N_u = len(q_grid)
    u_grid = np.linspace(0, 1, N_u)
    
    # Inverse CDF (quantile function)
    quantile1 = np.interp(u_grid, cdf1, q_grid)
    quantile2 = np.interp(u_grid, cdf2, q_grid)
    
    # W_2^2 = (1/N_u) * Σ |q_{(i)}^(k) - q_{(i)}^(k')|^2
    w2_sq = np.mean((quantile1 - quantile2) ** 2)
    
    return np.sqrt(max(w2_sq, 0))


def wasserstein_2_empirical(samples1: np.ndarray, 
                             samples2: np.ndarray) -> float:
    """
    Compute W_2 distance between two empirical distributions in 1D.
    Uses the sorting-based formula: W_2^2 = (1/n)Σ|x_{(i)} - y_{(i)}|^2.
    
    Parameters:
        samples1, samples2: 1D arrays of samples
    
    Returns:
        W_2 distance
    """
    s1 = np.sort(samples1)
    s2 = np.sort(samples2)
    
    # If different sizes, interpolate
    if len(s1) != len(s2):
        n = max(len(s1), len(s2))
        u = np.linspace(0, 1, n)
        q1 = np.interp(u, np.linspace(0, 1, len(s1)), s1)
        q2 = np.interp(u, np.linspace(0, 1, len(s2)), s2)
    else:
        q1, q2 = s1, s2
    
    return np.sqrt(np.mean((q1 - q2) ** 2))


def compute_pairwise_w2(distributions: List[np.ndarray], 
                         q_grid: np.ndarray) -> np.ndarray:
    """
    Compute pairwise W_2 distance matrix for K distributions.
    
    Complexity: O(K^2 * N_q * log(N_q)) as stated in Appendix.
    
    Parameters:
        distributions: List of K density arrays
        q_grid: Spatial grid
    
    Returns:
        K x K distance matrix
    """
    K = len(distributions)
    W2_matrix = np.zeros((K, K))
    
    for k in range(K):
        for k_prime in range(k + 1, K):
            w2 = wasserstein_2_1d(distributions[k], distributions[k_prime], q_grid)
            W2_matrix[k, k_prime] = w2
            W2_matrix[k_prime, k] = w2
    
    return W2_matrix


def generate_initial_distribution(theta_k: float, q_grid: np.ndarray, 
                                   Q_max: float, 
                                   het_scale: float = 1.0) -> np.ndarray:
    """
    Generate initial queue length distribution ρ_0^(k) for type k.
    
    The initial distribution depends on θ_k: types with higher θ 
    (e.g., autonomous vehicles) start with higher queue loads.
    
    Parameters:
        theta_k: Type parameter θ_k ∈ [0,1]
        q_grid: Spatial grid
        Q_max: Maximum queue length
        het_scale: Heterogeneity scaling factor
    
    Returns:
        Initial density ρ_0^(k) on q_grid (normalized)
    """
    # Mean queue length increases with θ_k
    mean_q = (1.0 + 3.0 * theta_k * het_scale) * Q_max / 10.0
    mean_q = np.clip(mean_q, 0.5, Q_max - 0.5)
    
    # Variance also increases slightly with θ_k
    std_q = (0.5 + 0.5 * theta_k * het_scale) * Q_max / 10.0
    std_q = max(std_q, 0.1)
    
    # Truncated Gaussian on [0, Q_max]
    rho = np.exp(-0.5 * ((q_grid - mean_q) / std_q) ** 2)
    
    # Normalize
    dq = q_grid[1] - q_grid[0]
    rho = rho / (np.sum(rho) * dq)
    
    return rho


def generate_empirical_samples(rho: np.ndarray, q_grid: np.ndarray, 
                                n_samples: int) -> np.ndarray:
    """
    Generate n_samples i.i.d. samples from density ρ on q_grid.
    
    Used in Lemma 2 (empirical Wasserstein rates).
    
    Parameters:
        rho: Probability density on q_grid
        q_grid: Spatial grid
        n_samples: Number of samples
    
    Returns:
        Array of samples
    """
    dq = q_grid[1] - q_grid[0]
    
    # Convert density to probability mass function
    pmf = np.maximum(rho, 0) * dq
    pmf = pmf / pmf.sum()
    
    # Sample grid indices
    indices = np.random.choice(len(q_grid), size=n_samples, p=pmf)
    
    # Add small jitter within each cell for continuous approximation
    samples = q_grid[indices] + np.random.uniform(-dq/2, dq/2, n_samples)
    
    # Clip to [0, Q_max]
    samples = np.clip(samples, q_grid[0], q_grid[-1])
    
    return samples


def solve_tridiagonal(a: np.ndarray, b: np.ndarray, c: np.ndarray,
                       d: np.ndarray) -> np.ndarray:
    """
    Solve tridiagonal system Ax = d using Thomas algorithm.
    a: lower diagonal, b: main diagonal, c: upper diagonal.
    """
    n = len(d)
    c_prime = np.zeros(n)
    d_prime = np.zeros(n)
    x = np.zeros(n)
    
    c_prime[0] = c[0] / b[0]
    d_prime[0] = d[0] / b[0]
    
    for i in range(1, n):
        m = a[i] / (b[i] - a[i] * c_prime[i-1])
        c_prime[i] = c[i] / (b[i] - a[i] * c_prime[i-1]) if i < n-1 else 0
        d_prime[i] = (d[i] - a[i] * d_prime[i-1]) / (b[i] - a[i] * c_prime[i-1])
    
    x[n-1] = d_prime[n-1]
    for i in range(n-2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i+1]
    
    return x


def compute_operator_norm_LA(N_q: int, N_t: int, Q_max: float, 
                              T: float) -> float:
    """
    Estimate the spectral norm L_A of the discretized FPK operator.
    
    L_A = ||A||_{op, ℓ^2} in Remark 12.
    The FPK operator in finite differences has norm bounded by
    discretization parameters but independent of N.
    """
    dq = Q_max / (N_q - 1)
    dt = T / N_t
    
    # The FPK operator discretization involves advection and diffusion
    # Spectral norm scales as max(1/dt, 1/dq, 1/dq^2)
    # Conservative estimate
    L_A = np.sqrt(1.0 / dt**2 + 2.0 / dq**2 + 1.0 / dq**4)
    
    return L_A
