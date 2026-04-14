"""
Heterogeneity Measure H_K(ρ) - Section IV-A.

Definition 1 (Eq. 8):
    H_K(ρ_0) = (1/(K(K-1))) * Σ_{k≠k'} W_2(ρ_0^(k), ρ_0^(k'))

Lemma 1 (Eq. 11):
    H_K(ρ_0) ≤ L_b * T * Var(θ)^{1/2} + H_K^{(0)}
"""

import numpy as np
from typing import List, Tuple, Optional

from config import HMFGConfig, TypeConfig
from utils import (wasserstein_2_1d, compute_pairwise_w2, 
                   generate_initial_distribution)


class HeterogeneityMeasure:
    """
    Computes and tracks the heterogeneity measure H_K(ρ).
    
    Key properties (Remark 2):
    - H_K(ρ_0) = 0 iff all K types have identical initial distributions
    - As K → ∞, H_K → H_∞ (continuum average, Eq. 9)
    """
    
    def __init__(self, config: HMFGConfig):
        self.config = config
        self.q_grid = config.v2x.q_grid
        self.K = config.K_types
        self.thetas = config.thetas
        
    def compute_H_K(self, distributions: List[np.ndarray]) -> float:
        """
        Compute H_K(ρ) = (1/(K(K-1))) Σ_{k≠k'} W_2(ρ^(k), ρ^(k'))
        
        Eq. (8), Definition 1.
        
        Parameters:
            distributions: List of K density arrays on q_grid
        
        Returns:
            H_K value (float)
        """
        K = len(distributions)
        
        if K <= 1:
            return 0.0
        
        W2_matrix = compute_pairwise_w2(distributions, self.q_grid)
        
        # Average over all pairs k ≠ k'
        total = 0.0
        count = 0
        for k in range(K):
            for k_prime in range(k + 1, K):
                total += W2_matrix[k, k_prime]
                count += 1
        
        # H_K = (1/(K(K-1))) * Σ_{k≠k'} W_2 = (2/(K(K-1))) * Σ_{k<k'} W_2
        # since we count each unordered pair once but the formula counts ordered pairs
        H_K = total / count  # = (2 * total) / (K * (K-1))
        
        return H_K
    
    def compute_H_K_from_W2_matrix(self, W2_matrix: np.ndarray) -> float:
        """Compute H_K from precomputed pairwise W_2 matrix."""
        K = W2_matrix.shape[0]
        if K <= 1:
            return 0.0
        
        # Sum upper triangle (k < k')
        upper_sum = np.sum(np.triu(W2_matrix, k=1))
        H_K = 2.0 * upper_sum / (K * (K - 1))
        
        return H_K
    
    def compute_variance_theta(self) -> float:
        """
        Compute Var(θ) = (1/K) Σ_k (θ_k - θ̄)^2
        
        Used in Lemma 1, Eq. (11).
        """
        theta_bar = np.mean(self.thetas)
        var_theta = np.mean((self.thetas - theta_bar) ** 2)
        return var_theta
    
    def lemma1_bound(self, L_b: float, T: float, 
                      H_K_0: float) -> float:
        """
        Compute the upper bound from Lemma 1 (Eq. 11):
        H_K(ρ_0) ≤ L_b * T * Var(θ)^{1/2} + H_K^{(0)}
        
        Parameters:
            L_b: Lipschitz constant of b_1
            T: Time horizon
            H_K_0: Initial heterogeneity H_K^{(0)}
        
        Returns:
            Upper bound on H_K
        """
        var_theta = self.compute_variance_theta()
        bound = L_b * T * np.sqrt(var_theta) + H_K_0
        return bound
    
    def time_evolved_bound(self, L_b: float, T: float, 
                            H_K_0: float) -> float:
        """
        Time-evolved bound from Remark 11 (Eq. 25):
        H_K(ρ_t) ≤ e^{L_b T} [H_K^{(0)} + L_b T * Var(θ)^{1/2} * √2]
        """
        var_theta = self.compute_variance_theta()
        bound = np.exp(L_b * T) * (H_K_0 + L_b * T * np.sqrt(var_theta) * np.sqrt(2))
        return bound
    
    def compute_H_infinity(self, n_samples: int = 1000, 
                            het_scale: float = 1.0) -> float:
        """
        Approximate H_∞(ρ_0) from Remark 2, Eq. (9):
        H_∞ = ∫∫ W_2(ρ_0^α, ρ_0^β) dα dβ
        
        Uses Monte Carlo integration over the type space [0,1].
        """
        thetas_continuous = np.random.uniform(0, 1, n_samples)
        
        # Generate distributions for sampled θ values
        dists = []
        for theta in thetas_continuous:
            rho = generate_initial_distribution(theta, self.q_grid, 
                                                 self.config.v2x.Q_max, 
                                                 het_scale)
            dists.append(rho)
        
        # Compute average pairwise W_2
        n_pairs = min(5000, n_samples * (n_samples - 1) // 2)
        total_w2 = 0.0
        
        for _ in range(n_pairs):
            i, j = np.random.choice(n_samples, 2, replace=False)
            total_w2 += wasserstein_2_1d(dists[i], dists[j], self.q_grid)
        
        H_inf = total_w2 / n_pairs
        return H_inf


def generate_type_distributions(config: HMFGConfig, 
                                 het_scale: float = 1.0) -> List[np.ndarray]:
    """
    Generate initial distributions {ρ_0^(k)}_{k=1}^K for all types.
    
    Parameters:
        config: HMFG configuration
        het_scale: Scale factor for heterogeneity
    
    Returns:
        List of K density arrays
    """
    distributions = []
    q_grid = config.v2x.q_grid
    Q_max = config.v2x.Q_max
    
    for type_config in config.types:
        rho_0 = generate_initial_distribution(
            type_config.theta, q_grid, Q_max, het_scale
        )
        distributions.append(rho_0)
    
    return distributions
