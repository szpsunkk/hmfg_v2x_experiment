"""
Error Decomposition - Section IV-C.

Theorem 1 (Eq. 14):
    ε_{N,K} ≤ C_1 · K^{-β} + C_2 · (K/N)^α + C_3 · δ_{N,K}^{1/2}

where:
    - C_1 K^{-β}: type discretization error
    - C_2 (K/N)^α: per-class sampling error  
    - α = 1/2 for 1D, β = 1 for Lipschitz (Corollary 1)
"""

import numpy as np
from typing import Tuple, List, Optional
from config import HMFGConfig
from utils import (wasserstein_2_1d, generate_initial_distribution,
                   generate_empirical_samples, wasserstein_2_empirical)


class ErrorDecomposition:
    """
    Implements the ε-Nash error decomposition from Theorem 1.
    
    Key insight (Remark 5):
    - C_1 K^{-β} decreases with K (finer type bins)
    - C_2 (K/N)^α increases with K (fewer vehicles per class)
    → finite optimal K*(N)
    """
    
    def __init__(self, config: HMFGConfig):
        self.config = config
        self.alpha = config.alpha   # α = 1/2 for 1D (Lemma 2)
        self.beta = config.beta     # β = 1 for Lipschitz (Assumption 1)
        
        # Estimate constants (Table I)
        self._estimate_constants()
    
    def _estimate_constants(self):
        """
        Estimate C_1, C_2, C_3 from Theorem 1.
        
        From Table I (Remark 6):
        - C_1 depends on L_b, T, [b_1]_β, β (independent of N, K)
        - C_2 depends on Q_max (independent of N, K, T)
        - C_3 depends on L, T (independent of N, K)
        """
        T = self.config.v2x.T
        Q_max = self.config.v2x.Q_max
        
        # L_b: Lipschitz constant of b_1
        L_b = 2.0 / Q_max  # From b_1(q) = 2(1 - q/Q_max)
        
        # [b_1]_β: Hölder seminorm of b_1 in θ
        holder_seminorm = 2.0  # Since b_1 is independent of θ in our model
        
        # C_1: discretization constant
        self.C_1 = L_b * T * holder_seminorm * np.exp(L_b * T)
        
        # C_2: sampling constant (from Lemma 2)
        self.C_2 = Q_max / 2.0  # C_2^{emp} depends on Q_max
        
        # C_3: initial mismatch constant
        self.C_3 = np.sqrt(2.0 * L_b * T)
    
    def discretization_error(self, K: int) -> float:
        """
        Type discretization error: C_1 · K^{-β}
        
        From Step 1 of Theorem 1 proof (Eq. 43):
        |b(θ,·) - b(θ_k,·)| ≤ (1/(2K))^β · [b_1]_β
        """
        if K <= 0:
            return np.inf
        return self.C_1 * K ** (-self.beta)
    
    def sampling_error(self, K: int, N: int) -> float:
        """
        Per-class sampling error: C_2 · (K/N)^α
        
        From Step 2 of Theorem 1 proof (Eq. 44):
        E[W_2(ρ̂_n^(k), ρ^(k))] ≤ C_2^{emp} · (K/N)^{1/2}
        """
        if N <= 0:
            return np.inf
        return self.C_2 * (K / N) ** self.alpha
    
    def total_error(self, K: int, N: int, 
                     delta_NK: float = 0.0) -> float:
        """
        Total ε-Nash error from Theorem 1 (Eq. 14):
        ε_{N,K} ≤ C_1 K^{-β} + C_2 (K/N)^α + C_3 δ_{N,K}^{1/2}
        """
        return (self.discretization_error(K) + 
                self.sampling_error(K, N) + 
                self.C_3 * np.sqrt(delta_NK))
    
    def reduced_error(self, K: float, N: int) -> float:
        """
        Reduced error E(N, K) from Eq. (15):
        E(N, K) = C_1 K^{-β} + C_2 (K/N)^α
        
        Used for optimal K* computation (δ_{N,K} negligible).
        """
        if K <= 0:
            return np.inf
        return self.C_1 * K ** (-self.beta) + self.C_2 * (K / N) ** self.alpha
    
    def reduced_error_unbalanced(self, K: float, N: int, 
                                   lambda_min: float) -> float:
        """
        Unbalanced reduced error from Corollary 3 (Eq. 22):
        E_unbal(N, K) = C_1 K^{-β} + C_2 (K/(λ_min N))^α
        """
        if K <= 0:
            return np.inf
        return self.C_1 * K ** (-self.beta) + self.C_2 * (K / (lambda_min * N)) ** self.alpha
    
    def qiao_bound_term(self, K: int, N: int) -> float:
        """
        The bound term from Qiao [8] (Eq. 1):
        1/(K · n_{N,K}^3) with n_{N,K} ≈ N/K for balanced
        = K^2/N^3
        
        For comparison with our bound (Remark 3, Eq. 12-13).
        """
        n_NK = N / K if K > 0 else 1
        return 1.0 / (K * n_NK ** 3) if K > 0 and n_NK > 0 else np.inf


class EmpiricalRateVerifier:
    """
    Verify empirical Wasserstein rates from Lemma 2.
    
    E[W_2(μ_n, μ)] ≤ C_2^{emp} · n^{-1/2}  (for d=1, compact support)
    """
    
    def __init__(self, Q_max: float = 10.0, N_q: int = 100):
        self.Q_max = Q_max
        self.q_grid = np.linspace(0, Q_max, N_q)
    
    def verify_rate(self, n_values: List[int], 
                     n_trials: int = 100,
                     theta: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Empirically verify that E[W_2(μ_n, μ)] ~ n^{-1/2}.
        
        Parameters:
            n_values: List of sample sizes to test
            n_trials: Number of Monte Carlo repetitions
            theta: Type parameter for the test distribution
        
        Returns:
            (n_values_array, mean_W2_errors)
        """
        # Generate true distribution
        rho_true = generate_initial_distribution(
            theta, self.q_grid, self.Q_max
        )
        
        mean_errors = []
        
        for n in n_values:
            errors = []
            for _ in range(n_trials):
                # Generate empirical samples
                samples = generate_empirical_samples(
                    rho_true, self.q_grid, n
                )
                
                # Compute empirical distribution on grid
                rho_empirical, _ = np.histogram(
                    samples, bins=len(self.q_grid), 
                    range=(0, self.Q_max), density=True
                )
                # Adjust for grid alignment
                if len(rho_empirical) != len(self.q_grid):
                    rho_empirical = np.interp(
                        self.q_grid, 
                        np.linspace(0, self.Q_max, len(rho_empirical)),
                        rho_empirical
                    )
                
                # Compute W_2 distance
                w2 = wasserstein_2_1d(rho_empirical, rho_true, self.q_grid)
                errors.append(w2)
            
            mean_errors.append(np.mean(errors))
        
        return np.array(n_values), np.array(mean_errors)
    
    def fit_rate_exponent(self, n_values: np.ndarray, 
                           errors: np.ndarray) -> Tuple[float, float]:
        """
        Fit the exponent: E[W_2] ≈ C · n^{-α}
        
        Returns:
            (alpha_hat, C_hat)
        """
        # Log-log regression
        log_n = np.log(n_values)
        log_err = np.log(errors + 1e-15)
        
        # Linear fit: log(err) = log(C) - α * log(n)
        coeffs = np.polyfit(log_n, log_err, 1)
        alpha_hat = -coeffs[0]
        C_hat = np.exp(coeffs[1])
        
        return alpha_hat, C_hat
