"""
Optimal Heterogeneity Granularity - Section V.

Theorem 2 (Eq. 16):
    K*(N) = (βC_1/(αC_2))^{1/(α+β)} · N^{α/(α+β)}

Corollary 1 (Eq. 18): For 1D with (α,β) = (1/2, 1):
    K*(N) = Θ(N^{1/3})
"""

import numpy as np
from typing import Tuple, List, Optional
from scipy.optimize import minimize_scalar
from config import HMFGConfig
from error_decomposition import ErrorDecomposition


class OptimalGranularity:
    """
    Compute optimal type granularity K*(N) from Theorem 2.
    
    The reduced error E(N, K) = C_1 K^{-β} + C_2 (K/N)^α
    has a unique global minimizer at K*(N) = Θ(N^γ), γ = α/(α+β).
    """
    
    def __init__(self, config: HMFGConfig):
        self.config = config
        self.error_decomp = ErrorDecomposition(config)
        self.alpha = config.alpha
        self.beta = config.beta
        self.C_1 = self.error_decomp.C_1
        self.C_2 = self.error_decomp.C_2
        self.gamma = self.alpha / (self.alpha + self.beta)
    
    def K_star_continuous(self, N: int) -> float:
        """
        Analytical K*(N) from Theorem 2, Eq. (16):
        K*(N) = (βC_1/(αC_2))^{1/(α+β)} · N^{α/(α+β)}
        """
        prefactor = (self.beta * self.C_1 / (self.alpha * self.C_2))
        K_star = prefactor ** (1.0 / (self.alpha + self.beta)) * N ** self.gamma
        return K_star
    
    def K_star_integer(self, N: int) -> int:
        """
        Rounded K* from Corollary 2 (Eq. 20):
        K̂ = ⌊K*(N) + 0.5⌋
        """
        K_star = self.K_star_continuous(N)
        return max(1, round(K_star))
    
    def K_star_unbalanced(self, N: int, lambda_min: float) -> float:
        """
        Optimal K* for unbalanced fleets from Corollary 3 (Eq. 23):
        K*(N, λ_min) = (βC_1/(αC_2))^{1/(α+β)} · (λ_min N)^{α/(α+β)}
        """
        prefactor = (self.beta * self.C_1 / (self.alpha * self.C_2))
        K_star = prefactor ** (1.0 / (self.alpha + self.beta)) * \
                 (lambda_min * N) ** self.gamma
        return K_star
    
    def K_star_heterogeneity_adjusted(self, N: int, 
                                        H_inf: float,
                                        C_1_bar: float = None) -> float:
        """
        Heterogeneity-adjusted K* from Proposition 1 (Eq. 19):
        K*(N; H_∞) = (β C̄_1 H_∞ / (α C_2))^{1/(α+β)} · N^{α/(α+β)}
        """
        if C_1_bar is None:
            C_1_bar = self.C_1  # Default
        
        prefactor = (self.beta * C_1_bar * H_inf / (self.alpha * self.C_2))
        K_star = prefactor ** (1.0 / (self.alpha + self.beta)) * N ** self.gamma
        return max(K_star, 0)
    
    def minimum_error(self, N: int) -> float:
        """
        Minimum achievable error from Theorem 2, Part 3 (Eq. 17):
        E(N, K*(N)) = Θ(N^{-αβ/(α+β)})
        """
        K_star = self.K_star_continuous(N)
        return self.error_decomp.reduced_error(K_star, N)
    
    def minimum_error_scaling_exponent(self) -> float:
        """
        Scaling exponent of minimum error: -αβ/(α+β)
        """
        return -self.alpha * self.beta / (self.alpha + self.beta)
    
    def verify_uniqueness(self, N: int, K_range: np.ndarray = None) -> dict:
        """
        Verify the uniqueness of K* by computing the derivative
        ∂E/∂K and checking it crosses zero exactly once.
        
        From proof of Theorem 2 (Eq. 48):
        ∂E/∂K = -βC_1 K^{-β-1} + αC_2/N^α · K^{α-1}
        """
        if K_range is None:
            K_range = np.linspace(0.5, max(N/2, 10), 1000)
        
        # Compute derivative h(K)
        def h(K):
            return (-self.beta * self.C_1 * K ** (-self.beta - 1) + 
                    self.alpha * self.C_2 / N ** self.alpha * K ** (self.alpha - 1))
        
        # Second derivative h'(K) at K*
        def h_prime(K):
            return (self.beta * (self.beta + 1) * self.C_1 * K ** (-self.beta - 2) +
                    self.alpha * (self.alpha - 1) * self.C_2 * N ** (-self.alpha) * K ** (self.alpha - 2))
        
        K_star = self.K_star_continuous(N)
        
        h_values = np.array([h(K) for K in K_range])
        h_prime_at_star = h_prime(K_star)
        
        # Count zero crossings
        sign_changes = np.sum(np.diff(np.sign(h_values)) != 0)
        
        return {
            'K_star': K_star,
            'K_range': K_range,
            'h_values': h_values,
            'h_prime_at_Kstar': h_prime_at_star,
            'h_prime_positive': h_prime_at_star > 0,  # Should be True
            'num_zero_crossings': sign_changes,
            'unique_minimum': sign_changes == 1
        }
    
    def compute_error_landscape(self, N: int, 
                                  K_values: np.ndarray = None) -> dict:
        """
        Compute the full error landscape E(N, K) and its components.
        """
        if K_values is None:
            K_max = min(N, 50)
            K_values = np.linspace(0.5, K_max, 500)
        
        disc_errors = np.array([self.error_decomp.discretization_error(K) 
                                 for K in K_values])
        samp_errors = np.array([self.error_decomp.sampling_error(K, N) 
                                 for K in K_values])
        total_errors = disc_errors + samp_errors
        
        K_star = self.K_star_continuous(N)
        E_star = self.error_decomp.reduced_error(K_star, N)
        
        return {
            'K_values': K_values,
            'discretization_error': disc_errors,
            'sampling_error': samp_errors,
            'total_error': total_errors,
            'K_star': K_star,
            'E_star': E_star
        }
    
    def scaling_law_verification(self, 
                                   N_values: List[int]) -> dict:
        """
        Verify K*(N) = Θ(N^γ) scaling law (Corollary 1).
        
        For (α, β) = (1/2, 1), expects γ = 1/3.
        """
        K_stars = []
        E_stars = []
        
        for N in N_values:
            K_s = self.K_star_continuous(N)
            E_s = self.minimum_error(N)
            K_stars.append(K_s)
            E_stars.append(E_s)
        
        K_stars = np.array(K_stars)
        E_stars = np.array(E_stars)
        N_arr = np.array(N_values, dtype=float)
        
        # Fit γ from log(K*) vs log(N)
        log_N = np.log(N_arr)
        log_K = np.log(K_stars)
        coeffs_K = np.polyfit(log_N, log_K, 1)
        gamma_fitted = coeffs_K[0]
        
        # Fit error decay exponent
        log_E = np.log(E_stars)
        coeffs_E = np.polyfit(log_N, log_E, 1)
        error_exponent_fitted = coeffs_E[0]
        
        return {
            'N_values': N_arr,
            'K_stars': K_stars,
            'E_stars': E_stars,
            'gamma_theoretical': self.gamma,
            'gamma_fitted': gamma_fitted,
            'error_exponent_theoretical': self.minimum_error_scaling_exponent(),
            'error_exponent_fitted': error_exponent_fitted
        }
