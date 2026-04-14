"""
Configuration for Heterogeneous Mean Field Game V2X Experiments.
Based on the system model in Section III of the paper.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class V2XConfig:
    """V2X network configuration following Section III-A."""
    
    # State space: queue length q_i(t) ∈ [0, Q_max]
    Q_max: float = 10.0          # Maximum queue length
    
    # Discretization parameters
    N_q: int = 100               # Number of spatial grid points
    N_t: int = 200               # Number of time steps
    T: float = 1.0               # Time horizon
    
    # Communication parameters (Eq. 4)
    B: float = 10e6              # Bandwidth (Hz)
    sigma_c_sq: float = 1e-10    # Noise variance
    p_max: float = 1.0           # Maximum transmission power (baselines [4][5])
    
    # Channel parameters (baselines / Kang-style models)
    g_mean: float = 1e-4         # Mean channel gain
    alpha_path: float = 3.5      # Path loss exponent (optional extensions)
    
    # MEC pricing parameters (Eq. 5)
    kappa: float = 0.1           # Base price
    varrho: float = 0.01         # Price sensitivity
    
    @property
    def dq(self) -> float:
        return self.Q_max / (self.N_q - 1)
    
    @property
    def dt(self) -> float:
        return self.T / self.N_t
    
    @property
    def q_grid(self) -> np.ndarray:
        return np.linspace(0, self.Q_max, self.N_q)
    
    @property
    def t_grid(self) -> np.ndarray:
        return np.linspace(0, self.T, self.N_t + 1)


@dataclass
class TypeConfig:
    """Configuration for a single vehicle type k.
    
    Corresponds to the type-dependent parameters in Section III:
    - β_1^(k), β_2^(k): cost weights (Eq. 5)
    - D^(k): data generation rate
    - σ^(k): diffusion coefficient (Eq. 3)
    - C^(k): terminal penalty
    - θ_k: type parameter (Assumption 1, Eq. 10)
    """
    beta_1: float        # Energy weight β_1^(k)
    beta_2: float        # Computation weight β_2^(k)
    D: float             # Data generation rate D^(k)
    sigma: float         # Diffusion coefficient σ^(k)
    C_terminal: float    # Terminal penalty C^(k)
    theta: float         # Type parameter θ_k ∈ [0,1]
    label: str = ""      # Description (e.g., "passenger car")
    
    
@dataclass 
class HMFGConfig:
    """Full HMFG experiment configuration."""
    
    v2x: V2XConfig = field(default_factory=V2XConfig)
    
    # Fleet parameters
    N_vehicles: int = 1000       # Total number of vehicles N
    K_types: int = 3             # Number of types K
    
    # Type proportions λ_k = N_k/N
    lambda_k: Optional[List[float]] = None  # If None, balanced
    
    # Type configurations (generated if not provided)
    types: Optional[List[TypeConfig]] = None
    
    # PDHG solver parameters
    epsilon_tol: float = 1e-5    # Convergence tolerance
    K_max_iter: int = 5000       # Maximum iterations
    epsilon_step: float = 0.01   # Step size safety margin ε in Eq. 34
    
    # Error decomposition parameters (Theorem 1)
    alpha: float = 0.5           # Empirical Wasserstein rate (1D: α=1/2)
    beta: float = 1.0            # Hölder regularity exponent (Lipschitz: β=1)
    
    def __post_init__(self):
        if self.lambda_k is None:
            # Balanced partition
            self.lambda_k = [1.0 / self.K_types] * self.K_types
        
        if self.types is None:
            self.types = self._generate_default_types()
    
    def _generate_default_types(self) -> List[TypeConfig]:
        """Generate K vehicle types with linearly spaced θ_k ∈ [0,1].
        
        Following Assumption 1: θ_1=0 < θ_2 < ... < θ_K=1.
        Type parameters interpolate between:
        - Type 1 (θ=0): Passenger car (low data rate, low energy)
        - Type K (θ=1): Autonomous vehicle (high data rate, high energy)
        """
        K = self.K_types
        types = []
        
        for k in range(K):
            if K == 1:
                theta_k = 0.5
            else:
                theta_k = k / (K - 1)  # θ_k ∈ [0, 1]
            
            # Linearly interpolate parameters based on θ_k
            # Passenger car baseline -> AV maximum
            beta_1 = 0.5 + 1.5 * theta_k      # Energy weight: [0.5, 2.0]
            beta_2 = 0.3 + 0.7 * theta_k      # Computation weight: [0.3, 1.0]
            D = 1.0 + 4.0 * theta_k           # Data rate: [1.0, 5.0]
            sigma = 0.1 + 0.3 * theta_k       # Diffusion: [0.1, 0.4]
            C_terminal = 1.0 + 2.0 * theta_k  # Terminal penalty: [1.0, 3.0]
            
            labels = {0: "Passenger Car", K-1: "Autonomous Vehicle"}
            label = labels.get(k, f"Type-{k+1}")
            if K >= 3 and k == K // 2:
                label = "Freight Truck"
            
            types.append(TypeConfig(
                beta_1=beta_1, beta_2=beta_2, D=D,
                sigma=sigma, C_terminal=C_terminal,
                theta=theta_k, label=label
            ))
        
        return types
    
    @property
    def N_k(self) -> List[int]:
        """Number of vehicles in each class."""
        counts = [int(lam * self.N_vehicles) for lam in self.lambda_k]
        # Adjust rounding to ensure sum = N
        diff = self.N_vehicles - sum(counts)
        for i in range(abs(diff)):
            counts[i % self.K_types] += np.sign(diff)
        return counts
    
    @property
    def lambda_min(self) -> float:
        return min(self.lambda_k)
    
    @property
    def thetas(self) -> np.ndarray:
        return np.array([t.theta for t in self.types])


@dataclass
class ExperimentConfig:
    r"""Unified config for baseline algorithms (improve.md) and cross-method runs.

    References: Kang et al. (G-prox PDHG), Wang et al. (SMFG),
    Zhang et al. (HMF-MARL), Xu et al. (MTMF-MARL).
    """
    v2x: V2XConfig = field(default_factory=V2XConfig)
    
    N_vehicles: int = 1000
    K_types: int = 3
    lambda_k: Optional[List[float]] = None
    types: Optional[List[TypeConfig]] = None
    
    # Iterative / PDHG-style solvers
    max_iter: int = 3000
    tol: float = 1e-5
    
    # Stackelberg MFG (Wang et al.) inner/outer loop counts
    smfg_outer_iter: int = 50
    smfg_follower_iter: int = 500
    smfg_leader_iter: int = 200
    
    # Cost coefficients (Kang et al.\ Table II style)
    c1: float = 1e-6
    c2: float = 0.01e-18
    c3: float = 500.0
    k_cpu: float = 1e-18
    f_cpu: float = 3.0e9
    
    # MARL hyperparameters (Zhang / Xu style)
    lr: float = 0.001
    gamma_discount: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.005
    batch_size: int = 256
    buffer_size: int = 10000
    hidden_dim: int = 128
    n_episodes: int = 2000
    n_steps: int = 100
    target_update_freq: int = 2000
    
    def __post_init__(self):
        if self.lambda_k is None:
            self.lambda_k = [1.0 / self.K_types] * self.K_types
        if self.types is None:
            self.types = self._generate_types()
    
    def _generate_types(self) -> List[TypeConfig]:
        K = self.K_types
        types = []
        for k in range(K):
            theta_k = k / (K - 1) if K > 1 else 0.5
            beta_1 = 0.5 + 1.5 * theta_k
            beta_2 = 0.3 + 0.7 * theta_k
            D = 1.0 + 4.0 * theta_k
            sigma = 0.1 + 0.3 * theta_k
            C_terminal = 1.0 + 2.0 * theta_k
            labels = {0: "Passenger Car", K - 1: "Autonomous Vehicle"}
            label = labels.get(k, f"Type-{k+1}")
            if K >= 3 and k == K // 2:
                label = "Freight Truck"
            types.append(TypeConfig(
                beta_1=beta_1, beta_2=beta_2, D=D,
                sigma=sigma, C_terminal=C_terminal,
                theta=theta_k, label=label
            ))
        return types
    
    @property
    def N_k(self) -> List[int]:
        counts = [int(lam * self.N_vehicles) for lam in self.lambda_k]
        diff = self.N_vehicles - sum(counts)
        for i in range(abs(diff)):
            counts[i % self.K_types] += int(np.sign(diff))
        return counts
    
    @property
    def thetas(self) -> np.ndarray:
        return np.array([t.theta for t in self.types])


def get_experiment_configs() -> dict:
    """Return configurations for all experiments described in Section VII."""
    
    configs = {}
    
    # Experiment 1: Vary N with K ≈ K*(N) vs fixed K
    configs['vary_N'] = {
        'N_values': [50, 100, 200, 500, 1000, 2000, 5000, 10000],
        'K_fixed_values': [1, 2, 3, 5],
        'base_config': HMFGConfig()
    }
    
    # Experiment 2: Vary K for fixed N to verify error decomposition
    configs['vary_K'] = {
        'N_fixed': 1000,
        'K_values': list(range(1, 21)),
        'base_config': HMFGConfig(N_vehicles=1000)
    }
    
    # Experiment 3: Vary heterogeneity level
    configs['vary_heterogeneity'] = {
        'N_fixed': 1000,
        'K_fixed': 5,
        'het_scales': [0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0],
        'base_config': HMFGConfig(N_vehicles=1000, K_types=5)
    }
    
    # Experiment 4: Unbalanced fleets
    configs['unbalanced'] = {
        'N_fixed': 1000,
        'fleet_compositions': [
            [1/3, 1/3, 1/3],        # Balanced
            [0.7, 0.2, 0.1],        # Skewed (cars/trucks/AVs)
            [0.5, 0.3, 0.2],        # Moderate skew
            [0.9, 0.05, 0.05],      # Highly skewed
        ],
        'base_config': HMFGConfig(N_vehicles=1000, K_types=3)
    }
    
    # Experiment 5: PDHG convergence comparison
    configs['pdhg_convergence'] = {
        'N_fixed': 1000,
        'K_values': [1, 3, 5, 10],
        'base_config': HMFGConfig(N_vehicles=1000)
    }
    
    return configs
