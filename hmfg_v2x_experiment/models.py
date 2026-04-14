"""
V2X System Model and HMFG Formulation - Section III.

Implements:
- State dynamics (Eq. 3): dq_i = [-R_i + D_i^(k)] dt + σ^(k) dW_i
- Cost function (Eq. 5)
- HJB-FPK coupled system (Eq. 6-7)
- Parameterized drift model (Assumption 1, Eq. 10)
"""

import numpy as np
from typing import List, Tuple, Optional
from config import HMFGConfig, TypeConfig, V2XConfig


class V2XModel:
    """
    V2X communication model following Section III.
    
    State: q_i(t) ∈ [0, Q_max] (data queue length)
    Action: p_i(t) (transmission power)
    """
    
    def __init__(self, config: HMFGConfig):
        self.config = config
        self.v2x = config.v2x
        self.q_grid = config.v2x.q_grid
        self.t_grid = config.v2x.t_grid
        self.dq = config.v2x.dq
        self.dt = config.v2x.dt
        self.N_q = config.v2x.N_q
        self.N_t = config.v2x.N_t
        self.K = config.K_types
        
    def transmission_rate(self, p: np.ndarray, g: np.ndarray,
                           I_t: float) -> np.ndarray:
        """
        Transmission rate R_i(t) from Eq. (4):
        R_i = B * log2(1 + p_i * g_i / (σ_c^2 + I(t)))
        """
        sinr = p * g / (self.v2x.sigma_c_sq + I_t + 1e-15)
        R = self.v2x.B * np.log2(1.0 + sinr)
        return R
    
    def compute_interference(self, rho: List[np.ndarray],
                              power_policies: List[np.ndarray],
                              channel_gains: List[float],
                              t_idx: int) -> float:
        """
        Compute mean-field interference from Eq. (27):
        I^(k)(t) = Σ_{k'} N_{k'} ∫ p^(k')(q,t) |h^(k')(t)|^2 ρ^(k')(q,t) dq
        """
        I_total = 0.0
        for k_prime in range(self.K):
            N_k = self.config.N_k[k_prime]
            g_k = channel_gains[k_prime]
            p_k = power_policies[k_prime][:, t_idx] if power_policies[k_prime].ndim > 1 \
                  else power_policies[k_prime]
            rho_k = rho[k_prime][:, t_idx] if rho[k_prime].ndim > 1 \
                    else rho[k_prime]
            
            I_total += N_k * np.sum(p_k * g_k**2 * rho_k) * self.dq
        
        return I_total
    
    def computational_price(self, rho: List[np.ndarray],
                             power_policies: List[np.ndarray],
                             channel_gains: List[float],
                             t_idx: int) -> float:
        """
        Computational price Φ(t) from Eq. (5):
        Φ(t) = κ + ϱ ∫ R(q,t) ρ(q,t) dq
        """
        total_load = 0.0
        I_t = self.compute_interference(rho, power_policies, channel_gains, t_idx)
        
        for k in range(self.K):
            p_k = power_policies[k][:, t_idx] if power_policies[k].ndim > 1 \
                  else power_policies[k]
            rho_k = rho[k][:, t_idx] if rho[k].ndim > 1 else rho[k]
            g_k = channel_gains[k]
            
            R_k = self.transmission_rate(p_k, g_k, I_t)
            total_load += np.sum(R_k * rho_k) * self.dq
        
        Phi = self.v2x.kappa + self.v2x.varrho * total_load
        return Phi


class HMFGSystem:
    """
    Heterogeneous Mean Field Game system - Section III-D.
    
    Implements the coupled HJB-FPK system (Eq. 6-7):
    - HJB: -∂V^(k)/∂t + H^(k)(q, ρ, ∂V^(k)/∂q) = 0
    - FPK: ∂ρ^(k)/∂t + ∂/∂q(ρ^(k) · Γ^(k)) = (σ^(k))^2/2 · ∂²ρ^(k)/∂q²
    
    Parameterized drift (Eq. 10):
    b^(k)(q, ρ, a) = b_0(q, ρ, a) + θ_k · b_1(q, ρ, a)
    """
    
    def __init__(self, config: HMFGConfig):
        self.config = config
        self.model = V2XModel(config)
        self.K = config.K_types
        self.N_q = config.v2x.N_q
        self.N_t = config.v2x.N_t
        self.q_grid = config.v2x.q_grid
        self.t_grid = config.v2x.t_grid
        self.dq = config.v2x.dq
        self.dt = config.v2x.dt
        
        # Initialize mean field variables
        self.rho = [None] * self.K        # ρ^(k)(q, t)
        self.momentum = [None] * self.K   # m^(k)(q, t) 
        self.value = [None] * self.K      # V^(k)(q, t)
        self.dual = [None] * self.K       # φ^(k)(q, t)
        
    def initialize(self, rho_0: List[np.ndarray]):
        """
        Initialize the HMFG system.
        
        Parameters:
            rho_0: List of K initial densities ρ_0^(k)
        """
        for k in range(self.K):
            # ρ^(k)(q, t): density field
            self.rho[k] = np.zeros((self.N_q, self.N_t + 1))
            self.rho[k][:, 0] = rho_0[k]
            
            # m^(k)(q, t): momentum (ρ · v)
            self.momentum[k] = np.zeros((self.N_q, self.N_t + 1))
            
            # V^(k)(q, t): value function
            self.value[k] = np.zeros((self.N_q, self.N_t + 1))
            # Terminal condition V^(k)(q, T) = C^(k) * q^2
            C_k = self.config.types[k].C_terminal
            self.value[k][:, -1] = C_k * self.q_grid ** 2
            
            # φ^(k)(q, t): dual variable
            self.dual[k] = np.zeros((self.N_q, self.N_t + 1))
    
    def drift_b0(self, q: np.ndarray, rho_all: List[np.ndarray], 
                  t_idx: int) -> np.ndarray:
        """Base drift b_0(q, ρ, a) - common across types."""
        # Simple model: b_0 = -λ * q (mean reversion towards 0)
        lambda_revert = 0.5
        return -lambda_revert * q
    
    def drift_b1(self, q: np.ndarray, rho_all: List[np.ndarray],
                  t_idx: int) -> np.ndarray:
        """
        Type-varying drift b_1(q, ρ, a) - multiplied by θ_k.
        Eq. (10): b^(k) = b_0 + θ_k * b_1
        """
        # b_1 captures data generation heterogeneity
        # Higher θ_k → more data generation → drift towards higher q
        Q_max = self.config.v2x.Q_max
        return 2.0 * (1.0 - q / Q_max)  # Bounded, Lipschitz
    
    def compute_drift_k(self, k: int, q: np.ndarray, 
                         rho_all: List[np.ndarray],
                         t_idx: int) -> np.ndarray:
        """
        Compute full drift for type k:
        Γ^(k) = b_0(q, ρ) + θ_k * b_1(q, ρ) + D^(k)
        """
        theta_k = self.config.types[k].theta
        D_k = self.config.types[k].D
        
        b0 = self.drift_b0(q, rho_all, t_idx)
        b1 = self.drift_b1(q, rho_all, t_idx)
        
        # Mean-field coupling through aggregate density
        coupling = 0.0
        for k_prime in range(self.K):
            if rho_all[k_prime] is not None:
                rho_k_prime = rho_all[k_prime][:, t_idx] if rho_all[k_prime].ndim > 1 \
                              else rho_all[k_prime]
                coupling += self.config.N_k[k_prime] * np.sum(rho_k_prime) * self.dq
        
        # Normalize coupling
        coupling_factor = 0.1 * coupling / max(self.config.N_vehicles, 1)
        
        return b0 + theta_k * b1 + D_k * 0.1 - coupling_factor
    
    def solve_fpk_step(self, k: int, rho_current: np.ndarray,
                        drift: np.ndarray, t_idx: int) -> np.ndarray:
        """
        Solve one time step of FPK equation (Eq. 7) for type k:
        ∂ρ/∂t + ∂/∂q(ρ · Γ) = (σ^2/2) ∂²ρ/∂q²
        
        Using implicit Crank-Nicolson scheme.
        """
        sigma_k = self.config.types[k].sigma
        D_coeff = sigma_k**2 / 2.0
        
        N = self.N_q
        dq = self.dq
        dt = self.dt
        
        # Diffusion number
        r = D_coeff * dt / (dq ** 2)
        
        # Advection (upwind)
        rho_new = np.copy(rho_current)
        
        for i in range(1, N - 1):
            # Advection term: ∂/∂q(ρ · Γ) using upwind
            v = drift[i]
            if v > 0:
                adv = v * (rho_current[i] - rho_current[i-1]) / dq
            else:
                adv = v * (rho_current[i+1] - rho_current[i]) / dq
            
            # Diffusion term: D ∂²ρ/∂q²
            diff = D_coeff * (rho_current[i+1] - 2*rho_current[i] + rho_current[i-1]) / dq**2
            
            rho_new[i] = rho_current[i] + dt * (-adv + diff)
        
        # Boundary conditions (reflecting)
        rho_new[0] = max(rho_new[1], 0)
        rho_new[-1] = max(rho_new[-2], 0)
        
        # Ensure non-negativity and normalize
        rho_new = np.maximum(rho_new, 0)
        mass = np.sum(rho_new) * dq
        if mass > 1e-15:
            rho_new = rho_new / mass
        
        return rho_new
    
    def solve_hjb_step(self, k: int, V_next: np.ndarray,
                        rho_all: List[np.ndarray], 
                        t_idx: int) -> np.ndarray:
        """
        Solve one backward time step of HJB equation (Eq. 6) for type k:
        -∂V/∂t + H^(k)(q, ρ, ∂V/∂q) = 0
        """
        sigma_k = self.config.types[k].sigma
        beta_1_k = self.config.types[k].beta_1
        beta_2_k = self.config.types[k].beta_2
        D_coeff = sigma_k**2 / 2.0
        
        N = self.N_q
        dq = self.dq
        dt = self.dt
        
        V_current = np.copy(V_next)
        
        # Compute gradient ∂V/∂q
        dVdq = np.zeros(N)
        dVdq[1:-1] = (V_next[2:] - V_next[:-2]) / (2 * dq)
        dVdq[0] = (V_next[1] - V_next[0]) / dq
        dVdq[-1] = (V_next[-1] - V_next[-2]) / dq
        
        # Compute Laplacian
        d2Vdq2 = np.zeros(N)
        d2Vdq2[1:-1] = (V_next[2:] - 2*V_next[1:-1] + V_next[:-2]) / dq**2
        
        # Drift
        drift = self.compute_drift_k(k, self.q_grid, rho_all, t_idx)
        
        # Hamiltonian: H = drift · dV/dq + D_coeff * d²V/dq² + running cost
        # Optimal power: p*(q,t) = -dV/dq / (2 * β_1)
        # Running cost: β_1 * p^2 + β_2 * Φ * R ≈ simplified
        
        running_cost = beta_1_k * self.q_grid**2 * 0.01  # Simplified running cost
        
        H = drift * dVdq + D_coeff * d2Vdq2 + running_cost
        
        V_current = V_next - dt * H  # Backward in time
        
        return V_current
    
    def forward_fpk(self, rho_0: List[np.ndarray]) -> List[np.ndarray]:
        """
        Forward solve of FPK equations for all K types.
        
        Returns:
            List of K density fields ρ^(k)(q, t)
        """
        self.initialize(rho_0)
        
        rho_fields = []
        for k in range(self.K):
            rho_k = np.zeros((self.N_q, self.N_t + 1))
            rho_k[:, 0] = rho_0[k]
            rho_fields.append(rho_k)
        
        for t_idx in range(self.N_t):
            for k in range(self.K):
                drift_k = self.compute_drift_k(k, self.q_grid, rho_fields, t_idx)
                rho_fields[k][:, t_idx + 1] = self.solve_fpk_step(
                    k, rho_fields[k][:, t_idx], drift_k, t_idx
                )
        
        return rho_fields
    
    def backward_hjb(self, rho_fields: List[np.ndarray]) -> List[np.ndarray]:
        """
        Backward solve of HJB equations for all K types.
        
        Returns:
            List of K value functions V^(k)(q, t)
        """
        value_fields = []
        for k in range(self.K):
            V_k = np.zeros((self.N_q, self.N_t + 1))
            C_k = self.config.types[k].C_terminal
            V_k[:, -1] = C_k * self.q_grid ** 2  # Terminal condition
            value_fields.append(V_k)
        
        for t_idx in range(self.N_t - 1, -1, -1):
            for k in range(self.K):
                value_fields[k][:, t_idx] = self.solve_hjb_step(
                    k, value_fields[k][:, t_idx + 1], rho_fields, t_idx
                )
        
        return value_fields
    
    def get_Lipschitz_constant_b1(self) -> float:
        """
        Estimate Lipschitz constant L_b of b_1.
        Used in Lemma 1 and error bounds.
        """
        # b_1(q) = 2 * (1 - q/Q_max), so |∂b_1/∂q| = 2/Q_max
        L_b = 2.0 / self.config.v2x.Q_max
        return L_b
