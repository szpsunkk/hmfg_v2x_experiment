"""
Heterogeneous G-prox PDHG Solver - Section VI, Algorithm 1.

Extends the homogeneous G-prox PDHG of [1] to K types.

Key results:
- Theorem 3 (Eq. 32): ξς < 1/(1 + C_H · H_K(ρ))
- Adaptive step-size rule (Eq. 34): ξ^(n)ς^(n) = (1-ε)/(1 + C_H · H_K(ρ^(n)))
- Complexity: O(K^2 · N_q · N_t), independent of N (Proposition 3)
"""

import numpy as np
import time
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass

from config import HMFGConfig
from models import HMFGSystem
from heterogeneity import HeterogeneityMeasure, generate_type_distributions
from utils import compute_pairwise_w2, compute_operator_norm_LA


@dataclass
class PDHGState:
    """State of the PDHG solver at iteration n."""
    rho: List[np.ndarray]          # Primal: density ρ^(k)
    momentum: List[np.ndarray]     # Primal: momentum m^(k)
    dual: List[np.ndarray]         # Dual: φ^(k)
    rho_bar: List[np.ndarray]      # Extrapolated: ρ̄^(k)
    momentum_bar: List[np.ndarray] # Extrapolated: m̄^(k)


@dataclass 
class PDHGHistory:
    """History of PDHG solver for analysis."""
    iterations: int = 0
    residuals: List[float] = None
    H_K_values: List[float] = None
    step_sizes_xi: List[float] = None
    step_sizes_varsigma: List[float] = None
    wall_times: List[float] = None
    
    def __post_init__(self):
        if self.residuals is None:
            self.residuals = []
        if self.H_K_values is None:
            self.H_K_values = []
        if self.step_sizes_xi is None:
            self.step_sizes_xi = []
        if self.step_sizes_varsigma is None:
            self.step_sizes_varsigma = []
        if self.wall_times is None:
            self.wall_times = []


class HeterogeneousPDHG:
    """
    Algorithm 1: Heterogeneous G-prox PDHG for V2X HMFG.
    
    Extends Chambolle-Pock primal-dual framework [11] to K-type HMFG.
    
    Convergence condition (Theorem 3, Eq. 32):
        ξς < 1/(1 + C_H · H_K(ρ))
    
    When H_K(ρ) = 0, recovers the homogeneous criterion ξς < 1 [1].
    """
    
    def __init__(self, config: HMFGConfig, use_adaptive_step: bool = True):
        self.config = config
        self.K = config.K_types
        self.N_q = config.v2x.N_q
        self.N_t = config.v2x.N_t
        self.dq = config.v2x.dq
        self.dt = config.v2x.dt
        self.q_grid = config.v2x.q_grid
        self.t_grid = config.v2x.t_grid
        
        self.use_adaptive_step = use_adaptive_step
        self.epsilon = config.epsilon_step
        
        # System model
        self.system = HMFGSystem(config)
        self.het_measure = HeterogeneityMeasure(config)
        
        # Compute L_A (Remark 12)
        self.L_A = compute_operator_norm_LA(
            self.N_q, self.N_t, config.v2x.Q_max, config.v2x.T
        )
        
        # Compute C_H (Eq. 30)
        self._compute_C_H()
        
        # History for analysis
        self.history = PDHGHistory()
    
    def _compute_C_H(self):
        """
        Compute C_H from Eq. (30):
        C_H = 2L^2 T · K(K-1)/2 · sup_{k,n} ||∇_q φ^(k,n)||_{L∞}^2
        
        Table I: C_H depends on L, T, K, ||∇_q φ||_{L∞}; independent of N.
        """
        L = self.system.get_Lipschitz_constant_b1()
        T = self.config.v2x.T
        K = self.K
        
        # Upper bound on dual gradient (estimated)
        grad_phi_bound = 5.0  # Conservative estimate
        
        self.C_H = 2.0 * L**2 * T * (K * (K - 1) / 2.0) * grad_phi_bound**2
    
    def compute_step_sizes(self, H_K: float) -> Tuple[float, float]:
        """
        Compute step sizes satisfying Theorem 3.
        
        Adaptive rule from Eq. (34):
            ξ^(n) ς^(n) = (1 - ε) / (1 + C_H · H_K(ρ^(n)))
        
        We set ξ = ς = sqrt(product) for balanced steps.
        """
        if self.use_adaptive_step:
            # Adaptive step (Eq. 34)
            product = (1.0 - self.epsilon) / (1.0 + self.C_H * H_K)
        else:
            # Fixed step (conservative)
            product = 0.9 / (1.0 + self.C_H * max(H_K, 0.1))
        
        # Balanced: ξ = ς = sqrt(product)
        step = np.sqrt(max(product, 1e-10))
        
        return step, step
    
    def initialize_state(self, rho_0: List[np.ndarray]) -> PDHGState:
        """
        Line 1-2 of Algorithm 1: Initialize ρ^(k), m^(k), φ^(k).
        """
        rho = []
        momentum = []
        dual = []
        rho_bar = []
        momentum_bar = []
        
        for k in range(self.K):
            # Initialize density field
            rho_k = np.zeros((self.N_q, self.N_t + 1))
            rho_k[:, 0] = rho_0[k]
            
            # Propagate initial density forward as initial guess
            for t in range(self.N_t):
                rho_k[:, t + 1] = rho_0[k]  # Simple initial guess
            rho.append(rho_k)
            
            # Initialize momentum (zero)
            m_k = np.zeros((self.N_q, self.N_t + 1))
            momentum.append(m_k)
            
            # Initialize dual variable (zero)
            phi_k = np.zeros((self.N_q, self.N_t + 1))
            dual.append(phi_k)
            
            # Extrapolated variables
            rho_bar.append(rho_k.copy())
            momentum_bar.append(m_k.copy())
        
        return PDHGState(
            rho=rho, momentum=momentum, dual=dual,
            rho_bar=rho_bar, momentum_bar=momentum_bar
        )
    
    def compute_fpk_residual(self, state: PDHGState, k: int) -> np.ndarray:
        """
        Compute FPK residual for type k:
        res = ∂ρ/∂t + ∂/∂q(ρ · Γ) - (σ^2/2) ∂²ρ/∂q²
        """
        rho_k = state.rho[k]
        sigma_k = self.config.types[k].sigma
        D = sigma_k**2 / 2.0
        
        residual = np.zeros((self.N_q, self.N_t))
        
        for t in range(self.N_t):
            # Time derivative
            dt_rho = (rho_k[:, t+1] - rho_k[:, t]) / self.dt
            
            # Drift
            drift = self.system.compute_drift_k(
                k, self.q_grid, state.rho, t
            )
            
            # Advection: ∂/∂q(ρ · Γ)
            flux = rho_k[:, t] * drift
            adv = np.zeros(self.N_q)
            adv[1:-1] = (flux[2:] - flux[:-2]) / (2 * self.dq)
            
            # Diffusion: (σ^2/2) ∂²ρ/∂q²
            diff = np.zeros(self.N_q)
            diff[1:-1] = D * (rho_k[2:, t] - 2*rho_k[1:-1, t] + rho_k[:-2, t]) / self.dq**2
            
            residual[:, t] = dt_rho + adv - diff
        
        return residual
    
    def compute_hjb_residual(self, state: PDHGState, k: int) -> np.ndarray:
        """
        Compute HJB residual for type k.
        Uses the dual variable φ as an approximation to V.
        """
        phi_k = state.dual[k]
        sigma_k = self.config.types[k].sigma
        D = sigma_k**2 / 2.0
        beta_1_k = self.config.types[k].beta_1
        
        residual = np.zeros((self.N_q, self.N_t))
        
        for t in range(self.N_t):
            # Time derivative (backward)
            dt_phi = -(phi_k[:, t+1] - phi_k[:, t]) / self.dt
            
            # Gradient ∂φ/∂q
            dphi_dq = np.zeros(self.N_q)
            dphi_dq[1:-1] = (phi_k[2:, t] - phi_k[:-2, t]) / (2 * self.dq)
            
            # Laplacian
            d2phi_dq2 = np.zeros(self.N_q)
            d2phi_dq2[1:-1] = (phi_k[2:, t] - 2*phi_k[1:-1, t] + phi_k[:-2, t]) / self.dq**2
            
            # Drift
            drift = self.system.compute_drift_k(k, self.q_grid, state.rho, t)
            
            # Hamiltonian 
            running_cost = beta_1_k * self.q_grid**2 * 0.01
            H = drift * dphi_dq + D * d2phi_dq2 + running_cost
            
            residual[:, t] = dt_phi + H
        
        return residual
    
    def primal_update(self, state: PDHGState, xi: float) -> PDHGState:
        """
        Lines 6-9 of Algorithm 1: Primal update for all K types.
        
        For each k (in parallel):
            ρ^{(k),n+1} = ρ^{(k),n} - ξ ∇_{ρ^(k)} L^(k)
            m^{(k),n+1} = argmin_{m^(k)} L_{m^(k)}^(k)
        """
        for k in range(self.K):
            sigma_k = self.config.types[k].sigma
            D = sigma_k**2 / 2.0
            
            for t in range(self.N_t):
                # Gradient of Lagrangian w.r.t. ρ^(k)
                drift = self.system.compute_drift_k(
                    k, self.q_grid, state.rho, t
                )
                
                # FPK operator applied to dual
                phi_grad = np.zeros(self.N_q)
                phi_grad[1:-1] = (state.dual[k][2:, t] - state.dual[k][:-2, t]) / (2 * self.dq)
                
                phi_laplacian = np.zeros(self.N_q)
                phi_laplacian[1:-1] = (state.dual[k][2:, t] - 2*state.dual[k][1:-1, t] + 
                                        state.dual[k][:-2, t]) / self.dq**2
                
                # Gradient: includes drift coupling and running cost
                grad_rho = -drift * phi_grad + D * phi_laplacian
                
                # Add cross-type coupling gradient
                for k_prime in range(self.K):
                    if k_prime != k:
                        coupling_strength = 0.01 * self.config.N_k[k_prime] / self.config.N_vehicles
                        grad_rho += coupling_strength * state.rho[k_prime][:, t]
                
                # Primal update
                state.rho[k][:, t+1] = state.rho[k][:, t] - xi * grad_rho
                
                # Project onto probability simplex
                state.rho[k][:, t+1] = np.maximum(state.rho[k][:, t+1], 0)
                mass = np.sum(state.rho[k][:, t+1]) * self.dq
                if mass > 1e-15:
                    state.rho[k][:, t+1] /= mass
            
            # Momentum update: proximal step
            for t in range(self.N_t + 1):
                beta_1_k = self.config.types[k].beta_1
                # m = ρ · v, optimal v minimizes β_1 v^2, so m ∝ -∇V/(2β_1)
                phi_grad = np.zeros(self.N_q)
                if t < self.N_t:
                    phi_grad[1:-1] = (state.dual[k][2:, t] - state.dual[k][:-2, t]) / (2 * self.dq)
                state.momentum[k][:, t] = -state.rho[k][:, t] * phi_grad / (2 * beta_1_k + 1e-10)
        
        # Extrapolation
        theta_extrap = 1.0  # Standard Chambolle-Pock
        for k in range(self.K):
            state.rho_bar[k] = state.rho[k] + theta_extrap * (state.rho[k] - state.rho_bar[k])
            state.momentum_bar[k] = state.momentum[k] + theta_extrap * (state.momentum[k] - state.momentum_bar[k])
        
        return state
    
    def dual_update(self, state: PDHGState, varsigma: float) -> PDHGState:
        """
        Lines 10-12 of Algorithm 1: Dual update for all K types.
        
        φ^{(k),n+1} = φ^{(k),n} + ς (-Δ)^{-1} [∂_t ρ̄^(k) + ∇_q(-m̄^(k))]
        """
        for k in range(self.K):
            for t in range(self.N_t):
                # ∂_t ρ̄
                dt_rho_bar = (state.rho_bar[k][:, t+1] - state.rho_bar[k][:, t]) / self.dt
                
                # ∇_q(-m̄)
                div_m_bar = np.zeros(self.N_q)
                div_m_bar[1:-1] = -(state.momentum_bar[k][2:, t] - 
                                     state.momentum_bar[k][:-2, t]) / (2 * self.dq)
                
                # FPK constraint residual
                constraint = dt_rho_bar + div_m_bar
                
                # Apply (-Δ)^{-1} (smoothing operator, approximate)
                # Simple approximation: damped identity
                smoothed = constraint * self.dq**2  # Scale by grid spacing
                
                # Dual update
                state.dual[k][:, t] += varsigma * smoothed
        
        # Terminal dual
        for k in range(self.K):
            C_k = self.config.types[k].C_terminal
            state.dual[k][:, -1] = C_k * self.q_grid ** 2
        
        return state
    
    def compute_max_residual(self, state: PDHGState) -> float:
        """
        Lines 13-15: Check convergence criterion.
        max_k ||HJB residual^(k)|| < ε_tol
        """
        max_res = 0.0
        for k in range(self.K):
            res = self.compute_hjb_residual(state, k)
            res_norm = np.sqrt(np.mean(res ** 2))
            max_res = max(max_res, res_norm)
        return max_res
    
    def solve(self, rho_0: List[np.ndarray], 
              verbose: bool = True) -> Tuple[PDHGState, PDHGHistory]:
        """
        Main solver: Algorithm 1.
        
        Returns:
            (final_state, history)
        """
        self.history = PDHGHistory()
        start_time = time.time()
        
        # Line 1: Initialize
        state = self.initialize_state(rho_0)
        
        # Line 2: Compute initial heterogeneity
        rho_0_list = [state.rho[k][:, 0] for k in range(self.K)]
        H_K_0 = self.het_measure.compute_H_K(rho_0_list)
        
        if verbose:
            print(f"Initial H_K = {H_K_0:.6f}, C_H = {self.C_H:.4f}")
            print(f"L_A = {self.L_A:.4f}")
            print(f"Step size product bound: {1.0/(1.0 + self.C_H * H_K_0):.6f}")
            print("-" * 60)
        
        # Line 3: Main loop
        for n in range(self.config.K_max_iter):
            iter_start = time.time()
            
            # Line 4: Compute heterogeneity H_K^(n)
            current_rho = [state.rho[k][:, min(n % (self.N_t+1), self.N_t)] 
                           for k in range(self.K)]
            H_K_n = self.het_measure.compute_H_K(current_rho)
            
            # Line 5: Update step sizes (Eq. 34)
            xi, varsigma = self.compute_step_sizes(H_K_n)
            
            # Lines 6-9: Primal update (parallel over k)
            state = self.primal_update(state, xi)
            
            # Lines 10-12: Dual update
            state = self.dual_update(state, varsigma)
            
            # Lines 13-15: Check convergence
            residual = self.compute_max_residual(state)
            
            # Record history
            iter_time = time.time() - iter_start
            self.history.iterations = n + 1
            self.history.residuals.append(residual)
            self.history.H_K_values.append(H_K_n)
            self.history.step_sizes_xi.append(xi)
            self.history.step_sizes_varsigma.append(varsigma)
            self.history.wall_times.append(time.time() - start_time)
            
            if verbose and (n + 1) % 100 == 0:
                print(f"Iter {n+1:5d}: residual = {residual:.2e}, "
                      f"H_K = {H_K_n:.6f}, ξ = {xi:.6f}, ς = {varsigma:.6f}, "
                      f"time = {time.time() - start_time:.2f}s")
            
            if residual < self.config.epsilon_tol:
                if verbose:
                    print(f"\nConverged at iteration {n+1}!")
                break
        
        total_time = time.time() - start_time
        if verbose:
            print(f"\nTotal time: {total_time:.2f}s, Final residual: {residual:.2e}")
        
        return state, self.history
    
    def verify_step_size_condition(self, H_K: float, 
                                     xi: float, varsigma: float) -> dict:
        """
        Verify the sufficient convergence condition (Theorem 3):
        
        Eq. (32): ξς < 1/(1 + C_H · H_K(ρ))
        
        When H_K = 0: reduces to ξς < 1 (homogeneous, [1])
        """
        product = xi * varsigma
        bound = 1.0 / (1.0 + self.C_H * H_K)
        
        return {
            'xi': xi,
            'varsigma': varsigma,
            'product': product,
            'bound': bound,
            'C_H': self.C_H,
            'H_K': H_K,
            'condition_satisfied': product < bound,
            'margin': bound - product
        }


class HomogeneousPDHG(HeterogeneousPDHG):
    """
    Homogeneous G-prox PDHG (K=1 baseline from [1]).
    
    Remark 1: When K=1, system reduces to standard MFG.
    Convergence condition: ξς < 1.
    Complexity: O(N_q × N_t), independent of N.
    """
    
    def __init__(self, config: HMFGConfig):
        # Force K=1
        config_homo = HMFGConfig(
            v2x=config.v2x,
            N_vehicles=config.N_vehicles,
            K_types=1,
            epsilon_tol=config.epsilon_tol,
            K_max_iter=config.K_max_iter,
            epsilon_step=config.epsilon_step
        )
        super().__init__(config_homo, use_adaptive_step=False)
        
    def _compute_C_H(self):
        """For homogeneous case, C_H = 0."""
        self.C_H = 0.0
    
    def compute_step_sizes(self, H_K: float = 0.0) -> Tuple[float, float]:
        """Homogeneous: ξς < 1."""
        product = 1.0 - self.epsilon
        step = np.sqrt(product)
        return step, step
