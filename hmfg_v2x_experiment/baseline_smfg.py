"""
Baseline 2: Stackelberg Mean Field Game (SMFG) — Wang et al. [3]

This implements the SMFG framework from [3] (IEEE JSTSP, 2023) for
distributed data offloading in LEO satellite networks.

Architecture (Fig. 2 of [3]):
- Leaders (satellites/MEC): determine service price μ(t)
- Followers (ground users/vehicles): determine power control p(t)

Algorithms:
- Followers: G-prox PDHG (Algorithm 1 of [3])
- Leaders: Adjoint algorithm (Algorithm 2 of [3])

Key equations:
- Follower utility: Eq. (9) of [3]
- Leader utility: Eq. (10) of [3]  
- FPK linearization: Eq. (30-31) of [3]
- Follower update: Eq. (46, 47, 55, 49) of [3]
- Leader update: Eq. (63-65) of [3]
"""

import numpy as np
import time
from typing import Dict, Tuple
from config import ExperimentConfig


class StackelbergMFG:
    """
    SMFG solver: two-layer optimization with leaders and followers.
    
    Layer 1 (Leaders - MEC/Satellites): Price optimization via adjoint method
    Layer 2 (Followers - Vehicles): Power control via G-prox PDHG
    
    Complexity (Section V of [3]):
    - Followers: O(N_z · N_x1 · N_x2 · N_x3 · N_t) - independent of N
    - Leaders: O(N_E · N_x1 · N_x2 · N_x3 · N_t) - independent of M
    """
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.v2x = config.v2x
        
        # Grid dimensions (simplified 1D state: queue length)
        self.N_q = config.v2x.N_q
        self.N_t = config.v2x.N_t
        self.dq = config.v2x.dq
        self.dt = config.v2x.dt
        self.q_grid = config.v2x.q_grid
        
        # Cost parameters
        self.c1 = config.c1
        self.c3 = config.c3
        self.g = config.v2x.g_mean
        self.B = config.v2x.B
        
        # Pricing parameters
        self.mu = np.ones((self.N_t + 1, self.N_q)) * 0.1  # Service price μ(t)
        self.c_service = 1e-3  # Energy cost for service (Eq. 10 of [3])
        
        # Follower variables
        self.rho = None
        self.m = None
        self.phi = None
        self.rho_T = None
        
        # Leader variables
        self.rho_leader = None
        self.phi_leader = None
        
        # Step sizes (followers)
        self.tau_f = 0.1
        self.sigma_f = 0.9
        
        # Stackelberg iteration parameters (tunable via ExperimentConfig)
        self.n_outer_iter = config.smfg_outer_iter
        self.n_follower_iter = config.smfg_follower_iter
        self.n_leader_iter = config.smfg_leader_iter
        
        self.history = {
            'follower_costs': [],
            'leader_utilities': [],
            'prices': [],
            'residuals': [],
            'wall_times': []
        }
    
    def initialize_followers(self, rho_0: np.ndarray):
        """
        Initialize follower variables (Algorithm 1, Line 1 of [3]).
        """
        self.rho = np.zeros((self.N_t + 1, self.N_q))
        self.rho[0, :] = rho_0
        for t in range(1, self.N_t + 1):
            self.rho[t, :] = rho_0 * max(1 - t / self.N_t, 0.01)
        
        self.m = np.zeros((self.N_t + 1, self.N_q))
        self.phi = np.zeros((self.N_t + 1, self.N_q))
        self.rho_T = rho_0.copy() * 0.01
    
    def _compute_A(self, q_idx: int, t_idx: int) -> float:
        """
        Compute A(s,t) = G(s)|h(s,t)|²/(σ² + I(t))
        Simplified channel model for 1D state space.
        """
        return self.g / (self.config.v2x.sigma_c_sq + 0.01)
    
    def follower_update_rho(self):
        """
        Update follower ρ by solving quadratic (Eq. 46 of [3]):
        (1/ε)ρ² + [M·μ·R + ∂_t φ - (1/ε)ρ^k - 0.41M/A]·ρ - M·μ·m^k = 0
        """
        M = 1  # Simplified: single MEC server
        
        for t in range(1, self.N_t):
            dt_phi = np.zeros(self.N_q)
            if t < self.N_t:
                dt_phi = (self.phi[t+1, :] - self.phi[t, :]) / self.dt
            
            for j in range(self.N_q):
                A_val = self._compute_A(j, t)
                R_val = self.B * 0.29  # Linearized rate (Eq. 29 of [3])
                
                a_coeff = 1.0 / self.tau_f
                b_coeff = (M * self.mu[t, j] * R_val + dt_phi[j] - 
                          self.rho[t, j] / self.tau_f - 0.41 * M / max(A_val, 1e-10))
                c_coeff = -M * self.mu[t, j] * abs(self.m[t, j])
                b_coeff = float(np.clip(np.nan_to_num(b_coeff), -1e6, 1e6))
                c_coeff = float(np.clip(np.nan_to_num(c_coeff), -1e6, 1e6))
                
                # Solve quadratic: a·ρ² + b·ρ + c = 0
                discriminant = b_coeff * b_coeff - 4.0 * a_coeff * c_coeff
                if not np.isfinite(discriminant) or discriminant < 0:
                    self.rho[t, j] = max(self.rho[t, j], 1e-10)
                else:
                    discriminant = min(discriminant, 1e20)
                    rho_new = (-b_coeff + np.sqrt(discriminant)) / (2 * a_coeff)
                    rho_new = float(np.nan_to_num(rho_new, nan=self.rho[t, j], posinf=1e6, neginf=1e-10))
                    self.rho[t, j] = max(rho_new, 1e-10)
    
    def follower_update_m(self):
        """
        Update follower momentum m (Eq. 47 of [3]):
        m^{k+1} = m^k + ε·∇·φ^k - 1.41ε/(B·A) - M·μ·ε
        """
        M = 1
        
        for t in range(self.N_t + 1):
            # ∇·φ
            div_phi = np.zeros(self.N_q)
            div_phi[1:-1] = (self.phi[t, 2:] - self.phi[t, :-2]) / (2 * self.dq)
            
            for j in range(self.N_q):
                A_val = self._compute_A(j, t)
                mj = (self.m[t, j] + self.tau_f * div_phi[j] - 
                      1.41 * self.tau_f / (self.B * max(A_val, 1e-10)) -
                      M * self.mu[t, j] * self.tau_f)
                self.m[t, j] = float(np.clip(np.nan_to_num(mj), -1e4, 1e4))
    
    def follower_update_phi(self, rho_bar: np.ndarray, m_bar: np.ndarray):
        """
        Update dual variable φ (Eq. 55 of [3]):
        φ^{k+1} = φ^k + ε(-Δ)^{-1}(-∂_t ρ̄ + ∇·m̄)
        """
        for t in range(self.N_t):
            dt_rho = (rho_bar[min(t+1, self.N_t), :] - rho_bar[t, :]) / self.dt
            
            div_m = np.zeros(self.N_q)
            div_m[1:-1] = (m_bar[t, 2:] - m_bar[t, :-2]) / (2 * self.dq)
            
            residual = -dt_rho + div_m
            residual = np.clip(
                np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6),
                -1e6, 1e6,
            )
            # Simple smoothing as inverse Laplacian approximation
            correction = np.clip(residual * self.dq**2, -1e6, 1e6)
            self.phi[t, :] += self.sigma_f * correction
    
    def follower_update_rho_T(self):
        """
        Terminal density update (stabilized proxy for Eq. 49 of [3]).
        The naive increment τ·c3·q added every inner PDHG step diverges; use a
        bounded dual/penalty form analogous to the homogeneous G-prox terminal step.
        """
        delta = self.tau_f * (self.phi[-1, :] - self.c3 * 1e-3 * self.q_grid**2)
        delta = np.clip(np.nan_to_num(delta, nan=0.0), -1.0, 1.0)
        self.rho_T += delta
        self.rho_T = np.maximum(self.rho_T, 1e-10)
        self.rho[-1, :] = self.rho_T
    
    def solve_followers(self):
        """
        Algorithm 1 of [3]: G-prox PDHG for followers (ground users).
        """
        for k in range(self.n_follower_iter):
            rho_old = self.rho.copy()
            m_old = self.m.copy()
            
            self.follower_update_rho()
            self.follower_update_m()
            
            rho_bar = np.maximum(2 * self.rho - rho_old, 0)
            m_bar = 2 * self.m - m_old
            
            self.follower_update_phi(rho_bar, m_bar)
            self.follower_update_rho_T()
            self.rho = np.maximum(
                np.nan_to_num(self.rho, nan=1e-10, posinf=1e8, neginf=1e-10), 1e-10
            )
            self.m = np.clip(np.nan_to_num(self.m, nan=0.0), -1e4, 1e4)
            self.phi = np.clip(np.nan_to_num(self.phi, nan=0.0), -1e6, 1e6)
    
    def solve_leaders(self):
        """
        Algorithm 2 of [3]: Adjoint algorithm for leaders (satellites/MEC).
        
        Updates service price μ via optimality conditions (Eq. 63 of [3]):
        ∂L^l/∂μ = ρ̃·(R - c·∂R/∂μ) = 0
        
        The leader maximizes: U^l = N·∫∫(μ-c)·R·ρ·ρ̃ ds dŝ dt (Eq. 26 of [3])
        """
        for iteration in range(self.n_leader_iter):
            for t in range(self.N_t + 1):
                for j in range(self.N_q):
                    A_val = self._compute_A(j, t)
                    ratio = abs(self.m[t, j]) / max(self.rho[t, j], 1e-10)
                    ratio = min(ratio, 1e3)
                    R_val = self.B * (0.29 + 0.71 * A_val * ratio)
                    R_val = float(np.clip(np.nan_to_num(R_val, nan=1e-10), 1e-10, 1e6))
                    
                    # Gradient: ∂U^l/∂μ = ρ·R (simplified from Eq. 63 of [3])
                    grad_mu = self.rho[t, j] * R_val
                    
                    # Optimality: μ* such that marginal revenue = marginal cost
                    # From Eq. (63): ρ̃·(R - c·∂R/∂μ) = 0
                    # Price update with gradient ascent
                    self.mu[t, j] += 0.001 * (grad_mu - self.c_service)
                    self.mu[t, j] = np.clip(self.mu[t, j], 0.01, 10.0)
    
    def compute_follower_cost(self) -> float:
        """Compute follower cost (Eq. 9 of [3])."""
        cost = 0.0
        for t in range(self.N_t):
            rho_safe = np.maximum(self.rho[t, :], 1e-15)
            energy = np.sum(self.c1 * self.m[t, :]**2 / 
                           (rho_safe * self.g)) * self.dq * self.dt
            price_cost = np.sum(self.mu[t, :] * abs(self.m[t, :])) * self.dq * self.dt
            cost += energy + price_cost
        
        cost += np.sum(self.c3 * self.q_grid**2 * self.rho[-1, :]) * self.dq
        return cost
    
    def compute_leader_utility(self) -> float:
        """Compute leader utility (Eq. 10/26 of [3])."""
        utility = 0.0
        for t in range(self.N_t):
            revenue = np.sum((self.mu[t, :] - self.c_service) * 
                            abs(self.m[t, :])) * self.dq * self.dt
            utility += revenue
        return utility
    
    def solve(self, rho_0: np.ndarray, verbose: bool = True) -> Dict:
        """
        Main SMFG solver: alternating between leaders and followers.
        
        Workflow (Fig. 2 of [3]):
        1. Leaders set price μ
        2. Followers solve PDHG given μ → get ρ*, m*
        3. Leaders update μ given ρ*, m* via adjoint
        4. Repeat until convergence
        """
        self.initialize_followers(rho_0)
        start_time = time.time()
        
        if verbose:
            print("=" * 60)
            print("Baseline 2: Stackelberg MFG [Wang et al.]")
            print(f"  Outer iters: {self.n_outer_iter}")
            print(f"  Follower PDHG iters: {self.n_follower_iter}")
            print(f"  Leader adjoint iters: {self.n_leader_iter}")
            print("=" * 60)
        
        for outer in range(self.n_outer_iter):
            # Step 1: Followers optimize given current price
            self.solve_followers()
            
            # Step 2: Leaders optimize pricing given follower response
            self.solve_leaders()
            
            # Record
            f_cost = self.compute_follower_cost()
            l_util = self.compute_leader_utility()
            avg_price = np.mean(self.mu)
            elapsed = time.time() - start_time
            
            self.history['follower_costs'].append(f_cost)
            self.history['leader_utilities'].append(l_util)
            self.history['prices'].append(avg_price)
            self.history['wall_times'].append(elapsed)
            
            if verbose and (outer + 1) % 10 == 0:
                print(f"  Outer {outer+1:3d}: Follower cost={f_cost:.4f}, "
                      f"Leader util={l_util:.4f}, Avg price={avg_price:.4f}, "
                      f"Time={elapsed:.2f}s")
        
        total_time = time.time() - start_time
        
        return {
            'rho': self.rho,
            'm': self.m,
            'mu': self.mu,
            'follower_cost': f_cost,
            'leader_utility': l_util,
            'total_time': total_time,
            'history': self.history,
            'method': 'Stackelberg MFG [Wang et al.]',
            'K': 1
        }
