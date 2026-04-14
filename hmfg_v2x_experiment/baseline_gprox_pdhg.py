"""
Baseline 1: Homogeneous G-prox PDHG (K=1) — Kang et al. [6]

This is the homogeneous MFG solver from [6] (IEEE Trans. Veh. Technol., 2023).
It treats ALL vehicles as a single type (K=1), solving the coupled HJB-FPK
system via the G-prox PDHG saddle-point algorithm.

Key properties (Remark 1 of main paper [1]):
- When K=1, system (6)-(7) reduces to standard homogeneous MFG
- Convergence condition: ξς < 1 (no heterogeneity correction)
- Complexity: O(N_q × N_t), independent of N

Reference Algorithm: Algorithm 1 in [6], Section IV.
"""

import numpy as np
import time
from typing import Tuple, Dict
from config import ExperimentConfig, V2XConfig


class HomogeneousGProxPDHG:
    """
    G-prox PDHG for homogeneous MFG (K=1 baseline).
    
    Following [6]:
    - Problem P2 (Eq. 26): inf_{ρ,m} J subject to FPK constraint
    - Lagrangian (Eq. 28): L(ρ, m, φ)
    - Saddle point (Eq. 29): min_{ρ,m} max_φ L
    - Updates: ρ via cubic (Eq. 35), m via (Eq. 37), φ via (Eq. 38)
    - ρ(T,x) via (Eq. 40)
    
    Convergence: στ < 1 (Eq. 45 of [6])
    Complexity: O(N1 × N2) per iteration (Section V-A of [6])
    """
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.v2x = config.v2x
        self.N_q = config.v2x.N_q    # N2 in [6]
        self.N_t = config.v2x.N_t    # N1 in [6]
        self.dq = config.v2x.dq      # Δx in [6]
        self.dt = config.v2x.dt      # Δt in [6]
        self.q_grid = config.v2x.q_grid
        
        # Cost coefficients from [6] (Table II)
        self.c1 = config.c1
        self.c2 = config.c2
        self.c3 = config.c3
        self.k_cpu = config.k_cpu
        self.f_cpu = config.f_cpu
        self.g = config.v2x.g_mean   # Channel gain
        
        # Step sizes: must satisfy στ < 1 (Eq. 45 of [6])
        self.tau = 0.1    # Primal step size τ
        self.sigma = 0.9  # Dual step size σ (σ·τ = 0.09 < 1)
        
        # Initialize fields
        self.rho = None      # ρ(t, x): density
        self.m = None        # m(t, x) = ρ·u: momentum
        self.phi = None      # φ(t, x): dual variable (value function)
        self.rho_T = None    # ρ(T, x): terminal density
        
        # History
        self.history = {
            'hjb_residuals': [],
            'fpk_residuals': [],
            'costs': [],
            'wall_times': []
        }
    
    def initialize(self, rho_0: np.ndarray):
        """
        Lines 1 of Algorithm 1 in [6]:
        Initialize ρ(0,x) = ρ_0, random initialize ρ, m, φ, ρ_T.
        
        Parameters:
            rho_0: Initial task size distribution ρ_0(x)
        """
        # ρ(t, x): N_t+1 × N_q
        self.rho = np.zeros((self.N_t + 1, self.N_q))
        self.rho[0, :] = rho_0
        
        # Initialize interior with smooth interpolation
        for t in range(1, self.N_t + 1):
            self.rho[t, :] = rho_0 * (1.0 - t / self.N_t)
            self.rho[t, :] = np.maximum(self.rho[t, :], 1e-10)
        
        # m(t, x): momentum
        self.m = np.zeros((self.N_t + 1, self.N_q))
        
        # φ(t, x): dual variable
        self.phi = np.zeros((self.N_t + 1, self.N_q))
        
        # ρ(T, x): terminal density
        self.rho_T = np.ones(self.N_q) / self.N_q * self.dq
        
        # Normalize initial distribution
        mass = np.sum(self.rho[0, :]) * self.dq
        if mass > 0:
            self.rho[0, :] /= mass
    
    def _solve_cubic_for_rho(self, a_coeff: float, b_coeff: float) -> float:
        """
        Solve the cubic equation for ρ update (Eq. 35 of [6]):
            ρ³ + (τ·∂_t φ^k - ρ^k) · ρ² - τ·c1·(m^k)²/g = 0
        
        Parameters:
            a_coeff: τ·∂_t φ^k - ρ^k
            b_coeff: -τ·c1·(m^k)²/g  (≤ 0)
        
        Returns:
            Positive real root
        """
        # ρ³ + a·ρ² + b = 0 where b ≤ 0; sanitize so np.roots never sees NaN/Inf
        a = float(np.nan_to_num(a_coeff, nan=0.0, posinf=1e6, neginf=-1e6))
        a = float(np.clip(a, -1e8, 1e8))
        b = float(np.nan_to_num(b_coeff, nan=-1e-20, posinf=-1e-20, neginf=-1e12))
        if b > 0.0:
            b = -abs(b)
        if b > -1e-30:
            b = -1e-30
        coeffs = np.array([1.0, a, 0.0, b], dtype=np.float64)
        if not np.all(np.isfinite(coeffs)):
            return 1e-10
        try:
            roots = np.roots(coeffs)
        except (np.linalg.LinAlgError, ValueError):
            return float(max(1e-10, -a)) if a < 0 else 1e-10
        real_mask = np.abs(np.imag(roots)) < 1e-7
        real_roots = roots[real_mask].real
        positive_roots = real_roots[real_roots > 1e-14]
        if len(positive_roots) > 0:
            return float(np.min(positive_roots))
        return 1e-10
    
    def _compute_dt_phi(self, t: int) -> np.ndarray:
        """Compute ∂_t φ at time t using finite differences."""
        if t < self.N_t:
            return (self.phi[t + 1, :] - self.phi[t, :]) / self.dt
        else:
            return np.zeros(self.N_q)
    
    def _compute_div_phi(self, t: int) -> np.ndarray:
        """Compute ∇·φ at time t using central differences."""
        grad = np.zeros(self.N_q)
        grad[1:-1] = (self.phi[t, 2:] - self.phi[t, :-2]) / (2 * self.dq)
        grad[0] = (self.phi[t, 1] - self.phi[t, 0]) / self.dq
        grad[-1] = (self.phi[t, -1] - self.phi[t, -2]) / self.dq
        return grad
    
    def _compute_dt_rho(self, t: int, rho_field: np.ndarray) -> np.ndarray:
        """Compute ∂_t ρ."""
        if t < self.N_t:
            return (rho_field[t + 1, :] - rho_field[t, :]) / self.dt
        return np.zeros(self.N_q)
    
    def _compute_div_m(self, t: int, m_field: np.ndarray) -> np.ndarray:
        """Compute ∇·m."""
        div = np.zeros(self.N_q)
        div[1:-1] = (m_field[t, 2:] - m_field[t, :-2]) / (2 * self.dq)
        div[0] = (m_field[t, 1] - m_field[t, 0]) / self.dq
        div[-1] = (m_field[t, -1] - m_field[t, -2]) / self.dq
        return div
    
    def _inverse_laplacian(self, f: np.ndarray) -> np.ndarray:
        """
        Apply (-Δ)^{-1} approximately.
        Solve -Δu = f with zero boundary via tridiagonal system.
        """
        N = len(f)
        if N < 3:
            return f * self.dq**2
        
        # Tridiagonal: -u_{i-1} + 2u_i - u_{i+1} = dq² · f_i
        main_diag = 2.0 * np.ones(N)
        off_diag = -1.0 * np.ones(N - 1)
        rhs = self.dq**2 * np.clip(
            np.nan_to_num(f, nan=0.0, posinf=1e6, neginf=-1e6),
            -1e6, 1e6,
        )
        
        # Thomas algorithm
        c = np.zeros(N)
        d = np.zeros(N)
        x = np.zeros(N)
        
        c[0] = off_diag[0] / main_diag[0]
        d[0] = rhs[0] / main_diag[0]
        
        for i in range(1, N):
            denom = main_diag[i] - off_diag[min(i-1, len(off_diag)-1)] * c[i-1]
            if abs(denom) < 1e-15:
                denom = 1e-15
            if i < N - 1:
                c[i] = off_diag[i] / denom
            d[i] = (rhs[i] - off_diag[min(i-1, len(off_diag)-1)] * d[i-1]) / denom
        
        x[-1] = d[-1]
        for i in range(N - 2, -1, -1):
            x[i] = d[i] - c[i] * x[i + 1]
        
        return x
    
    def update_rho(self):
        """
        Update ρ by solving cubic equation (Eq. 35 of [6]):
        ρ³ + (τ·∂_t φ^k - ρ^k)·ρ² - τ·c1·(m^k)²/g = 0
        """
        rho_new = np.copy(self.rho)
        
        for t in range(1, self.N_t):
            dt_phi = self._compute_dt_phi(t)
            
            for j in range(self.N_q):
                a = self.tau * dt_phi[j] - self.rho[t, j]
                b = -self.tau * self.c1 * self.m[t, j]**2 / max(self.g, 1e-15)
                
                rho_new[t, j] = self._solve_cubic_for_rho(a, b)
        
        # Ensure non-negativity
        rho_new = np.maximum(rho_new, 1e-10)
        self.rho = rho_new
    
    def update_m(self):
        """
        Update m via Eq. (37) of [6]:
        m^{k+1} = (m^k - τ·c2·k·f² + τ·∇·φ^k) · ρ^{k+1}·g / (ρ^{k+1}·g + 2·c1·τ)
        """
        w2 = self.c2 * self.k_cpu * self.f_cpu**2
        
        for t in range(self.N_t + 1):
            div_phi = self._compute_div_phi(t)
            
            numerator = (self.m[t, :] - self.tau * w2 + self.tau * div_phi) * \
                        self.rho[t, :] * self.g
            denominator = self.rho[t, :] * self.g + 2 * self.c1 * self.tau
            
            self.m[t, :] = numerator / np.maximum(denominator, 1e-15)
    
    def update_phi(self, rho_bar: np.ndarray, m_bar: np.ndarray):
        """
        Update φ via Eq. (38) of [6]:
        φ^{k+1} = φ^k + σ·(-Δ)^{-1}(-∂_t ρ̄ + ∇·m̄)
        """
        for t in range(self.N_t):
            dt_rho_bar = self._compute_dt_rho(t, rho_bar)
            div_m_bar = self._compute_div_m(t, m_bar)
            
            constraint_residual = -dt_rho_bar + div_m_bar
            constraint_residual = np.clip(
                np.nan_to_num(constraint_residual, nan=0.0, posinf=1e6, neginf=-1e6),
                -1e6, 1e6,
            )
            correction = self._inverse_laplacian(constraint_residual)
            correction = np.clip(
                np.nan_to_num(correction, nan=0.0, posinf=1e6, neginf=-1e6),
                -1e6, 1e6,
            )
            self.phi[t, :] += self.sigma * correction
    
    def update_rho_T(self):
        """
        Update ρ(T, x) via Eq. (40) of [6]:
        ρ^{k+1}(T, x) = ρ^k(T, x) + τ·(φ(T, x) - c3·x²)
        """
        delta_T = self.tau * (self.phi[-1, :] - self.c3 * self.q_grid**2)
        delta_T = np.clip(
            np.nan_to_num(delta_T, nan=0.0, posinf=10.0, neginf=-10.0),
            -10.0, 10.0,
        )
        self.rho_T += delta_T
        self.rho_T = np.maximum(self.rho_T, 1e-10)
        
        # Update the terminal slice
        self.rho[-1, :] = self.rho_T
    
    def compute_hjb_residual(self) -> float:
        """
        Compute HJB residual (Eq. 49 of [6]):
        -∂_t φ + g/(4c1) · (∇²φ - 2c2kf²∇φ + c2²k²f⁴) = 0
        """
        w2 = self.c2 * self.k_cpu * self.f_cpu**2
        total_res = 0.0
        count = 0
        
        for t in range(self.N_t):
            dt_phi = self._compute_dt_phi(t)
            grad_phi = self._compute_div_phi(t)
            
            # Laplacian of φ
            lap_phi = np.zeros(self.N_q)
            lap_phi[1:-1] = (self.phi[t, 2:] - 2*self.phi[t, 1:-1] + 
                             self.phi[t, :-2]) / self.dq**2
            
            hamiltonian = self.g / (4 * self.c1) * (
                lap_phi - 2 * w2 * grad_phi + w2**2
            )
            
            residual = -dt_phi + hamiltonian
            total_res += np.mean(residual**2)
            count += 1
        
        return np.sqrt(total_res / max(count, 1))
    
    def compute_fpk_residual(self) -> float:
        """
        Compute FPK residual (Eq. 50/51 of [6]):
        ∂_t ρ - ∇·(ρ·u) = 0, equivalently ∂_t ρ - ∇·m = 0
        """
        total_res = 0.0
        count = 0
        
        for t in range(self.N_t):
            dt_rho = self._compute_dt_rho(t, self.rho)
            div_m = self._compute_div_m(t, self.m)
            
            residual = dt_rho - div_m
            total_res += np.mean(residual**2)
            count += 1
        
        return np.sqrt(total_res / max(count, 1))
    
    def compute_total_cost(self) -> float:
        """
        Compute total cost J = J1 + J2 + J3 (Eq. 26 of [6]):
        J = ∫∫ c1·m²/(ρ·g) dxdt + ∫∫ c2kf²·m dxdt + ∫ c3·x²·ρ(T,x) dx
        """
        J1 = 0.0  # Transmission energy
        J2 = 0.0  # Computation energy
        
        for t in range(self.N_t):
            rho_safe = np.maximum(self.rho[t, :], 1e-15)
            J1 += np.sum(self.c1 * self.m[t, :]**2 / 
                         (rho_safe * self.g)) * self.dq * self.dt
            J2 += np.sum(self.c2 * self.k_cpu * self.f_cpu**2 * 
                         self.m[t, :]) * self.dq * self.dt
        
        # J3: Latency cost
        J3 = np.sum(self.c3 * self.q_grid**2 * self.rho[-1, :]) * self.dq
        
        return J1 + J2 + J3
    
    def solve(self, rho_0: np.ndarray, verbose: bool = True) -> Dict:
        """
        Main solver: Algorithm 1 of [6].
        
        Steps per iteration (Section IV of [6]):
        1. Update ρ by solving cubic (Eq. 35)
        2. Update m via closed-form (Eq. 37)
        3. Compute extrapolated ρ̄, m̄
        4. Update φ via inverse Laplacian (Eq. 38)
        5. Update ρ(T,x) (Eq. 40)
        6. Check convergence
        
        Returns:
            Dictionary with solution and history
        """
        self.initialize(rho_0)
        start_time = time.time()
        
        if verbose:
            print("=" * 60)
            print("Baseline 1: Homogeneous G-prox PDHG [Kang et al.]")
            print(f"  Grid: N_q={self.N_q}, N_t={self.N_t}")
            print(f"  Step sizes: τ={self.tau}, σ={self.sigma} (τσ={self.tau*self.sigma:.3f} < 1)")
            print("=" * 60)
        
        for iteration in range(self.config.max_iter):
            # Save old values for extrapolation
            rho_old = np.copy(self.rho)
            m_old = np.copy(self.m)
            
            # Step 1: Update ρ (Eq. 35)
            self.update_rho()
            
            # Step 2: Update m (Eq. 37)
            self.update_m()
            
            # Step 3: Extrapolation (Eq. 31, ρ̄ = 2ρ^{k+1} - ρ^k)
            rho_bar = np.maximum(2 * self.rho - rho_old, 0)
            m_bar = 2 * self.m - m_old
            
            # Step 4: Update φ (Eq. 38)
            self.update_phi(rho_bar, m_bar)
            
            # Step 5: Update ρ(T, x) (Eq. 40)
            self.update_rho_T()
            
            # Numerical cleanup (prevents NaN/Inf from propagating into cubic coeffs)
            self.rho = np.maximum(
                np.nan_to_num(self.rho, nan=1e-10, posinf=1e8, neginf=1e-10),
                1e-10,
            )
            self.m = np.nan_to_num(self.m, nan=0.0, posinf=1e8, neginf=-1e8)
            self.phi = np.nan_to_num(
                np.clip(self.phi, -1e6, 1e6), nan=0.0, posinf=1e6, neginf=-1e6
            )
            
            # Step 6: Check convergence
            hjb_res = self.compute_hjb_residual()
            fpk_res = self.compute_fpk_residual()
            cost = self.compute_total_cost()
            elapsed = time.time() - start_time
            
            self.history['hjb_residuals'].append(hjb_res)
            self.history['fpk_residuals'].append(fpk_res)
            self.history['costs'].append(cost)
            self.history['wall_times'].append(elapsed)
            
            if verbose and (iteration + 1) % 200 == 0:
                print(f"  Iter {iteration+1:5d}: HJB={hjb_res:.2e}, "
                      f"FPK={fpk_res:.2e}, Cost={cost:.4f}, Time={elapsed:.2f}s")
            
            if max(hjb_res, fpk_res) < self.config.tol:
                if verbose:
                    print(f"  Converged at iteration {iteration+1}")
                break
        
        # Extract optimal offloading rate: u = m/ρ
        rho_safe = np.maximum(self.rho, 1e-15)
        u_optimal = self.m / rho_safe
        
        total_time = time.time() - start_time
        
        if verbose:
            print(f"  Total time: {total_time:.2f}s")
            print(f"  Final cost: {cost:.6f}")
        
        return {
            'rho': self.rho,
            'm': self.m,
            'phi': self.phi,
            'u_optimal': u_optimal,
            'total_cost': cost,
            'total_time': total_time,
            'history': self.history,
            'method': 'Homogeneous G-prox PDHG [Kang et al.]',
            'K': 1
        }
