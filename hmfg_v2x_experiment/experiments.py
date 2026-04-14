"""
Numerical Experiments - Section VII.

Implements all experiments described in the evaluation protocol:
1. Vary N with K ≈ K*(N) vs fixed K baselines
2. Verify error decomposition (Theorem 1) 
3. Verify K*(N) = Θ(N^{1/3}) scaling law (Corollary 1)
4. Compare PDHG convergence: adaptive vs fixed step sizes
5. Heterogeneity level and fleet imbalance effects
6. Empirical Wasserstein rate verification (Lemma 2)
"""

import numpy as np
import time
import os
import json
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional, Any

from config import HMFGConfig, V2XConfig, get_experiment_configs
from models import HMFGSystem
from heterogeneity import HeterogeneityMeasure, generate_type_distributions
from error_decomposition import ErrorDecomposition, EmpiricalRateVerifier
from optimal_granularity import OptimalGranularity
from pdhg_solver import HeterogeneousPDHG, HomogeneousPDHG
from utils import wasserstein_2_1d


class ExperimentRunner:
    """Run all experiments from Section VII."""
    
    def __init__(self, output_dir: str = "results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.results = {}
    
    def run_all(self, verbose: bool = True):
        """Run all experiments."""
        print("=" * 70)
        print("HMFG V2X Numerical Experiments")
        print("=" * 70)
        
        self.results['exp1'] = self.experiment_1_error_decomposition(verbose)
        self.results['exp2'] = self.experiment_2_optimal_K_scaling(verbose)
        self.results['exp3'] = self.experiment_3_vary_N_compare_K(verbose)
        self.results['exp4'] = self.experiment_4_pdhg_convergence(verbose)
        self.results['exp5'] = self.experiment_5_heterogeneity_level(verbose)
        self.results['exp6'] = self.experiment_6_unbalanced_fleets(verbose)
        self.results['exp7'] = self.experiment_7_empirical_rates(verbose)
        
        self._save_results()
        
        return self.results
    
    def experiment_1_error_decomposition(self, verbose: bool = True) -> dict:
        """
        Experiment 1: Verify Error Decomposition (Theorem 1).
        
        Fix N, vary K from 1 to 20.
        Plot:
            - C_1 K^{-β} (discretization, decreasing)
            - C_2 (K/N)^α (sampling, increasing)
            - Total ε_{N,K}
            - Mark K* position
        """
        print("\n" + "=" * 60)
        print("Experiment 1: Error Decomposition Verification")
        print("=" * 60)
        
        N = 1000
        K_values = list(range(1, 21))
        
        config = HMFGConfig(N_vehicles=N, K_types=1)
        error_decomp = ErrorDecomposition(config)
        opt_gran = OptimalGranularity(config)
        
        disc_errors = []
        samp_errors = []
        total_errors = []
        
        for K in K_values:
            de = error_decomp.discretization_error(K)
            se = error_decomp.sampling_error(K, N)
            te = de + se
            
            disc_errors.append(de)
            samp_errors.append(se)
            total_errors.append(te)
            
            if verbose:
                print(f"  K={K:3d}: disc={de:.6f}, samp={se:.6f}, total={te:.6f}")
        
        K_star = opt_gran.K_star_continuous(N)
        E_star = opt_gran.minimum_error(N)
        
        if verbose:
            print(f"\n  K*(N={N}) = {K_star:.2f} (rounded: {round(K_star)})")
            print(f"  E*(N={N}) = {E_star:.6f}")
            print(f"  α = {config.alpha}, β = {config.beta}")
            print(f"  γ = α/(α+β) = {config.alpha/(config.alpha+config.beta):.4f}")
            print(f"  C_1 = {error_decomp.C_1:.4f}, C_2 = {error_decomp.C_2:.4f}")
        
        # Also compute Qiao bound for comparison (Remark 3)
        qiao_terms = [error_decomp.qiao_bound_term(K, N) for K in K_values]
        
        return {
            'N': N,
            'K_values': K_values,
            'discretization_errors': disc_errors,
            'sampling_errors': samp_errors,
            'total_errors': total_errors,
            'qiao_terms': qiao_terms,
            'K_star': K_star,
            'E_star': E_star,
            'C_1': error_decomp.C_1,
            'C_2': error_decomp.C_2,
            'alpha': config.alpha,
            'beta': config.beta
        }
    
    def experiment_2_optimal_K_scaling(self, verbose: bool = True) -> dict:
        """
        Experiment 2: Verify K*(N) = Θ(N^{1/3}) Scaling Law.
        
        Corollary 1: For (α, β) = (1/2, 1), K*(N) = Θ(N^{1/3}).
        
        Vary N from 50 to 50000, compute K*(N), fit γ.
        """
        print("\n" + "=" * 60)
        print("Experiment 2: K*(N) Scaling Law Verification")
        print("=" * 60)
        
        N_values = [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000]
        
        config = HMFGConfig(N_vehicles=1000)
        opt_gran = OptimalGranularity(config)
        
        result = opt_gran.scaling_law_verification(N_values)
        
        if verbose:
            print(f"\n  Theoretical γ = {result['gamma_theoretical']:.4f}")
            print(f"  Fitted γ = {result['gamma_fitted']:.4f}")
            print(f"  Error exponent (theoretical) = {result['error_exponent_theoretical']:.4f}")
            print(f"  Error exponent (fitted) = {result['error_exponent_fitted']:.4f}")
            print(f"\n  {'N':>8s} | {'K*(N)':>10s} | {'E*(N)':>12s} | {'N^(1/3)':>10s}")
            print(f"  {'-'*48}")
            for i, N in enumerate(N_values):
                print(f"  {N:8d} | {result['K_stars'][i]:10.2f} | "
                      f"{result['E_stars'][i]:12.6f} | {N**(1/3):10.2f}")
        
        # Verify uniqueness (proof of Theorem 2)
        uniqueness = opt_gran.verify_uniqueness(1000)
        if verbose:
            print(f"\n  Uniqueness verification (N=1000):")
            print(f"    h'(K*) > 0: {uniqueness['h_prime_positive']}")
            print(f"    Number of zero crossings: {uniqueness['num_zero_crossings']}")
            print(f"    Unique minimum: {uniqueness['unique_minimum']}")
        
        result['uniqueness'] = uniqueness
        return result
    
    def experiment_3_vary_N_compare_K(self, verbose: bool = True) -> dict:
        """
        Experiment 3: Vary N, compare K=K*(N) vs fixed-K baselines.
        
        Section VII protocol: "vary the vehicle count N and type count K;
        estimate ε_{N,K}; compare operating points at K ≈ K*(N) against
        fixed-K baselines (including homogeneous K=1)"
        """
        print("\n" + "=" * 60)
        print("Experiment 3: K=K*(N) vs Fixed-K Performance")
        print("=" * 60)
        
        N_values = [100, 200, 500, 1000, 2000, 5000, 10000]
        K_fixed_list = [1, 2, 3, 5, 10]
        
        results = {
            'N_values': N_values,
            'K_fixed_list': K_fixed_list,
            'errors_optimal': [],
            'errors_fixed': {K: [] for K in K_fixed_list},
            'K_star_values': []
        }
        
        config = HMFGConfig(N_vehicles=1000)
        error_decomp = ErrorDecomposition(config)
        opt_gran = OptimalGranularity(config)
        
        for N in N_values:
            # Optimal K
            K_star = opt_gran.K_star_integer(N)
            K_star = max(1, min(K_star, N))
            E_optimal = error_decomp.reduced_error(K_star, N)
            
            results['K_star_values'].append(K_star)
            results['errors_optimal'].append(E_optimal)
            
            if verbose:
                print(f"\n  N = {N:6d}: K* = {K_star:3d}, E* = {E_optimal:.6f}")
            
            # Fixed K baselines
            for K_fixed in K_fixed_list:
                if K_fixed <= N:
                    E_fixed = error_decomp.reduced_error(K_fixed, N)
                else:
                    E_fixed = np.inf
                results['errors_fixed'][K_fixed].append(E_fixed)
                
                if verbose:
                    gap = (E_fixed / E_optimal - 1) * 100 if E_optimal > 0 else np.inf
                    print(f"    K={K_fixed:2d}: E={E_fixed:.6f} (gap: {gap:+.1f}%)")
        
        return results
    
    def experiment_4_pdhg_convergence(self, verbose: bool = True) -> dict:
        """
        Experiment 4: PDHG Convergence Comparison.
        
        Compare:
        1. Homogeneous (K=1) with ξς < 1
        2. Heterogeneous with adaptive step (Eq. 34)
        3. Heterogeneous with fixed step
        
        Verify Theorem 3: convergence condition ξς < 1/(1 + C_H H_K)
        """
        print("\n" + "=" * 60)
        print("Experiment 4: PDHG Convergence Comparison")
        print("=" * 60)
        
        N = 500
        K_values = [1, 3, 5]
        max_iter = 1000
        
        results = {
            'N': N,
            'K_values': K_values,
            'convergence_histories': {}
        }
        
        for K in K_values:
            print(f"\n  K = {K}:")
            
            # Configure
            config = HMFGConfig(
                N_vehicles=N, K_types=K,
                K_max_iter=max_iter,
                epsilon_tol=1e-4,
                v2x=V2XConfig(N_q=50, N_t=50)
            )
            
            # Generate initial distributions
            rho_0 = generate_type_distributions(config)
            
            # --- Adaptive step solver ---
            solver_adaptive = HeterogeneousPDHG(config, use_adaptive_step=True)
            _, history_adaptive = solver_adaptive.solve(rho_0, verbose=False)
            
            print(f"    Adaptive: {history_adaptive.iterations} iters, "
                  f"final res = {history_adaptive.residuals[-1]:.2e}, "
                  f"time = {history_adaptive.wall_times[-1]:.2f}s")
            
            # --- Fixed step solver ---
            solver_fixed = HeterogeneousPDHG(config, use_adaptive_step=False)
            _, history_fixed = solver_fixed.solve(rho_0, verbose=False)
            
            print(f"    Fixed:    {history_fixed.iterations} iters, "
                  f"final res = {history_fixed.residuals[-1]:.2e}, "
                  f"time = {history_fixed.wall_times[-1]:.2f}s")
            
            # Verify step size condition
            if len(history_adaptive.H_K_values) > 0:
                H_K_final = history_adaptive.H_K_values[-1]
                xi_final = history_adaptive.step_sizes_xi[-1]
                vs_final = history_adaptive.step_sizes_varsigma[-1]
                
                condition = solver_adaptive.verify_step_size_condition(
                    H_K_final, xi_final, vs_final
                )
                print(f"    Step condition satisfied: {condition['condition_satisfied']}")
                print(f"    ξς = {condition['product']:.6f} < {condition['bound']:.6f}")
            
            results['convergence_histories'][K] = {
                'adaptive': {
                    'iterations': history_adaptive.iterations,
                    'residuals': history_adaptive.residuals,
                    'H_K_values': history_adaptive.H_K_values,
                    'step_sizes_xi': history_adaptive.step_sizes_xi,
                    'wall_times': history_adaptive.wall_times
                },
                'fixed': {
                    'iterations': history_fixed.iterations,
                    'residuals': history_fixed.residuals,
                    'H_K_values': history_fixed.H_K_values,
                    'step_sizes_xi': history_fixed.step_sizes_xi,
                    'wall_times': history_fixed.wall_times
                }
            }
        
        return results
    
    def experiment_5_heterogeneity_level(self, verbose: bool = True) -> dict:
        """
        Experiment 5: Vary Heterogeneity Level.
        
        Section VII: "A second axis varies cross-type heterogeneity 
        (e.g., dispersion of type weights) to relate H_K and K* 
        to Proposition 1."
        
        Proposition 1 (Eq. 19): K*(N; H_∞) ∝ H_∞^{1/(α+β)}
        """
        print("\n" + "=" * 60)
        print("Experiment 5: Heterogeneity Level Effects")
        print("=" * 60)
        
        N = 1000
        K = 5
        het_scales = [0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
        
        results = {
            'N': N,
            'K': K,
            'het_scales': het_scales,
            'H_K_values': [],
            'K_star_adjusted': [],
            'errors_at_K': [],
            'errors_at_K_star': []
        }
        
        config = HMFGConfig(N_vehicles=N, K_types=K)
        opt_gran = OptimalGranularity(config)
        error_decomp = ErrorDecomposition(config)
        het_measure = HeterogeneityMeasure(config)
        
        for scale in het_scales:
            # Generate distributions with varying heterogeneity
            rho_0 = generate_type_distributions(config, het_scale=scale)
            
            # Compute H_K
            H_K = het_measure.compute_H_K(rho_0)
            results['H_K_values'].append(H_K)
            
            # Heterogeneity-adjusted K* (Proposition 1)
            K_star_adj = opt_gran.K_star_heterogeneity_adjusted(
                N, H_K, C_1_bar=error_decomp.C_1
            )
            K_star_adj = max(1, K_star_adj)
            results['K_star_adjusted'].append(K_star_adj)
            
            # Error at fixed K
            E_at_K = error_decomp.reduced_error(K, N)
            results['errors_at_K'].append(E_at_K)
            
            # Error at adjusted K*
            K_star_int = max(1, round(K_star_adj))
            E_at_K_star = error_decomp.reduced_error(K_star_int, N)
            results['errors_at_K_star'].append(E_at_K_star)
            
            if verbose:
                print(f"  scale={scale:.1f}: H_K={H_K:.4f}, "
                      f"K*_adj={K_star_adj:.2f}, "
                      f"E(K={K})={E_at_K:.6f}, "
                      f"E(K*={K_star_int})={E_at_K_star:.6f}")
        
        return results
    
    def experiment_6_unbalanced_fleets(self, verbose: bool = True) -> dict:
        """
        Experiment 6: Unbalanced Fleet Compositions.
        
        Corollary 3 (Eq. 24): For 70%/20%/10% fleet with λ_min = 0.1,
        K*(N, 0.1) ≈ 0.464 · (βC_1/(αC_2))^{1/3} · N^{1/3}
        
        Proposition 2: Skewed fleets use roughly half as many types.
        """
        print("\n" + "=" * 60)
        print("Experiment 6: Unbalanced Fleet Compositions")
        print("=" * 60)
        
        N = 1000
        K = 3
        
        fleet_compositions = [
            ([1/3, 1/3, 1/3], "Balanced"),
            ([0.5, 0.3, 0.2], "Moderate skew"),
            ([0.7, 0.2, 0.1], "70/20/10 (Remark 9)"),
            ([0.9, 0.05, 0.05], "Highly skewed"),
        ]
        
        results = {
            'N': N,
            'K': K,
            'compositions': [],
            'lambda_min': [],
            'K_star_balanced': [],
            'K_star_unbalanced': [],
            'errors_balanced': [],
            'errors_unbalanced': [],
            'reduction_factor': []
        }
        
        config = HMFGConfig(N_vehicles=N, K_types=K)
        opt_gran = OptimalGranularity(config)
        error_decomp = ErrorDecomposition(config)
        
        for lambdas, desc in fleet_compositions:
            lam_min = min(lambdas)
            
            # Balanced K*
            K_star_bal = opt_gran.K_star_continuous(N)
            
            # Unbalanced K* (Corollary 3, Eq. 23)
            K_star_unbal = opt_gran.K_star_unbalanced(N, lam_min)
            
            # Errors
            E_bal = error_decomp.reduced_error(max(1, round(K_star_bal)), N)
            E_unbal = error_decomp.reduced_error_unbalanced(
                max(1, round(K_star_unbal)), N, lam_min
            )
            
            # Reduction factor: (λ_min)^{1/3}
            reduction = lam_min ** (1.0 / 3.0)
            
            results['compositions'].append(desc)
            results['lambda_min'].append(lam_min)
            results['K_star_balanced'].append(K_star_bal)
            results['K_star_unbalanced'].append(K_star_unbal)
            results['errors_balanced'].append(E_bal)
            results['errors_unbalanced'].append(E_unbal)
            results['reduction_factor'].append(reduction)
            
            if verbose:
                print(f"\n  {desc} (λ = {lambdas}):")
                print(f"    λ_min = {lam_min:.3f}")
                print(f"    K*_balanced = {K_star_bal:.2f}")
                print(f"    K*_unbalanced = {K_star_unbal:.2f}")
                print(f"    Reduction factor = (λ_min)^(1/3) = {reduction:.3f}")
                print(f"    K*_unbal / K*_bal = {K_star_unbal/K_star_bal:.3f}")
        
        return results
    
    def experiment_7_empirical_rates(self, verbose: bool = True) -> dict:
        """
        Experiment 7: Verify Empirical Wasserstein Rate (Lemma 2).
        
        Lemma 2(ii): E[W_2(μ_n, μ)] ≤ C_2^{emp} · n^{-1/2}
        
        Verify by sampling and fitting the exponent α.
        """
        print("\n" + "=" * 60)
        print("Experiment 7: Empirical Wasserstein Rate Verification")
        print("=" * 60)
        
        n_values = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
        n_trials = 200
        
        verifier = EmpiricalRateVerifier(Q_max=10.0, N_q=200)
        
        # Test for multiple θ values
        theta_values = [0.0, 0.25, 0.5, 0.75, 1.0]
        
        results = {
            'n_values': n_values,
            'theta_values': theta_values,
            'rates': {}
        }
        
        for theta in theta_values:
            n_arr, errors = verifier.verify_rate(n_values, n_trials, theta)
            alpha_hat, C_hat = verifier.fit_rate_exponent(n_arr, errors)
            
            results['rates'][theta] = {
                'errors': errors.tolist(),
                'alpha_fitted': alpha_hat,
                'C_fitted': C_hat
            }
            
            if verbose:
                print(f"\n  θ = {theta:.2f}:")
                print(f"    Fitted α = {alpha_hat:.4f} (theoretical: 0.5)")
                print(f"    Fitted C = {C_hat:.4f}")
                print(f"    Errors: {[f'{e:.4f}' for e in errors[:5]]}...")
        
        return results
    
    def _save_results(self):
        """Save results to JSON (numpy arrays converted)."""
        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            # numpy scalar types (np.bool_, np.int64, np.float64, ...) are not
            # JSON-serializable; .item() yields native Python bool/int/float/complex
            if isinstance(obj, np.generic):
                return obj.item()
            if isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [convert(v) for v in obj]
            return obj
        
        filepath = os.path.join(self.output_dir, "results.json")
        with open(filepath, 'w') as f:
            json.dump(convert(self.results), f, indent=2)
        print(f"\nResults saved to {filepath}")
        self._merge_hmfg_into_ieee_meta(filepath, convert(self.results))

    def _merge_hmfg_into_ieee_meta(self, results_json_path: str, converted_results: Any) -> None:
        """Merge numerical experiment results into code/results/ieee_figures_meta.json."""
        code_results = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "results"))
        ieee_path = os.path.join(code_results, "ieee_figures_meta.json")
        os.makedirs(code_results, exist_ok=True)

        payload: Optional[Dict] = None
        if os.path.isfile(ieee_path):
            try:
                with open(ieee_path, encoding="utf-8") as f:
                    payload = json.load(f)
            except json.JSONDecodeError:
                payload = None
        if not isinstance(payload, dict):
            payload = {
                "schema_version": 2,
                "ieee_figure_suite": {},
                "figure_file_index": [],
                "bundled_json_exports": {},
            }
        if "bundled_json_exports" not in payload or not isinstance(payload["bundled_json_exports"], dict):
            payload["bundled_json_exports"] = {}

        payload["bundled_json_exports"]["hmfg_experiments_results_json"] = {
            "source_path": os.path.abspath(results_json_path),
            "data": converted_results,
        }
        payload["hmfg_results_merged_at_utc"] = datetime.now(timezone.utc).isoformat()
        payload["results_file"] = os.path.abspath(ieee_path)

        with open(ieee_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"HMFG results merged into {ieee_path}")
