"""
Main entry point for HMFG V2X Experiments.

Paper: "Heterogeneous Mean Field Game Framework for 
        LEO Satellite-Assisted V2X Networks"

Usage:
    python main.py                   # Run all experiments
    python main.py --exp 1           # Run specific experiment
    python main.py --exp 1 2 3       # Run multiple experiments
    python main.py --plot-only       # Only generate plots from saved results
    python main.py --quick           # Quick mode (reduced parameters)
    python main.py --ieee-figures    # IEEE TMC theory figures (parent code/run_experiments.py)
"""

import argparse
import sys
import os
import importlib.util
import json
import numpy as np
import time

from config import HMFGConfig, V2XConfig
from experiments import ExperimentRunner
from visualization import Visualizer


def parse_args():
    parser = argparse.ArgumentParser(
        description='HMFG V2X Numerical Experiments'
    )
    parser.add_argument('--exp', type=int, nargs='+', default=None,
                        help='Experiment numbers to run (1-7). Default: all')
    parser.add_argument('--output-dir', type=str, default='results',
                        help='Output directory for results')
    parser.add_argument('--plot-only', action='store_true',
                        help='Only generate plots from existing results')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode with reduced parameters')
    parser.add_argument('--no-plot', action='store_true',
                        help='Skip plot generation')
    parser.add_argument('--verbose', action='store_true', default=True,
                        help='Verbose output')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--baselines', action='store_true',
                        help='Run four literature baselines (see run_baselines.py / code/improve.md)')
    parser.add_argument('--no-baseline-plot', action='store_true',
                        help='With --baselines: skip saving comparison figure')
    parser.add_argument('--ieee-figures', action='store_true',
                        help='Generate IEEE TMC-style theory figures (see code/improve.md, code/run_experiments.py)')
    return parser.parse_args()


def print_paper_summary():
    """Print summary of the paper's main results being verified."""
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║     Heterogeneous Mean Field Game Framework for V2X Networks       ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                    ║
║  Key Theoretical Results:                                          ║
║                                                                    ║
║  1. Heterogeneity Measure (Definition 1, Eq. 8):                   ║
║     H_K(ρ) = avg pairwise W_2 distance                            ║
║                                                                    ║
║  2. Error Decomposition (Theorem 1, Eq. 14):                       ║
║     ε_{N,K} ≤ C_1·K^{-β} + C_2·(K/N)^α + C_3·δ^{1/2}            ║
║                                                                    ║
║  3. Optimal Granularity (Theorem 2, Eq. 16):                       ║
║     K*(N) = Θ(N^γ), γ = α/(α+β)                                   ║
║     For 1D V2X: K*(N) = Θ(N^{1/3})  [Corollary 1]                 ║
║                                                                    ║
║  4. PDHG Convergence (Theorem 3, Eq. 32):                          ║
║     ξς < 1/(1 + C_H · H_K(ρ))                                     ║
║                                                                    ║
║  5. Complexity: O(K² · N_q · N_t), independent of N               ║
║                                                                    ║
╚══════════════════════════════════════════════════════════════════════╝
""")


def main():
    args = parse_args()
    
    # Set random seed for reproducibility
    np.random.seed(args.seed)
    
    if args.ieee_figures:
        ieee_path = os.path.normpath(
            os.path.join(os.path.dirname(__file__), '..', 'run_experiments.py')
        )
        if not os.path.isfile(ieee_path):
            print(f"Error: {ieee_path} not found.", file=sys.stderr)
            sys.exit(1)
        spec = importlib.util.spec_from_file_location('run_experiments_ieee', ieee_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.main()
        return
    
    if args.baselines:
        from config import ExperimentConfig, V2XConfig
        from run_baselines import run_all_baselines, plot_comparison
        
        if args.quick:
            bcfg = ExperimentConfig(
                v2x=V2XConfig(N_q=30, N_t=30),
                N_vehicles=80,
                K_types=3,
                max_iter=200,
                n_episodes=120,
                n_steps=25,
                smfg_outer_iter=12,
                smfg_follower_iter=120,
                smfg_leader_iter=60,
            )
        else:
            bcfg = ExperimentConfig(
                v2x=V2XConfig(N_q=40, N_t=40),
                N_vehicles=100,
                K_types=3,
                max_iter=500,
                n_episodes=300,
                n_steps=30,
            )
        os.makedirs(args.output_dir, exist_ok=True)
        results = run_all_baselines(bcfg, verbose=args.verbose)
        if not args.no_baseline_plot:
            plot_comparison(results, save_dir=os.path.join(args.output_dir, 'figures'))
        return
    
    print_paper_summary()
    
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    if args.plot_only:
        # Load existing results and plot
        results_file = os.path.join(output_dir, 'results.json')
        if not os.path.exists(results_file):
            print(f"Error: {results_file} not found. Run experiments first.")
            sys.exit(1)
        
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        viz = Visualizer(os.path.join(output_dir, 'figures'))
        viz.plot_all(results)
        return
    
    # Initialize runner
    runner = ExperimentRunner(output_dir)
    
    start_time = time.time()
    
    # Run selected or all experiments
    if args.exp is not None:
        exp_map = {
            1: ('exp1', runner.experiment_1_error_decomposition),
            2: ('exp2', runner.experiment_2_optimal_K_scaling),
            3: ('exp3', runner.experiment_3_vary_N_compare_K),
            4: ('exp4', runner.experiment_4_pdhg_convergence),
            5: ('exp5', runner.experiment_5_heterogeneity_level),
            6: ('exp6', runner.experiment_6_unbalanced_fleets),
            7: ('exp7', runner.experiment_7_empirical_rates),
        }
        
        for exp_num in args.exp:
            if exp_num in exp_map:
                key, func = exp_map[exp_num]
                runner.results[key] = func(args.verbose)
            else:
                print(f"Warning: Experiment {exp_num} not found (valid: 1-7)")
    else:
        # Run all
        runner.run_all(args.verbose)
    
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Total experiment time: {total_time:.1f}s")
    print(f"{'='*60}")
    
    # Generate plots
    if not args.no_plot:
        print("\nGenerating plots...")
        viz = Visualizer(os.path.join(output_dir, 'figures'))
        viz.plot_all(runner.results)
        
        # Additional plot
        viz.plot_error_landscape_3d()
    
    # Print key results summary
    print_results_summary(runner.results)


def print_results_summary(results: dict):
    """Print summary of key numerical findings."""
    print("\n" + "=" * 60)
    print("KEY RESULTS SUMMARY")
    print("=" * 60)
    
    if 'exp2' in results:
        data = results['exp2']
        print(f"\n  Scaling Law Verification (Corollary 1):")
        print(f"    Theoretical γ = {data.get('gamma_theoretical', 'N/A')}")
        print(f"    Fitted γ = {data.get('gamma_fitted', 'N/A'):.4f}")
        print(f"    → K*(N) = Θ(N^{{{data.get('gamma_fitted', 0):.3f}}})")
    
    if 'exp1' in results:
        data = results['exp1']
        print(f"\n  Error Decomposition (Theorem 1):")
        print(f"    K*(N={data['N']}) = {data['K_star']:.2f}")
        print(f"    C_1 = {data['C_1']:.4f}, C_2 = {data['C_2']:.4f}")
    
    if 'exp7' in results:
        data = results['exp7']
        alphas = []
        for theta, rdata in data['rates'].items():
            alphas.append(rdata['alpha_fitted'])
        print(f"\n  Empirical Wasserstein Rate (Lemma 2):")
        print(f"    Mean fitted α = {np.mean(alphas):.4f} (theoretical: 0.500)")
    
    if 'exp6' in results:
        data = results['exp6']
        print(f"\n  Unbalanced Fleet Effect (Corollary 3):")
        for i, comp in enumerate(data['compositions']):
            print(f"    {comp}: K*_unbal/K*_bal = "
                  f"{data['K_star_unbalanced'][i]/data['K_star_balanced'][i]:.3f}")
    
    print("\n" + "=" * 60)


if __name__ == '__main__':
    main()
