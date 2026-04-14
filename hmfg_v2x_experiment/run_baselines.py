"""
Run all baseline algorithms and compare with proposed HMFG.

Experiments follow the protocol in Section VII of the main paper [1]:
- Vary N and K
- Compare ε-Nash error
- Compare computation time
- Compare convergence
"""

import numpy as np
import time
import json
import os
import matplotlib.pyplot as plt

from config import ExperimentConfig, V2XConfig
from baseline_gprox_pdhg import HomogeneousGProxPDHG
from baseline_smfg import StackelbergMFG
from baseline_hmf_marl import HMF_MARL
from baseline_mtmf_marl import MTMF_MARL


def generate_initial_distribution(q_grid, Q_max, theta=0.5):
    """Generate Gaussian initial distribution."""
    mean_q = (1.0 + 3.0 * theta) * Q_max / 10.0
    std_q = Q_max / 10.0
    rho = np.exp(-0.5 * ((q_grid - mean_q) / std_q)**2)
    dq = q_grid[1] - q_grid[0]
    rho /= np.sum(rho) * dq
    return rho


def run_all_baselines(config: ExperimentConfig = None, verbose: bool = True):
    """Run all 4 baselines and collect results."""
    
    if config is None:
        config = ExperimentConfig(
            v2x=V2XConfig(N_q=50, N_t=50),
            N_vehicles=200,
            K_types=3,
            max_iter=1000,
            n_episodes=500,
            n_steps=50
        )
    
    np.random.seed(42)
    results = {}
    
    rho_0 = generate_initial_distribution(
        config.v2x.q_grid, config.v2x.Q_max, theta=0.5
    )
    
    # ============================================================
    # Baseline 1: Homogeneous G-prox PDHG [Kang et al., 2023]
    # ============================================================
    print("\n" + "=" * 70)
    print("RUNNING BASELINE 1: Homogeneous G-prox PDHG [Kang et al.]")
    print("  Reference: IEEE Trans. Veh. Technol., 2023")
    print("  K=1 (all vehicles identical)")
    print("=" * 70)
    
    solver1 = HomogeneousGProxPDHG(config)
    results['baseline1_gprox'] = solver1.solve(rho_0, verbose=verbose)
    
    # ============================================================
    # Baseline 2: Stackelberg MFG [Wang et al., 2023]
    # ============================================================
    print("\n" + "=" * 70)
    print("RUNNING BASELINE 2: Stackelberg MFG [Wang et al.]")
    print("  Reference: IEEE JSTSP, 2023")
    print("  Two-layer: Leaders (MEC) + Followers (vehicles)")
    print("=" * 70)
    
    solver2 = StackelbergMFG(config)
    results['baseline2_smfg'] = solver2.solve(rho_0, verbose=verbose)
    
    # ============================================================
    # Baseline 3: HMF-MARL [Zhang et al., 2022]
    # ============================================================
    print("\n" + "=" * 70)
    print("RUNNING BASELINE 3: HMF-MARL [Zhang et al.]")
    print("  Reference: IEEE VTC Fall, 2022")
    print("  K=2 types (fixed, no theoretical justification)")
    print("=" * 70)
    
    solver3 = HMF_MARL(config)
    results['baseline3_hmf_marl'] = solver3.solve(verbose=verbose)
    
    # ============================================================
    # Baseline 4: MTMF-MARL [Xu et al., 2025]
    # ============================================================
    print("\n" + "=" * 70)
    print("RUNNING BASELINE 4: MTMF-MARL [Xu et al.]")
    print("  Reference: IEEE Trans. ITS, 2025")
    print(f"  K={config.K_types} types (fixed)")
    print("=" * 70)
    
    solver4 = MTMF_MARL(config)
    results['baseline4_mtmf_marl'] = solver4.solve(verbose=verbose)
    
    # ============================================================
    # Summary
    # ============================================================
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'Method':<40s} {'K':>3s} {'Time (s)':>10s} {'Metric':>15s}")
    print("-" * 70)
    
    for key, res in results.items():
        method = res['method']
        K = res['K']
        t = res['total_time']
        
        if 'total_cost' in res:
            metric = f"Cost={res['total_cost']:.4f}"
        elif 'final_avg_reward' in res:
            metric = f"Reward={res['final_avg_reward']:.4f}"
        elif 'follower_cost' in res:
            metric = f"FCost={res['follower_cost']:.4f}"
        else:
            metric = "N/A"
        
        print(f"{method:<40s} {K:>3d} {t:>10.2f} {metric:>15s}")
    
    return results


def plot_comparison(results: dict, save_dir: str = "results/figures"):
    """Generate comparison plots."""
    os.makedirs(save_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: PDHG convergence (Baselines 1 & 2)
    ax = axes[0, 0]
    if 'baseline1_gprox' in results:
        h = results['baseline1_gprox']['history']
        ax.semilogy(h['hjb_residuals'], label='HJB (G-prox PDHG)', linewidth=1.5)
        ax.semilogy(h['fpk_residuals'], label='FPK (G-prox PDHG)', linewidth=1.5, linestyle='--')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Residual')
    ax.set_title('Baseline 1: G-prox PDHG Convergence [Kang et al.]')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: SMFG convergence
    ax = axes[0, 1]
    if 'baseline2_smfg' in results:
        h = results['baseline2_smfg']['history']
        ax.plot(h['follower_costs'], label='Follower Cost', linewidth=1.5)
        ax2 = ax.twinx()
        ax2.plot(h['prices'], label='Avg Price', color='orange', linewidth=1.5)
        ax2.set_ylabel('Price', color='orange')
    ax.set_xlabel('Outer Iteration')
    ax.set_ylabel('Follower Cost')
    ax.set_title('Baseline 2: SMFG Convergence [Wang et al.]')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: HMF-MARL training
    ax = axes[1, 0]
    if 'baseline3_hmf_marl' in results:
        rewards = results['baseline3_hmf_marl']['history']['episode_rewards']
        # Smoothed
        window = min(50, len(rewards) // 5)
        if window > 1:
            smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
            ax.plot(smoothed, label='HMF-MARL (K=2)', linewidth=1.5)
        else:
            ax.plot(rewards, label='HMF-MARL (K=2)', linewidth=1.5)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Average Reward')
    ax.set_title('Baseline 3: HMF-MARL Training [Zhang et al.]')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: MTMF-MARL training
    ax = axes[1, 1]
    if 'baseline4_mtmf_marl' in results:
        rewards = results['baseline4_mtmf_marl']['history']['episode_rewards']
        window = min(50, len(rewards) // 5)
        if window > 1:
            smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
            ax.plot(smoothed, label=f'MTMF-MARL (K={results["baseline4_mtmf_marl"]["K"]})', 
                   linewidth=1.5)
        else:
            ax.plot(rewards, label='MTMF-MARL', linewidth=1.5)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Average Reward')
    ax.set_title('Baseline 4: MTMF-MARL Training [Xu et al.]')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    fig.suptitle('Baseline Algorithm Comparison', fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, 'baseline_comparison.png'), 
                bbox_inches='tight', dpi=150)
    plt.close(fig)
    
    print(f"\nFigures saved to {save_dir}/")


if __name__ == '__main__':
    print("""
╔══════════════════════════════════════════════════════════════╗
║   HMFG V2X: Baseline Algorithm Comparison                  ║
╠══════════════════════════════════════════════════════════════╣
║  Baseline 1: G-prox PDHG (K=1)    [Kang et al., TVT 2023] ║
║  Baseline 2: Stackelberg MFG       [Wang et al., JSTSP 2023]║
║  Baseline 3: HMF-MARL (K=2)       [Zhang et al., VTC 2022] ║
║  Baseline 4: MTMF-MARL (K≥2)      [Xu et al., TITS 2025]  ║
╚══════════════════════════════════════════════════════════════╝
""")
    
    # Quick config for demonstration
    config = ExperimentConfig(
        v2x=V2XConfig(N_q=40, N_t=40),
        N_vehicles=100,
        K_types=3,
        max_iter=500,
        n_episodes=300,
        n_steps=30
    )
    
    results = run_all_baselines(config, verbose=True)
    plot_comparison(results)
