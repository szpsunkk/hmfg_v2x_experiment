"""
Visualization for HMFG V2X Experiments.
Generates all plots corresponding to the paper's results.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from typing import Dict, Optional
import os

# Use non-interactive backend if needed
matplotlib.rcParams['font.size'] = 12
matplotlib.rcParams['figure.figsize'] = (8, 6)
matplotlib.rcParams['figure.dpi'] = 150
matplotlib.rcParams['axes.grid'] = True
matplotlib.rcParams['grid.alpha'] = 0.3


class Visualizer:
    """Generate publication-quality plots for all experiments."""
    
    def __init__(self, output_dir: str = "results/figures"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Color scheme
        self.colors = {
            'disc': '#1f77b4',    # Blue - discretization
            'samp': '#ff7f0e',    # Orange - sampling
            'total': '#2ca02c',   # Green - total
            'optimal': '#d62728', # Red - optimal
            'baseline': '#9467bd', # Purple
            'adaptive': '#1f77b4',
            'fixed': '#ff7f0e',
        }
    
    def plot_all(self, results: Dict):
        """Generate all plots."""
        if 'exp1' in results:
            self.plot_error_decomposition(results['exp1'])
        if 'exp2' in results:
            self.plot_scaling_law(results['exp2'])
        if 'exp3' in results:
            self.plot_K_comparison(results['exp3'])
        if 'exp4' in results:
            self.plot_pdhg_convergence(results['exp4'])
        if 'exp5' in results:
            self.plot_heterogeneity_effects(results['exp5'])
        if 'exp6' in results:
            self.plot_unbalanced_fleets(results['exp6'])
        if 'exp7' in results:
            self.plot_empirical_rates(results['exp7'])
        
        print(f"\nAll figures saved to {self.output_dir}/")
    
    def plot_error_decomposition(self, data: dict):
        """
        Plot error decomposition from Theorem 1.
        Shows C_1 K^{-β}, C_2 (K/N)^α, and total error.
        """
        fig, ax = plt.subplots(1, 1, figsize=(10, 7))
        
        K = np.array(data['K_values'])
        disc = np.array(data['discretization_errors'])
        samp = np.array(data['sampling_errors'])
        total = np.array(data['total_errors'])
        K_star = data['K_star']
        
        ax.plot(K, disc, 'o-', color=self.colors['disc'], linewidth=2, 
                markersize=6, label=r'$C_1 K^{-\beta}$ (discretization)')
        ax.plot(K, samp, 's-', color=self.colors['samp'], linewidth=2, 
                markersize=6, label=r'$C_2 (K/N)^{\alpha}$ (sampling)')
        ax.plot(K, total, 'D-', color=self.colors['total'], linewidth=2.5, 
                markersize=7, label=r'$\varepsilon_{N,K}$ (total)')
        
        # Mark K*
        ax.axvline(x=K_star, color=self.colors['optimal'], linestyle='--', 
                    linewidth=2, alpha=0.7, label=f'$K^*(N={data["N"]}) = {K_star:.1f}$')
        
        # Also plot Qiao bound term for comparison
        qiao = np.array(data['qiao_terms'])
        ax.plot(K, qiao, '^--', color='gray', linewidth=1.5, markersize=5, 
                alpha=0.6, label=r'$K^2/N^3$ (Qiao [8] term)')
        
        ax.set_xlabel(r'Number of Types $K$', fontsize=14)
        ax.set_ylabel(r'$\varepsilon$-Nash Error Bound', fontsize=14)
        ax.set_title(f'Error Decomposition (Theorem 1, $N={data["N"]}$, '
                     f'$\\alpha={data["alpha"]}$, $\\beta={data["beta"]}$)', fontsize=14)
        ax.legend(fontsize=11, loc='upper right')
        ax.set_yscale('log')
        ax.set_xlim([0.5, max(K) + 0.5])
        
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'fig1_error_decomposition.pdf'), 
                    bbox_inches='tight')
        fig.savefig(os.path.join(self.output_dir, 'fig1_error_decomposition.png'), 
                    bbox_inches='tight')
        plt.close(fig)
    
    def plot_scaling_law(self, data: dict):
        """
        Plot K*(N) = Θ(N^{1/3}) scaling law verification.
        Log-log plot of K* vs N with fitted and theoretical slopes.
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        N = np.array(data['N_values'])
        K_star = np.array(data['K_stars'])
        E_star = np.array(data['E_stars'])
        gamma_th = data['gamma_theoretical']
        gamma_fit = data['gamma_fitted']
        
        # Left: K*(N) vs N
        ax1 = axes[0]
        ax1.loglog(N, K_star, 'o-', color=self.colors['optimal'], linewidth=2, 
                   markersize=8, label=f'$K^*(N)$ (computed)')
        
        # Theoretical reference line
        C_ref = K_star[len(K_star)//2] / N[len(N)//2]**gamma_th
        ax1.loglog(N, C_ref * N**gamma_th, '--', color='gray', linewidth=2, 
                   label=f'$N^{{{gamma_th:.3f}}}$ (theory: $\\gamma={gamma_th:.3f}$)')
        
        # Fitted line
        C_fit = K_star[len(K_star)//2] / N[len(N)//2]**gamma_fit
        ax1.loglog(N, C_fit * N**gamma_fit, ':', color=self.colors['baseline'], 
                   linewidth=2, label=f'$N^{{{gamma_fit:.3f}}}$ (fitted)')
        
        ax1.set_xlabel(r'Fleet Size $N$', fontsize=14)
        ax1.set_ylabel(r'$K^*(N)$', fontsize=14)
        ax1.set_title(r'Optimal Type Granularity $K^*(N)$', fontsize=14)
        ax1.legend(fontsize=11)
        
        # Right: E*(N) vs N
        ax2 = axes[1]
        err_exp_th = data['error_exponent_theoretical']
        err_exp_fit = data['error_exponent_fitted']
        
        ax2.loglog(N, E_star, 's-', color=self.colors['total'], linewidth=2, 
                   markersize=8, label=r'$\mathcal{E}(N, K^*(N))$')
        
        C_ref2 = E_star[len(E_star)//2] / N[len(N)//2]**err_exp_th
        ax2.loglog(N, C_ref2 * N**err_exp_th, '--', color='gray', linewidth=2, 
                   label=f'$N^{{{err_exp_th:.3f}}}$ (theory)')
        
        ax2.set_xlabel(r'Fleet Size $N$', fontsize=14)
        ax2.set_ylabel(r'Minimum Error $\mathcal{E}^*$', fontsize=14)
        ax2.set_title(r'Minimum Error Scaling (Eq. 17)', fontsize=14)
        ax2.legend(fontsize=11)
        
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'fig2_scaling_law.pdf'), 
                    bbox_inches='tight')
        fig.savefig(os.path.join(self.output_dir, 'fig2_scaling_law.png'), 
                    bbox_inches='tight')
        plt.close(fig)
    
    def plot_K_comparison(self, data: dict):
        """
        Plot performance comparison: K=K*(N) vs fixed-K baselines.
        """
        fig, ax = plt.subplots(1, 1, figsize=(10, 7))
        
        N_values = np.array(data['N_values'])
        errors_opt = np.array(data['errors_optimal'])
        
        ax.loglog(N_values, errors_opt, 'D-', color=self.colors['optimal'], 
                  linewidth=2.5, markersize=8, label=r'$K = K^*(N)$ (Theorem 2)')
        
        markers = ['o', 's', '^', 'v', '<']
        colors = plt.cm.tab10(np.linspace(0.3, 0.9, len(data['K_fixed_list'])))
        
        for i, K_fixed in enumerate(data['K_fixed_list']):
            errors = np.array(data['errors_fixed'][str(K_fixed)] 
                              if str(K_fixed) in data['errors_fixed'] 
                              else data['errors_fixed'][K_fixed])
            valid = np.isfinite(errors)
            ax.loglog(N_values[valid], errors[valid], f'{markers[i%len(markers)]}--', 
                      color=colors[i], linewidth=1.5, markersize=6, 
                      label=f'$K = {K_fixed}$ (fixed)')
        
        ax.set_xlabel(r'Fleet Size $N$', fontsize=14)
        ax.set_ylabel(r'$\varepsilon$-Nash Error', fontsize=14)
        ax.set_title(r'$K = K^*(N)$ vs Fixed-$K$ Baselines', fontsize=14)
        ax.legend(fontsize=11)
        
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'fig3_K_comparison.pdf'), 
                    bbox_inches='tight')
        fig.savefig(os.path.join(self.output_dir, 'fig3_K_comparison.png'), 
                    bbox_inches='tight')
        plt.close(fig)
    
    def plot_pdhg_convergence(self, data: dict):
        """
        Plot PDHG convergence: adaptive vs fixed step sizes.
        """
        K_values = data['K_values']
        n_plots = len(K_values)
        
        fig, axes = plt.subplots(1, n_plots, figsize=(5*n_plots, 5))
        if n_plots == 1:
            axes = [axes]
        
        for i, K in enumerate(K_values):
            ax = axes[i]
            hist = data['convergence_histories']
            K_key = str(K) if str(K) in hist else K
            
            if K_key in hist:
                h = hist[K_key]
                
                # Adaptive
                res_adapt = np.array(h['adaptive']['residuals'])
                ax.semilogy(range(1, len(res_adapt)+1), res_adapt, '-', 
                           color=self.colors['adaptive'], linewidth=1.5, 
                           label='Adaptive step')
                
                # Fixed
                res_fixed = np.array(h['fixed']['residuals'])
                ax.semilogy(range(1, len(res_fixed)+1), res_fixed, '--', 
                           color=self.colors['fixed'], linewidth=1.5, 
                           label='Fixed step')
            
            ax.set_xlabel('Iteration', fontsize=12)
            ax.set_ylabel('HJB Residual', fontsize=12)
            ax.set_title(f'$K = {K}$', fontsize=13)
            ax.legend(fontsize=10)
        
        fig.suptitle('PDHG Convergence: Adaptive vs Fixed Step Size (Theorem 3)', 
                     fontsize=14, y=1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'fig4_pdhg_convergence.pdf'), 
                    bbox_inches='tight')
        fig.savefig(os.path.join(self.output_dir, 'fig4_pdhg_convergence.png'), 
                    bbox_inches='tight')
        plt.close(fig)
    
    def plot_heterogeneity_effects(self, data: dict):
        """
        Plot heterogeneity level effects (Proposition 1).
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        scales = np.array(data['het_scales'])
        H_K = np.array(data['H_K_values'])
        K_star_adj = np.array(data['K_star_adjusted'])
        
        # Left: H_K vs heterogeneity scale
        ax1 = axes[0]
        ax1.plot(scales, H_K, 'o-', color=self.colors['disc'], linewidth=2, markersize=8)
        ax1.set_xlabel('Heterogeneity Scale', fontsize=14)
        ax1.set_ylabel(r'$H_K(\rho_0)$', fontsize=14)
        ax1.set_title(r'Heterogeneity Measure $H_K$ (Definition 1)', fontsize=14)
        
        # Right: Adjusted K* vs H_K
        ax2 = axes[1]
        ax2.plot(H_K, K_star_adj, 's-', color=self.colors['optimal'], 
                linewidth=2, markersize=8, label=r'$K^*(N; H_\infty)$ (Proposition 1)')
        ax2.axhline(y=data['K'], color='gray', linestyle='--', linewidth=1.5, 
                    label=f'$K = {data["K"]}$ (fixed)')
        ax2.set_xlabel(r'$H_K(\rho_0)$', fontsize=14)
        ax2.set_ylabel(r'Adjusted $K^*$', fontsize=14)
        ax2.set_title(r'Heterogeneity-Adjusted $K^*$ (Eq. 19)', fontsize=14)
        ax2.legend(fontsize=11)
        
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'fig5_heterogeneity_effects.pdf'), 
                    bbox_inches='tight')
        fig.savefig(os.path.join(self.output_dir, 'fig5_heterogeneity_effects.png'), 
                    bbox_inches='tight')
        plt.close(fig)
    
    def plot_unbalanced_fleets(self, data: dict):
        """
        Plot unbalanced fleet composition effects (Corollary 3).
        """
        fig, ax = plt.subplots(1, 1, figsize=(10, 7))
        
        x_labels = data['compositions']
        K_bal = np.array(data['K_star_balanced'])
        K_unbal = np.array(data['K_star_unbalanced'])
        reduction = np.array(data['reduction_factor'])
        
        x = np.arange(len(x_labels))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, K_bal, width, color=self.colors['disc'], 
                       alpha=0.8, label=r'$K^*$ (balanced formula)')
        bars2 = ax.bar(x + width/2, K_unbal, width, color=self.colors['samp'], 
                       alpha=0.8, label=r'$K^*(N, \lambda_{\min})$ (Corollary 3)')
        
        # Add reduction factor annotations
        for i, (b, u, r) in enumerate(zip(K_bal, K_unbal, reduction)):
            if u > 0:
                ax.annotate(f'×{u/b:.2f}', xy=(x[i] + width/2, u), 
                           xytext=(0, 5), textcoords='offset points',
                           ha='center', fontsize=10, color=self.colors['optimal'])
        
        ax.set_xlabel('Fleet Composition', fontsize=14)
        ax.set_ylabel(r'$K^*$', fontsize=14)
        ax.set_title('Optimal Type Count for Unbalanced Fleets (Corollary 3, Proposition 2)', 
                     fontsize=13)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=15, ha='right')
        ax.legend(fontsize=11)
        
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'fig6_unbalanced_fleets.pdf'), 
                    bbox_inches='tight')
        fig.savefig(os.path.join(self.output_dir, 'fig6_unbalanced_fleets.png'), 
                    bbox_inches='tight')
        plt.close(fig)
    
    def plot_empirical_rates(self, data: dict):
        """
        Plot empirical Wasserstein rate verification (Lemma 2).
        """
        fig, ax = plt.subplots(1, 1, figsize=(10, 7))
        
        n_values = np.array(data['n_values'])
        theta_values = data['theta_values']
        
        colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(theta_values)))
        
        for i, theta in enumerate(theta_values):
            theta_key = str(theta) if str(theta) in data['rates'] else theta
            rate_data = data['rates'][theta_key]
            errors = np.array(rate_data['errors'])
            alpha_hat = rate_data['alpha_fitted']
            
            ax.loglog(n_values, errors, 'o-', color=colors[i], linewidth=1.5, 
                     markersize=6, 
                     label=f'$\\theta = {theta}$ ($\\hat{{\\alpha}} = {alpha_hat:.3f}$)')
        
        # Reference line: n^{-1/2}
        C_ref = np.median([np.array(data['rates'][str(t) if str(t) in data['rates'] else t]['errors'])[len(n_values)//2] 
                           * n_values[len(n_values)//2]**0.5 
                           for t in theta_values])
        ax.loglog(n_values, C_ref * n_values**(-0.5), 'k--', linewidth=2, 
                 alpha=0.5, label=r'$n^{-1/2}$ (Lemma 2)')
        
        ax.set_xlabel(r'Sample Size $n$', fontsize=14)
        ax.set_ylabel(r'$\mathbb{E}[W_2(\mu_n, \mu)]$', fontsize=14)
        ax.set_title(r'Empirical Wasserstein Rate (Lemma 2: $\alpha = 1/2$ for $d=1$)', fontsize=14)
        ax.legend(fontsize=10, loc='upper right')
        
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'fig7_empirical_rates.pdf'), 
                    bbox_inches='tight')
        fig.savefig(os.path.join(self.output_dir, 'fig7_empirical_rates.png'), 
                    bbox_inches='tight')
        plt.close(fig)
    
    def plot_error_landscape_3d(self, N_values: list = [500, 1000, 5000]):
        """
        Additional plot: 3D error landscape E(N, K) showing the valley of optimal K.
        """
        from mpl_toolkits.mplot3d import Axes3D
        from config import HMFGConfig
        from error_decomposition import ErrorDecomposition
        
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        config = HMFGConfig()
        error_decomp = ErrorDecomposition(config)
        
        for N in N_values:
            K_range = np.linspace(1, min(N//2, 30), 100)
            errors = np.array([error_decomp.reduced_error(K, N) for K in K_range])
            ax.plot(np.full_like(K_range, np.log10(N)), K_range, errors, 
                   linewidth=2, label=f'N={N}')
        
        ax.set_xlabel(r'$\log_{10}(N)$', fontsize=12)
        ax.set_ylabel(r'$K$', fontsize=12)
        ax.set_zlabel(r'$\mathcal{E}(N, K)$', fontsize=12)
        ax.set_title(r'Error Landscape $\mathcal{E}(N, K)$', fontsize=14)
        ax.legend(fontsize=10)
        
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'fig_extra_error_landscape.pdf'), 
                    bbox_inches='tight')
        fig.savefig(os.path.join(self.output_dir, 'fig_extra_error_landscape.png'), 
                    bbox_inches='tight')
        plt.close(fig)
