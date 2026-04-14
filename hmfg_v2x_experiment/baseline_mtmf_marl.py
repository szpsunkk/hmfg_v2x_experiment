"""
Baseline 4: Multi-Type Mean-Field MARL (MTMF-MARL) — Xu et al. [5]

This implements MTMF-MARL from [5] (IEEE Trans. ITS, 2025) for joint
resource allocation in V2X communications.

Key differences from HMF-MARL [4]:
- Supports arbitrary K types (RSUs + UAVs)
- Separate mean-field for static and movable agents (Eq. 20 of [5])
- Energy efficiency optimization (Eq. 12 of [5])
- NOMA-based downlink communication model

Architecture (Fig. 2, Algorithm 1 of [5]):
- State: {Loc, H} (location + channel state)
- Action: {p, α} (power + allocation factor), and {P, Dir} for UAVs
- Mean field: ā_sta + ā_mov (Eq. 20)
- Q-function update: Eq. (22) of [5]
- Policy: Boltzmann (Eq. 23 of [5])
"""

import numpy as np
import time
from typing import Dict, List, Tuple
from collections import deque
from config import ExperimentConfig
from baseline_hmf_marl import SimpleQNetwork, ReplayBuffer, V2XEnvironment


class MTMFEnvironment(V2XEnvironment):
    """
    Extended V2X environment supporting K≥2 agent types.
    
    Following the urban case of 3GPP TR 36.885 [5, Table II]:
    - RSUs: static, fixed locations
    - UAVs: movable, limited energy
    - Vehicles: moving targets
    """
    
    def __init__(self, config: ExperimentConfig, agent_counts: List[int]):
        """
        Parameters:
            config: Experiment configuration
            agent_counts: [N_1, N_2, ..., N_K] agents per type
        """
        self.K = len(agent_counts)
        self.agent_counts = agent_counts
        total = sum(agent_counts)
        
        # Initialize parent with two primary types
        super().__init__(config, agent_counts[0], total - agent_counts[0])
        
        self.n_agents = total
        
        # Type-specific parameters
        self.type_labels = []
        for k in range(self.K):
            if k < len(config.types):
                self.type_labels.append(config.types[k].label)
            else:
                self.type_labels.append(f"Type-{k+1}")
        
        # Energy budgets for mobile types (UAVs)
        self.energy = np.ones(self.n_agents) * 1000.0  # kJ
        self.is_mobile = np.zeros(self.n_agents, dtype=bool)
        
        # Mark mobile agents (last type assumed mobile)
        start_idx = sum(agent_counts[:-1]) if self.K > 1 else 0
        self.is_mobile[start_idx:] = True
    
    def get_type_indices_all(self) -> List[np.ndarray]:
        """Return indices for each of K agent types."""
        indices = []
        start = 0
        for count in self.agent_counts:
            indices.append(np.arange(start, start + count))
            start += count
        return indices
    
    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Execute with energy tracking for mobile agents."""
        next_states, rewards, done = super().step(actions)
        
        # Energy consumption for mobile agents (Eq. 9 of [5])
        powers = self.power_levels[actions]
        propulsion = np.where(self.is_mobile, 10.0, 0.0)  # Propulsion power
        self.energy -= (powers + propulsion) * self.config.v2x.dt
        
        # Penalize low energy
        low_energy = self.energy < 50.0
        rewards[low_energy] -= 5.0
        
        # Energy efficiency reward (Eq. 14 of [5])
        sinr = powers * self.channels / (self.config.v2x.sigma_c_sq + 1e-10)
        rates = self.config.v2x.B * np.log2(1 + sinr)
        total_power = powers + propulsion
        energy_efficiency = rates / np.maximum(total_power, 1e-10)
        
        # Override rewards with energy efficiency
        qos_met = sinr > 1.0  # γ_min = 0 dB
        rewards = np.where(qos_met, energy_efficiency, 0.0)
        
        return next_states, rewards, done


class MTMF_MARL:
    """
    Multi-Type Mean-Field MARL (MTMF-MARL) [Xu et al., 2025].
    
    Extends HMF-MARL to K types with:
    - K separate Q-networks (one per type)
    - K mean-field action distributions
    - Separate mean field for static (ā_sta) and movable (ā_mov) agents
    
    Q-value update (Eq. 22 of [5]):
        Q^{k+1}_j(s', a_j, ā_sta, ā_mov) = 
            (1-α)Q^k_j + α[r_j + β·v^k_j(s')]
    
    Policy (Eq. 23 of [5]):
        π_j(a_j|s, ā_sta, ā_mov) = 
            exp(-β·Q_j(s, a_j, ā_sta, ā_mov)) / Σ exp(...)
    
    Complexity (Section IV-C of [5]):
        O(n_a²) with MFG, vs O(n_a^{M+L}) without
    """
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.K = config.K_types
        
        # Distribute agents across types
        agents_per_type = []
        base = max(1, config.N_vehicles // (self.K * 50))  # Scale down for tractability
        for k in range(self.K):
            agents_per_type.append(base)
        
        # Environment
        self.env = MTMFEnvironment(config, agents_per_type)
        
        state_dim = self.env.state_dim
        action_dim = self.env.n_actions
        
        # Mean-field dimension: aggregate to 2 categories (static + mobile)
        # as in Eq. (20) of [5]: ā = ā_sta + ā_mov
        mf_dim = action_dim
        
        # Q-networks per type
        self.q_nets = [
            SimpleQNetwork(state_dim, action_dim, mf_dim,
                          config.hidden_dim, config.lr)
            for _ in range(self.K)
        ]
        
        self.target_nets = [
            SimpleQNetwork(state_dim, action_dim, mf_dim,
                          config.hidden_dim, config.lr)
            for _ in range(self.K)
        ]
        for k in range(self.K):
            self.target_nets[k].copy_from(self.q_nets[k])
        
        # Per-type replay buffers
        self.buffers = [ReplayBuffer(config.buffer_size) for _ in range(self.K)]
        
        self.epsilon = config.epsilon_start
        self.total_steps = 0
        
        self.history = {
            'episode_rewards': [],
            'energy_efficiencies': [],
            'failure_rates': [],
            'wall_times': []
        }
    
    def _compute_mean_fields(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute multi-type mean-field actions (Eq. 20 of [5]):
        ā_j = ā_sta_j + ā_mov_j
        
        Aggregated into static vs mobile categories.
        """
        type_indices = self.env.get_type_indices_all()
        
        mf_sta = np.zeros(self.env.n_actions)
        mf_mov = np.zeros(self.env.n_actions)
        
        n_sta = 0
        n_mov = 0
        
        for k, indices in enumerate(type_indices):
            if len(indices) == 0:
                continue
            
            for i in indices:
                a = int(actions[i])
                if self.env.is_mobile[i]:
                    mf_mov[a] += 1
                    n_mov += 1
                else:
                    mf_sta[a] += 1
                    n_sta += 1
        
        if n_sta > 0:
            mf_sta /= n_sta
        else:
            mf_sta = np.ones(self.env.n_actions) / self.env.n_actions
        
        if n_mov > 0:
            mf_mov /= n_mov
        else:
            mf_mov = np.ones(self.env.n_actions) / self.env.n_actions
        
        return mf_sta, mf_mov
    
    def select_actions(self, states: np.ndarray,
                       mf_sta: np.ndarray, mf_mov: np.ndarray) -> np.ndarray:
        """
        Action selection via ε-greedy with Boltzmann softmax (Eq. 23 of [5]).
        """
        actions = np.zeros(self.env.n_agents, dtype=int)
        type_indices = self.env.get_type_indices_all()
        
        for k, indices in enumerate(type_indices):
            for i in indices:
                if np.random.random() < self.epsilon:
                    actions[i] = np.random.randint(self.env.n_actions)
                else:
                    q_vals = self.q_nets[k].forward(
                        states[i], mf_sta, mf_mov
                    )
                    # Boltzmann policy (Eq. 23 of [5])
                    beta_temp = 1.0 / max(self.epsilon, 0.01)
                    exp_q = np.exp(-beta_temp * q_vals - np.max(-beta_temp * q_vals))
                    probs = exp_q / np.sum(exp_q)
                    actions[i] = np.random.choice(self.env.n_actions, p=probs)
        
        return actions
    
    def train_step(self):
        """Training step for all K types (lines 17-21 of Algorithm 1 in [5])."""
        losses = []
        
        for k in range(self.K):
            if len(self.buffers[k]) < self.config.batch_size:
                continue
            
            (states, actions, rewards, next_states,
             mf_sta, mf_mov) = self.buffers[k].sample(self.config.batch_size)
            
            # Compute targets (Eq. 22 of [5])
            targets = np.zeros(self.config.batch_size)
            for i in range(self.config.batch_size):
                q_next = self.target_nets[k].forward(
                    next_states[i], mf_sta[i], mf_mov[i]
                )
                targets[i] = rewards[i] + self.config.gamma_discount * np.max(q_next)
            
            loss = self.q_nets[k].update(states, mf_sta, mf_mov, actions, targets)
            losses.append(loss)
        
        return np.mean(losses) if losses else 0.0
    
    def solve(self, verbose: bool = True) -> Dict:
        """
        Main MTMF-MARL training loop (Algorithm 1 of [5]).
        
        Lines 2-23 of Algorithm 1:
        1. Update locations, channel info
        2. For each step: observe, select action, get reward
        3. Update mean field distributions
        4. Store transitions
        5. Train Q-networks with mini-batch
        """
        start_time = time.time()
        
        if verbose:
            print("=" * 60)
            print("Baseline 4: MTMF-MARL [Xu et al.]")
            print(f"  K={self.K} types, N={self.env.n_agents} agents")
            print(f"  Agent counts: {self.env.agent_counts}")
            print(f"  Episodes: {self.config.n_episodes}")
            print("=" * 60)
        
        type_indices = self.env.get_type_indices_all()
        
        for episode in range(self.config.n_episodes):
            states = self.env.reset()
            episode_reward = 0.0
            n_failures = 0
            
            mf_sta = np.ones(self.env.n_actions) / self.env.n_actions
            mf_mov = np.ones(self.env.n_actions) / self.env.n_actions
            
            for step in range(self.config.n_steps):
                # Line 6-7: Observe and select actions
                actions = self.select_actions(states, mf_sta, mf_mov)
                
                # Line 11: Update mean-field
                mf_sta_new, mf_mov_new = self._compute_mean_fields(actions)
                
                # Line 12-13: Execute and observe
                next_states, rewards, done = self.env.step(actions)
                episode_reward += np.mean(rewards)
                n_failures += np.sum(rewards <= 0)
                
                # Line 15: Store transitions (per type)
                for k, indices in enumerate(type_indices):
                    for i in indices:
                        self.buffers[k].push(
                            states[i], actions[i], rewards[i],
                            next_states[i], mf_sta, mf_mov
                        )
                
                # Lines 17-21: Train
                self.total_steps += 1
                if self.total_steps % 10 == 0:
                    loss = self.train_step()
                
                # Line 22: Update target networks
                if self.total_steps % self.config.target_update_freq == 0:
                    for k in range(self.K):
                        self.target_nets[k].copy_from(self.q_nets[k])
                
                states = next_states
                mf_sta, mf_mov = mf_sta_new, mf_mov_new
                
                if done:
                    break
            
            # Decay epsilon
            self.epsilon = max(
                self.config.epsilon_end,
                self.epsilon * (1 - 2.0 / self.config.n_episodes)
            )
            
            failure_rate = n_failures / (self.env.n_agents * self.config.n_steps)
            elapsed = time.time() - start_time
            
            self.history['episode_rewards'].append(episode_reward)
            self.history['failure_rates'].append(failure_rate)
            self.history['wall_times'].append(elapsed)
            
            if verbose and (episode + 1) % 200 == 0:
                avg_reward = np.mean(self.history['episode_rewards'][-50:])
                avg_fail = np.mean(self.history['failure_rates'][-50:])
                print(f"  Episode {episode+1:5d}: Avg reward={avg_reward:.4f}, "
                      f"Fail rate={avg_fail:.4f}, ε={self.epsilon:.4f}, "
                      f"Time={elapsed:.2f}s")
        
        total_time = time.time() - start_time
        
        return {
            'episode_rewards': self.history['episode_rewards'],
            'failure_rates': self.history['failure_rates'],
            'total_time': total_time,
            'final_avg_reward': np.mean(self.history['episode_rewards'][-100:]),
            'history': self.history,
            'method': 'MTMF-MARL [Xu et al.]',
            'K': self.K
        }
