"""
Baseline 3: Heterogeneous Mean-Field MARL (HMF-MARL) — Zhang et al. [4]

This implements the HMF-MARL from [4] (IEEE VTC Fall, 2022) for
communication routing selection in SAGI-Net.

Key features:
- Two heterogeneous agent types (K=2 fixed, no theoretical justification)
- Mean-field approximation for each type's action distribution
- Deep Q-learning with heterogeneous mean-field actions

Architecture (Section III of [4]):
- N1 agents of type 1 (e.g., GUs), N2 agents of type 2 (e.g., UAVs)
- Q-function: Q^j(s, a^j, ā_1, ā_2) (Eq. 13 of [4])

DQN Training (Section III-C of [4]):
- Loss: L(θ^j) = Σ(y^j - Q^j(s, a^j, ā_1, ā_2; θ^j))² (Eq. 14)
"""

import numpy as np
import time
from typing import Dict, List, Tuple
from collections import deque
from config import ExperimentConfig


class ReplayBuffer:
    """Experience replay buffer for DQN training."""
    
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, 
             mean_action_1, mean_action_2):
        self.buffer.append((state, action, reward, next_state,
                           mean_action_1, mean_action_2))
    
    def sample(self, batch_size: int):
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        
        states = np.array([b[0] for b in batch])
        actions = np.array([b[1] for b in batch])
        rewards = np.array([b[2] for b in batch])
        next_states = np.array([b[3] for b in batch])
        mean_actions_1 = np.array([b[4] for b in batch])
        mean_actions_2 = np.array([b[5] for b in batch])
        
        return states, actions, rewards, next_states, mean_actions_1, mean_actions_2
    
    def __len__(self):
        return len(self.buffer)


class SimpleQNetwork:
    """
    Simple Q-network with numpy (no PyTorch dependency).
    Two hidden layers with ReLU activation.
    
    Input: [state, mean_action_type1, mean_action_type2]
    Output: Q-values for all actions
    """
    
    def __init__(self, state_dim: int, action_dim: int, 
                 mean_field_dim: int, hidden_dim: int = 128,
                 lr: float = 0.001):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.input_dim = state_dim + 2 * mean_field_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        
        # Xavier initialization
        scale1 = np.sqrt(2.0 / self.input_dim)
        scale2 = np.sqrt(2.0 / hidden_dim)
        scale3 = np.sqrt(2.0 / hidden_dim)
        
        self.W1 = np.random.randn(self.input_dim, hidden_dim) * scale1
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, hidden_dim) * scale2
        self.b2 = np.zeros(hidden_dim)
        self.W3 = np.random.randn(hidden_dim, action_dim) * scale3
        self.b3 = np.zeros(action_dim)
    
    def forward(self, state: np.ndarray, mf1: np.ndarray, 
                mf2: np.ndarray) -> np.ndarray:
        """Forward pass: state + mean fields → Q-values."""
        if state.ndim == 1:
            x = np.concatenate([state, mf1, mf2])
        else:
            x = np.concatenate([state, mf1, mf2], axis=1)
        
        # Layer 1 + ReLU
        h1 = x @ self.W1 + self.b1
        h1 = np.maximum(h1, 0)  # ReLU
        
        # Layer 2 + ReLU
        h2 = h1 @ self.W2 + self.b2
        h2 = np.maximum(h2, 0)
        
        # Output layer
        out = h2 @ self.W3 + self.b3
        return out
    
    def update(self, states, mf1s, mf2s, actions, targets):
        """Simple gradient descent update."""
        batch_size = len(states)
        
        if states.ndim == 1:
            states = states.reshape(1, -1)
            mf1s = mf1s.reshape(1, -1)
            mf2s = mf2s.reshape(1, -1)
        
        x = np.concatenate([states, mf1s, mf2s], axis=1)
        
        # Forward
        h1 = x @ self.W1 + self.b1
        h1_relu = np.maximum(h1, 0)
        h2 = h1_relu @ self.W2 + self.b2
        h2_relu = np.maximum(h2, 0)
        out = h2_relu @ self.W3 + self.b3
        
        # Compute loss gradient for selected actions
        q_pred = out[np.arange(batch_size), actions.astype(int)]
        delta = q_pred - targets
        
        # Backpropagation
        dout = np.zeros_like(out)
        dout[np.arange(batch_size), actions.astype(int)] = delta / batch_size
        
        # Layer 3
        dW3 = h2_relu.T @ dout
        db3 = np.sum(dout, axis=0)
        dh2_relu = dout @ self.W3.T
        
        # ReLU backward
        dh2 = dh2_relu * (h2 > 0)
        
        # Layer 2
        dW2 = h1_relu.T @ dh2
        db2 = np.sum(dh2, axis=0)
        dh1_relu = dh2 @ self.W2.T
        
        # ReLU backward
        dh1 = dh1_relu * (h1 > 0)
        
        # Layer 1
        dW1 = x.T @ dh1
        db1 = np.sum(dh1, axis=0)
        
        # Gradient clipping
        for grad in [dW1, db1, dW2, db2, dW3, db3]:
            np.clip(grad, -1.0, 1.0, out=grad)
        
        # Update
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3
        
        return np.mean(delta**2)
    
    def copy_from(self, other):
        """Copy weights from another network (target network update)."""
        self.W1 = other.W1.copy()
        self.b1 = other.b1.copy()
        self.W2 = other.W2.copy()
        self.b2 = other.b2.copy()
        self.W3 = other.W3.copy()
        self.b3 = other.b3.copy()


class V2XEnvironment:
    """
    Simplified V2X environment for MARL training.
    
    State: [queue_length, channel_gain, neighbor_density]
    Action: discrete power levels
    """
    
    def __init__(self, config: ExperimentConfig, n_type1: int, n_type2: int):
        self.config = config
        self.n_type1 = n_type1  # e.g., passenger cars
        self.n_type2 = n_type2  # e.g., autonomous vehicles
        self.n_agents = n_type1 + n_type2
        
        self.state_dim = 3   # [queue, channel, density]
        self.n_actions = 5   # Discrete power levels
        self.mf_dim = self.n_actions  # Mean-field action dimension
        
        # Power levels
        self.power_levels = np.linspace(0.1, config.v2x.p_max, self.n_actions)
        
        self.reset()
    
    def reset(self) -> np.ndarray:
        """Reset environment and return initial states."""
        self.queues = np.random.uniform(1.0, 8.0, self.n_agents)
        self.channels = np.random.exponential(self.config.v2x.g_mean, self.n_agents)
        self.step_count = 0
        return self._get_states()
    
    def _get_states(self) -> np.ndarray:
        """Get normalized states for all agents."""
        states = np.zeros((self.n_agents, self.state_dim))
        states[:, 0] = self.queues / self.config.v2x.Q_max
        states[:, 1] = np.clip(self.channels / self.config.v2x.g_mean, 0, 10) / 10
        
        # Local density: fraction of neighbors with queue > threshold
        threshold = self.config.v2x.Q_max / 2
        states[:, 2] = np.mean(self.queues > threshold)
        
        return states
    
    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool]:
        """
        Execute actions and return (next_states, rewards, done).
        
        Actions: integer indices into power_levels
        """
        powers = self.power_levels[actions]
        
        # Compute interference (simplified)
        total_interference = np.sum(powers * self.channels) - powers * self.channels
        
        # Transmission rates
        sinr = powers * self.channels / (self.config.v2x.sigma_c_sq + 
                                          total_interference / self.n_agents + 1e-10)
        rates = self.config.v2x.B * np.log2(1 + sinr)
        
        # Update queues
        # Type 1: lower data generation
        data_gen = np.zeros(self.n_agents)
        data_gen[:self.n_type1] = np.random.uniform(0.5, 1.5, self.n_type1)
        data_gen[self.n_type1:] = np.random.uniform(2.0, 5.0, self.n_type2)
        
        self.queues = np.clip(self.queues - rates * self.config.v2x.dt + 
                              data_gen * self.config.v2x.dt, 0, self.config.v2x.Q_max)
        
        # Update channels (small variation)
        self.channels *= np.exp(np.random.normal(0, 0.01, self.n_agents))
        self.channels = np.maximum(self.channels, 1e-10)
        
        # Rewards: energy efficiency (Eq. 8 in [4], max latency formulation)
        energy = powers * self.config.v2x.dt
        throughput = rates * self.config.v2x.dt
        
        efficiency = throughput / np.maximum(energy, 1e-10)
        latency_penalty = self.queues / self.config.v2x.Q_max
        
        rewards = efficiency - 10.0 * latency_penalty
        
        self.step_count += 1
        done = self.step_count >= self.config.n_steps
        
        return self._get_states(), rewards, done
    
    def get_type_indices(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return indices for each agent type."""
        return (np.arange(self.n_type1), 
                np.arange(self.n_type1, self.n_agents))


class HMF_MARL:
    """
    Heterogeneous Mean-Field MARL (HMF-MARL) [Zhang et al., 2022].
    
    Key innovation: Two heterogeneous agent types with separate mean-field
    action distributions (Eq. 13 of [4]):
        Q^j(s, a) ≈ Q^j(s, a^j, ā_1, ā_2)
    
    Training (Eq. 14 of [4]):
        L(θ^j) = Σ(y^j - Q^j(s, a^j, ā_1, ā_2; θ^j))²
        where y^j = r^j + γ·max_{a'} Q^j(s', a', ā'_1, ā'_2; θ^j_-)
    
    Fixed K=2 types without theoretical justification
    (noted in main paper Section I-C [1]).
    """
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        
        # Fixed K=2 (as in [4])
        self.K = 2
        n1 = config.N_vehicles // 2
        n2 = config.N_vehicles - n1
        
        # Environment
        self.env = V2XEnvironment(config, n1, n2)
        
        state_dim = self.env.state_dim
        action_dim = self.env.n_actions
        mf_dim = self.env.mf_dim
        
        # Q-networks for each agent type
        self.q_nets = [
            SimpleQNetwork(state_dim, action_dim, mf_dim, 
                          config.hidden_dim, config.lr)
            for _ in range(self.K)
        ]
        
        # Target networks
        self.target_nets = [
            SimpleQNetwork(state_dim, action_dim, mf_dim,
                          config.hidden_dim, config.lr)
            for _ in range(self.K)
        ]
        for k in range(self.K):
            self.target_nets[k].copy_from(self.q_nets[k])
        
        # Replay buffers (one per type)
        self.buffers = [ReplayBuffer(config.buffer_size) for _ in range(self.K)]
        
        self.epsilon = config.epsilon_start
        self.total_steps = 0
        
        self.history = {
            'episode_rewards': [],
            'losses': [],
            'wall_times': []
        }
    
    def _compute_mean_actions(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute mean-field actions for each type (Eq. 20 of [5], Eq. 13 of [4]):
        ā_l = (1/N_l) Σ_{k in type l} a_k
        
        Returns one-hot encoded mean action for each type.
        """
        idx1, idx2 = self.env.get_type_indices()
        
        mf1 = np.zeros(self.env.n_actions)
        mf2 = np.zeros(self.env.n_actions)
        
        if len(idx1) > 0:
            for a in actions[idx1]:
                mf1[int(a)] += 1
            mf1 /= len(idx1)
        
        if len(idx2) > 0:
            for a in actions[idx2]:
                mf2[int(a)] += 1
            mf2 /= len(idx2)
        
        return mf1, mf2
    
    def select_actions(self, states: np.ndarray, 
                       mf1: np.ndarray, mf2: np.ndarray) -> np.ndarray:
        """
        ε-greedy action selection with mean-field Q-values.
        """
        actions = np.zeros(self.env.n_agents, dtype=int)
        idx1, idx2 = self.env.get_type_indices()
        
        for type_idx, indices in enumerate([idx1, idx2]):
            for i in indices:
                if np.random.random() < self.epsilon:
                    actions[i] = np.random.randint(self.env.n_actions)
                else:
                    q_vals = self.q_nets[type_idx].forward(
                        states[i], mf1, mf2
                    )
                    actions[i] = np.argmax(q_vals)
        
        return actions
    
    def train_step(self):
        """
        Single training step for both agent types.
        Sample from replay buffer and update Q-networks.
        """
        losses = []
        
        for k in range(self.K):
            if len(self.buffers[k]) < self.config.batch_size:
                continue
            
            (states, actions, rewards, next_states, 
             mf1s, mf2s) = self.buffers[k].sample(self.config.batch_size)
            
            # Compute targets: y = r + γ · max_a' Q_target(s', a', ā'_1, ā'_2)
            targets = np.zeros(self.config.batch_size)
            for i in range(self.config.batch_size):
                q_next = self.target_nets[k].forward(
                    next_states[i], mf1s[i], mf2s[i]
                )
                targets[i] = rewards[i] + self.config.gamma_discount * np.max(q_next)
            
            # Update Q-network
            loss = self.q_nets[k].update(states, mf1s, mf2s, actions, targets)
            losses.append(loss)
        
        return np.mean(losses) if losses else 0.0
    
    def solve(self, verbose: bool = True) -> Dict:
        """
        Main HMF-MARL training loop (Section III-C of [4]).
        
        For each episode:
        1. Reset environment
        2. For each time step:
           a. Compute mean-field actions ā_1, ā_2
           b. Select actions via ε-greedy
           c. Execute actions, observe rewards
           d. Store transitions in replay buffer
           e. Train Q-networks
        3. Update target networks periodically
        """
        start_time = time.time()
        
        if verbose:
            print("=" * 60)
            print("Baseline 3: HMF-MARL [Zhang et al.]")
            print(f"  K=2 types (fixed), N={self.env.n_agents} agents")
            print(f"  Episodes: {self.config.n_episodes}, Steps: {self.config.n_steps}")
            print("=" * 60)
        
        idx1, idx2 = self.env.get_type_indices()
        
        for episode in range(self.config.n_episodes):
            states = self.env.reset()
            episode_reward = 0.0
            
            # Initial mean-field (uniform)
            mf1 = np.ones(self.env.n_actions) / self.env.n_actions
            mf2 = np.ones(self.env.n_actions) / self.env.n_actions
            
            for step in range(self.config.n_steps):
                # Select actions
                actions = self.select_actions(states, mf1, mf2)
                
                # Compute new mean-field actions
                mf1_new, mf2_new = self._compute_mean_actions(actions)
                
                # Execute
                next_states, rewards, done = self.env.step(actions)
                episode_reward += np.mean(rewards)
                
                # Store transitions (per type)
                for i in idx1:
                    self.buffers[0].push(
                        states[i], actions[i], rewards[i], 
                        next_states[i], mf1, mf2
                    )
                for i in idx2:
                    self.buffers[1].push(
                        states[i], actions[i], rewards[i],
                        next_states[i], mf1, mf2
                    )
                
                # Train
                self.total_steps += 1
                if self.total_steps % 10 == 0:
                    loss = self.train_step()
                
                # Update target networks
                if self.total_steps % self.config.target_update_freq == 0:
                    for k in range(self.K):
                        self.target_nets[k].copy_from(self.q_nets[k])
                
                states = next_states
                mf1, mf2 = mf1_new, mf2_new
                
                if done:
                    break
            
            # Decay epsilon
            self.epsilon = max(
                self.config.epsilon_end,
                self.epsilon * (1 - 2.0 / self.config.n_episodes)
            )
            
            elapsed = time.time() - start_time
            self.history['episode_rewards'].append(episode_reward)
            self.history['wall_times'].append(elapsed)
            
            if verbose and (episode + 1) % 200 == 0:
                avg_reward = np.mean(self.history['episode_rewards'][-50:])
                print(f"  Episode {episode+1:5d}: Avg reward={avg_reward:.4f}, "
                      f"ε={self.epsilon:.4f}, Time={elapsed:.2f}s")
        
        total_time = time.time() - start_time
        
        return {
            'episode_rewards': self.history['episode_rewards'],
            'total_time': total_time,
            'final_avg_reward': np.mean(self.history['episode_rewards'][-100:]),
            'history': self.history,
            'method': 'HMF-MARL [Zhang et al.]',
            'K': 2
        }
