"""
Tabular Q-Learning vs DQN - Self-Play Training
Train both agents by playing against each other and track improvement
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque, defaultdict
import random
import matplotlib.pyplot as plt
import pickle


class TicTacToe:
    """Tic-Tac-Toe environment"""
    
    def __init__(self):
        self.board = [' '] * 9
        self.current_player = 'X'
        
    def reset(self):
        """Reset the game"""
        self.board = [' '] * 9
        self.current_player = 'X'
        return self.get_state_string(), self.get_state_vector()
    
    def get_state_string(self):
        """Get current board state as a string (for tabular)"""
        return ''.join(self.board)
    
    def get_state_vector(self):
        """Get current board state as vector (for DQN)"""
        state = np.zeros(18, dtype=np.float32)
        for i, cell in enumerate(self.board):
            if cell == 'X':
                state[i] = 1.0
            elif cell == 'O':
                state[i + 9] = 1.0
        return state
    
    def available_actions(self):
        """Return list of available positions (0-8)"""
        return [i for i, cell in enumerate(self.board) if cell == ' ']
    
    def step(self, action):
        """Take action, returns (state_str, state_vec, reward, done, info)"""
        if self.board[action] != ' ':
            return self.get_state_string(), self.get_state_vector(), -10, True, {'invalid_move': True}
        
        self.board[action] = self.current_player
        winner = self.check_winner()
        
        if winner == self.current_player:
            return self.get_state_string(), self.get_state_vector(), 1, True, {'winner': self.current_player}
        
        if ' ' not in self.board:
            return self.get_state_string(), self.get_state_vector(), 0, True, {'draw': True}
        
        self.current_player = 'O' if self.current_player == 'X' else 'X'
        return self.get_state_string(), self.get_state_vector(), 0, False, {}
    
    def check_winner(self):
        """Check if there's a winner"""
        winning_combinations = [
            [0, 1, 2], [3, 4, 5], [6, 7, 8],
            [0, 3, 6], [1, 4, 7], [2, 5, 8],
            [0, 4, 8], [2, 4, 6]
        ]
        for combo in winning_combinations:
            if (self.board[combo[0]] == self.board[combo[1]] == self.board[combo[2]] 
                and self.board[combo[0]] != ' '):
                return self.board[combo[0]]
        return None


class TabularAgent:
    """Tabular Q-Learning Agent"""
    
    def __init__(self, player='X', learning_rate=0.1, gamma=0.95, epsilon=0.2):
        self.player = player
        self.lr = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.9995
        self.q_table = defaultdict(float)
    
    def get_action(self, state_str, available_actions, training=True):
        """Choose action using epsilon-greedy"""
        if not available_actions:
            return None
        
        if training and random.random() < self.epsilon:
            return random.choice(available_actions)
        
        q_values = [self.q_table[(state_str, action)] for action in available_actions]
        max_q = max(q_values)
        best_actions = [action for action, q in zip(available_actions, q_values) if q == max_q]
        return random.choice(best_actions)
    
    def update(self, state_str, action, reward, next_state_str, next_available, done):
        """Update Q-table"""
        current_q = self.q_table[(state_str, action)]
        
        if done:
            target = reward
        else:
            if next_available:
                next_q_values = [self.q_table[(next_state_str, a)] for a in next_available]
                max_next_q = max(next_q_values)
            else:
                max_next_q = 0
            target = reward + self.gamma * max_next_q
        
        self.q_table[(state_str, action)] = current_q + self.lr * (target - current_q)
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


class DQNetwork(nn.Module):
    """Deep Q-Network"""
    
    def __init__(self, state_size=18, action_size=9, hidden_size=64):
        super(DQNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size)
        )
    
    def forward(self, state):
        return self.network(state)


class ReplayBuffer:
    """Experience replay buffer"""
    
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards), 
                np.array(next_states), np.array(dones))
    
    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """DQN Agent"""
    
    def __init__(self, player='O', learning_rate=0.0001, gamma=0.95, epsilon=0.5):
        self.player = player
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.9998
        
        self.policy_net = DQNetwork(state_size=18, action_size=9, hidden_size=64)
        self.target_net = DQNetwork(state_size=18, action_size=9, hidden_size=64)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        self.memory = ReplayBuffer(capacity=10000)
        self.batch_size = 64
    
    def get_action(self, state_vec, available_actions, training=True):
        """Choose action using epsilon-greedy"""
        if not available_actions:
            return None
        
        if training and random.random() < self.epsilon:
            return random.choice(available_actions)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state_vec).unsqueeze(0)
            q_values = self.policy_net(state_tensor).squeeze(0).numpy()
        
        masked_q_values = np.full(9, -np.inf)
        masked_q_values[available_actions] = q_values[available_actions]
        return int(np.argmax(masked_q_values))
    
    def train_step(self):
        """Train the network"""
        if len(self.memory) < self.batch_size:
            return None
        
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)
        
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        loss = self.criterion(current_q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        return loss.item()
    
    def update_target_network(self):
        """Update target network"""
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def evaluate_vs_random(agent, agent_type='tabular', n_games=100):
    """Evaluate agent against random opponent"""
    env = TicTacToe()
    wins = 0
    
    for _ in range(n_games):
        state_str, state_vec = env.reset()
        done = False
        
        while not done:
            available = env.available_actions()
            
            if env.current_player == agent.player:
                if agent_type == 'tabular':
                    action = agent.get_action(state_str, available, training=False)
                else:
                    action = agent.get_action(state_vec, available, training=False)
            else:
                action = random.choice(available)
            
            state_str, state_vec, reward, done, info = env.step(action)
            
            if done and 'winner' in info and info['winner'] == agent.player:
                wins += 1
    
    return wins / n_games * 100


def train_self_play(n_episodes=50000, eval_interval=2000):
    """Train both agents against each other"""
    env = TicTacToe()
    tabular_agent = TabularAgent(player='X', learning_rate=0.1, gamma=0.95, epsilon=0.3)
    dqn_agent = DQNAgent(player='O', learning_rate=0.0001, gamma=0.95, epsilon=0.5)
    
    # Track performance
    tabular_wins = 0
    dqn_wins = 0
    draws = 0
    
    performance_history = []
    
    print("\n" + "=" * 70)
    print("SELF-PLAY TRAINING: Tabular Q-Learning vs DQN")
    print("=" * 70)
    print("Tabular Agent (X) vs DQN Agent (O)")
    print(f"Training for {n_episodes} games\n")
    
    for episode in range(n_episodes):
        state_str, state_vec = env.reset()
        done = False
        
        # Track experience for DQN to learn from entire episode
        dqn_experiences = []
        
        while not done:
            available = env.available_actions()
            
            if env.current_player == 'X':  # Tabular agent
                action = tabular_agent.get_action(state_str, available, training=True)
                next_state_str, next_state_vec, reward, done, info = env.step(action)
                
                # Update tabular agent
                next_available = env.available_actions()
                tabular_agent.update(state_str, action, reward, next_state_str, next_available, done)
                
                # Track wins
                if done and 'winner' in info and info['winner'] == 'X':
                    tabular_wins += 1
                    # DQN lost - give negative reward to all DQN's moves
                    for exp_state, exp_action, exp_next_state in dqn_experiences:
                        dqn_agent.memory.push(exp_state, exp_action, -1, exp_next_state, True)
                elif done and 'draw' in info:
                    draws += 1
                    # Draw - give 0 reward to all DQN's moves
                    for exp_state, exp_action, exp_next_state in dqn_experiences:
                        dqn_agent.memory.push(exp_state, exp_action, 0, exp_next_state, True)
                
            else:  # DQN agent
                action = dqn_agent.get_action(state_vec, available, training=True)
                prev_state_vec = state_vec.copy()
                next_state_str, next_state_vec, reward, done, info = env.step(action)
                
                # Store experience temporarily
                dqn_experiences.append((prev_state_vec, action, next_state_vec))
                
                # If DQN wins, store positive reward for all its moves
                if done and 'winner' in info and info['winner'] == 'O':
                    dqn_wins += 1
                    for exp_state, exp_action, exp_next_state in dqn_experiences:
                        dqn_agent.memory.push(exp_state, exp_action, 1, exp_next_state, True)
                elif not done:
                    # Intermediate moves get 0 reward (will be updated at end)
                    dqn_agent.memory.push(prev_state_vec, action, 0, next_state_vec, False)
                
                # Train DQN
                dqn_agent.train_step()
            
            state_str = next_state_str
            state_vec = next_state_vec
        
        # Update target network periodically
        if episode % 100 == 0:
            dqn_agent.update_target_network()
        
        # Decay exploration
        tabular_agent.decay_epsilon()
        dqn_agent.decay_epsilon()
        
        # Evaluate against random opponent
        if (episode + 1) % eval_interval == 0:
            tabular_vs_random = evaluate_vs_random(tabular_agent, 'tabular', n_games=100)
            dqn_vs_random = evaluate_vs_random(dqn_agent, 'dqn', n_games=100)
            
            total = tabular_wins + dqn_wins + draws
            tabular_win_pct = tabular_wins / total * 100 if total > 0 else 0
            dqn_win_pct = dqn_wins / total * 100 if total > 0 else 0
            draw_pct = draws / total * 100 if total > 0 else 0
            
            performance_history.append({
                'episode': episode + 1,
                'tabular_vs_dqn': tabular_win_pct,
                'dqn_vs_tabular': dqn_win_pct,
                'draws': draw_pct,
                'tabular_vs_random': tabular_vs_random,
                'dqn_vs_random': dqn_vs_random,
                'tabular_epsilon': tabular_agent.epsilon,
                'dqn_epsilon': dqn_agent.epsilon,
                'tabular_q_size': len(tabular_agent.q_table)
            })
            
            print(f"Episode {episode + 1}/{n_episodes}")
            print(f"  Head-to-Head: Tabular {tabular_win_pct:.1f}% | DQN {dqn_win_pct:.1f}% | Draws {draw_pct:.1f}%")
            print(f"  Vs Random: Tabular {tabular_vs_random:.1f}% | DQN {dqn_vs_random:.1f}%")
            print(f"  Epsilon: Tabular {tabular_agent.epsilon:.4f} | DQN {dqn_agent.epsilon:.4f}")
            print(f"  Q-table size: {len(tabular_agent.q_table)}")
            print()
    
    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    total = tabular_wins + dqn_wins + draws
    print(f"Total games: {total}")
    print(f"Tabular wins: {tabular_wins} ({tabular_wins/total*100:.1f}%)")
    print(f"DQN wins: {dqn_wins} ({dqn_wins/total*100:.1f}%)")
    print(f"Draws: {draws} ({draws/total*100:.1f}%)")
    print("=" * 70 + "\n")
    
    return tabular_agent, dqn_agent, performance_history


def plot_comparison(performance_history):
    """Plot comparison of both agents"""
    if not performance_history:
        return
    
    episodes = [p['episode'] for p in performance_history]
    tabular_vs_dqn = [p['tabular_vs_dqn'] for p in performance_history]
    dqn_vs_tabular = [p['dqn_vs_tabular'] for p in performance_history]
    draws = [p['draws'] for p in performance_history]
    tabular_vs_random = [p['tabular_vs_random'] for p in performance_history]
    dqn_vs_random = [p['dqn_vs_random'] for p in performance_history]
    tabular_epsilon = [p['tabular_epsilon'] for p in performance_history]
    dqn_epsilon = [p['dqn_epsilon'] for p in performance_history]
    q_table_size = [p['tabular_q_size'] for p in performance_history]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Head-to-head performance
    axes[0, 0].plot(episodes, tabular_vs_dqn, 'b-', linewidth=2, marker='o', 
                    markersize=4, label='Tabular (X) wins')
    axes[0, 0].plot(episodes, dqn_vs_tabular, 'r-', linewidth=2, marker='s', 
                    markersize=4, label='DQN (O) wins')
    axes[0, 0].plot(episodes, draws, 'g--', linewidth=2, marker='^', 
                    markersize=4, label='Draws')
    axes[0, 0].axhline(y=33.3, color='gray', linestyle=':', alpha=0.5, label='Equal (33.3%)')
    axes[0, 0].set_xlabel('Training Episodes', fontsize=12)
    axes[0, 0].set_ylabel('Win Percentage (%)', fontsize=12)
    axes[0, 0].set_title('Head-to-Head: Tabular vs DQN', fontsize=14, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_ylim([0, 100])
    
    # Performance vs Random
    axes[0, 1].plot(episodes, tabular_vs_random, 'b-', linewidth=2, marker='o', 
                    markersize=4, label='Tabular vs Random')
    axes[0, 1].plot(episodes, dqn_vs_random, 'r-', linewidth=2, marker='s', 
                    markersize=4, label='DQN vs Random')
    axes[0, 1].axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='Random baseline')
    axes[0, 1].set_xlabel('Training Episodes', fontsize=12)
    axes[0, 1].set_ylabel('Win Rate vs Random (%)', fontsize=12)
    axes[0, 1].set_title('Performance vs Random Opponent', fontsize=14, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim([0, 100])
    
    # Exploration rate
    axes[1, 0].plot(episodes, tabular_epsilon, 'b-', linewidth=2, label='Tabular ε')
    axes[1, 0].plot(episodes, dqn_epsilon, 'r-', linewidth=2, label='DQN ε')
    axes[1, 0].set_xlabel('Training Episodes', fontsize=12)
    axes[1, 0].set_ylabel('Epsilon (Exploration Rate)', fontsize=12)
    axes[1, 0].set_title('Exploration Rate Decay', fontsize=14, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Q-table growth
    axes[1, 1].plot(episodes, q_table_size, 'b-', linewidth=2, marker='o', markersize=4)
    axes[1, 1].set_xlabel('Training Episodes', fontsize=12)
    axes[1, 1].set_ylabel('Q-Table Size (State-Action Pairs)', fontsize=12)
    axes[1, 1].set_title('Tabular Agent Knowledge Growth', fontsize=14, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('tabular_vs_dqn_comparison.png', dpi=300, bbox_inches='tight')
    print("📊 Comparison plot saved as 'tabular_vs_dqn_comparison.png'\n")
    plt.show()


if __name__ == "__main__":
    # Train both agents against each other
    tabular_agent, dqn_agent, performance_history = train_self_play(
        n_episodes=50000, 
        eval_interval=2000
    )
    
    # Plot results
    plot_comparison(performance_history)
    
    # Save agents
    with open('tabular_selfplay.pkl', 'wb') as f:
        pickle.dump(dict(tabular_agent.q_table), f)
    print("Tabular agent saved to 'tabular_selfplay.pkl'")
    
    torch.save({
        'policy_net': dqn_agent.policy_net.state_dict(),
        'target_net': dqn_agent.target_net.state_dict(),
    }, 'dqn_selfplay.pth')
    print("DQN agent saved to 'dqn_selfplay.pth'")
