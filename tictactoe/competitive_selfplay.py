"""
Self-Play Competition: Symmetric Tabular Q-Learning vs DQN
Both agents play against each other and continue learning
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque, defaultdict
import matplotlib.pyplot as plt
import pickle


class TicTacToe:
    """Tic-Tac-Toe environment"""
    
    def __init__(self):
        self.board = ['-'] * 9
        self.current_player = 'X'
        
    def reset(self):
        """Reset the board to empty state"""
        self.board = ['-'] * 9
        self.current_player = 'X'
        return self.get_state()
    
    def get_state(self):
        """Return board as string"""
        return ''.join(self.board)
    
    def get_available_actions(self):
        """Return list of available positions (0-8)"""
        return [i for i, cell in enumerate(self.board) if cell == '-']
    
    def step(self, action):
        """Execute action and return (next_state, reward, done)"""
        if self.board[action] != '-':
            return self.get_state(), -10, True
        
        self.board[action] = self.current_player
        
        if self.check_win(self.current_player):
            return self.get_state(), 1, True
        
        if '-' not in self.board:
            return self.get_state(), 0, True
        
        self.current_player = 'O' if self.current_player == 'X' else 'X'
        return self.get_state(), 0, False
    
    def check_win(self, player):
        """Check if player has won"""
        wins = [
            [0, 1, 2], [3, 4, 5], [6, 7, 8],
            [0, 3, 6], [1, 4, 7], [2, 5, 8],
            [0, 4, 8], [2, 4, 6]
        ]
        for combo in wins:
            if all(self.board[i] == player for i in combo):
                return True
        return False


class SymmetricQLearningAgent:
    """Tabular Q-Learning with symmetric state representation"""
    
    def __init__(self, learning_rate=0.1, gamma=0.95, epsilon=0.1):
        self.q_table = defaultdict(lambda: defaultdict(float))
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
    
    def get_symmetric_state(self, board_string, my_player):
        """Convert to symmetric representation"""
        symmetric = []
        opponent = 'O' if my_player == 'X' else 'X'
        for cell in board_string:
            if cell == my_player:
                symmetric.append('M')
            elif cell == opponent:
                symmetric.append('O')
            else:
                symmetric.append('-')
        return ''.join(symmetric)
    
    def choose_action(self, board_string, available_actions, my_player, training=True):
        """Choose action using epsilon-greedy policy"""
        state = self.get_symmetric_state(board_string, my_player)
        
        if training and random.random() < self.epsilon:
            return random.choice(available_actions)
        
        # Ensure state entry exists in Q-table
        if state not in self.q_table or not isinstance(self.q_table[state], dict):
            self.q_table[state] = defaultdict(float)
        
        q_values = [self.q_table[state][action] for action in available_actions]
        max_q = max(q_values) if q_values else 0
        best_actions = [a for a in available_actions if self.q_table[state][a] == max_q]
        return random.choice(best_actions)
    
    def update(self, state, action, reward, next_state, done, my_player):
        """Update Q-table"""
        sym_state = self.get_symmetric_state(state, my_player)
        sym_next_state = self.get_symmetric_state(next_state, my_player)
        
        # Ensure state entries exist in Q-table
        if sym_state not in self.q_table or not isinstance(self.q_table[sym_state], dict):
            self.q_table[sym_state] = defaultdict(float)
        if sym_next_state not in self.q_table or not isinstance(self.q_table[sym_next_state], dict):
            self.q_table[sym_next_state] = defaultdict(float)
        
        current_q = self.q_table[sym_state][action]
        
        if done:
            target_q = reward
        else:
            next_q_values = list(self.q_table[sym_next_state].values())
            max_next_q = max(next_q_values) if next_q_values else 0
            target_q = reward + self.gamma * max_next_q
        
        self.q_table[sym_state][action] += self.learning_rate * (target_q - current_q)


class DQNetwork(nn.Module):
    """Deep Q-Network"""
    
    def __init__(self, input_size=18, hidden_size=64, output_size=9):
        super(DQNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )
        
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.network(x)


class DQNAgent:
    """DQN Agent with symmetric state representation"""
    
    def __init__(self, learning_rate=0.0001, gamma=0.95, epsilon=0.1):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.policy_net = DQNetwork().to(self.device)
        self.target_net = DQNetwork().to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.gamma = gamma
        self.epsilon = epsilon
        
        self.memory = deque(maxlen=20000)
        self.batch_size = 32
        self.target_update_freq = 100
        self.update_counter = 0
    
    def state_to_tensor(self, board_string, my_player):
        """Convert board state to tensor"""
        my_positions = []
        opponent_positions = []
        opponent = 'O' if my_player == 'X' else 'X'
        
        for cell in board_string:
            if cell == my_player:
                my_positions.append(1.0)
                opponent_positions.append(0.0)
            elif cell == opponent:
                my_positions.append(0.0)
                opponent_positions.append(1.0)
            else:
                my_positions.append(0.0)
                opponent_positions.append(0.0)
        
        state_array = my_positions + opponent_positions
        return torch.FloatTensor(state_array).to(self.device)
    
    def choose_action(self, board_string, available_actions, my_player, training=True):
        """Choose action using epsilon-greedy policy"""
        if training and random.random() < self.epsilon:
            return random.choice(available_actions)
        
        state_tensor = self.state_to_tensor(board_string, my_player).unsqueeze(0)
        
        with torch.no_grad():
            q_values = self.policy_net(state_tensor).squeeze()
        
        action_mask = torch.full((9,), float('-inf')).to(self.device)
        action_mask[available_actions] = 0
        masked_q_values = q_values + action_mask
        
        return masked_q_values.argmax().item()
    
    def store_transition(self, state, action, reward, next_state, done, my_player):
        """Store transition in replay buffer"""
        state_tensor = self.state_to_tensor(state, my_player)
        next_state_tensor = self.state_to_tensor(next_state, my_player)
        self.memory.append((state_tensor, action, reward, next_state_tensor, done))
    
    def train_step(self):
        """Perform one training step"""
        if len(self.memory) < self.batch_size:
            return 0.0
        
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.stack(states)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.stack(next_states)
        dones = torch.FloatTensor(dones).to(self.device)
        
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze()
        
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + self.gamma * next_q * (1 - dones)
            target_q = torch.clamp(target_q, -10, 10)
        
        loss = nn.SmoothL1Loss()(current_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 0.5)
        self.optimizer.step()
        
        self.update_counter += 1
        if self.update_counter % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        
        return loss.item()


def play_competitive_game(env, agent1, agent2, agent1_player='X', training=True):
    """Play one game between two agents"""
    state = env.reset()
    done = False
    
    # Track transitions for both agents
    agent1_transitions = []
    agent2_transitions = []
    
    while not done:
        available_actions = env.get_available_actions()
        
        if env.current_player == agent1_player:
            # Agent 1's turn
            action = agent1.choose_action(state, available_actions, agent1_player, training)
            next_state, reward, done = env.step(action)
            agent1_transitions.append((state, action, reward, next_state, done))
            state = next_state
        else:
            # Agent 2's turn
            agent2_player = 'O' if agent1_player == 'X' else 'X'
            action = agent2.choose_action(state, available_actions, agent2_player, training)
            next_state, reward, done = env.step(action)
            agent2_transitions.append((state, action, reward, next_state, done))
            state = next_state
    
    # Determine outcome and update agents
    if env.check_win(agent1_player):
        outcome = 'agent1_win'
        agent1_reward = 1.0
        agent2_reward = -1.0
    elif env.check_win('O' if agent1_player == 'X' else 'X'):
        outcome = 'agent2_win'
        agent1_reward = -1.0
        agent2_reward = 1.0
    else:
        outcome = 'draw'
        agent1_reward = 0.5
        agent2_reward = 0.5
    
    # Update agents if training
    if training:
        # Update agent 1
        if agent1_transitions:
            agent1_transitions[-1] = (agent1_transitions[-1][0], agent1_transitions[-1][1], 
                                     agent1_reward, agent1_transitions[-1][3], agent1_transitions[-1][4])
            for trans in agent1_transitions:
                if isinstance(agent1, SymmetricQLearningAgent):
                    agent1.update(*trans, agent1_player)
                else:  # DQN
                    agent1.store_transition(*trans, agent1_player)
                    agent1.train_step()
        
        # Update agent 2
        agent2_player = 'O' if agent1_player == 'X' else 'X'
        if agent2_transitions:
            agent2_transitions[-1] = (agent2_transitions[-1][0], agent2_transitions[-1][1],
                                     agent2_reward, agent2_transitions[-1][3], agent2_transitions[-1][4])
            for trans in agent2_transitions:
                if isinstance(agent2, SymmetricQLearningAgent):
                    agent2.update(*trans, agent2_player)
                else:  # DQN
                    agent2.store_transition(*trans, agent2_player)
                    agent2.train_step()
    
    return outcome


def competitive_self_play(num_episodes=10000, print_freq=500):
    """Run competitive self-play between Symmetric Q-Learning and DQN"""
    
    env = TicTacToe()
    
    # Load pre-trained agents
    print("Loading pre-trained agents...")
    with open('q_agent_symmetric.pkl', 'rb') as f:
        tabular_agent_loaded = pickle.load(f)
    
    # Create new agent with same Q-table but controllable parameters
    tabular_agent = SymmetricQLearningAgent(learning_rate=0.05, gamma=0.95, epsilon=0.05)
    tabular_agent.q_table = tabular_agent_loaded.q_table  # Copy learned Q-table
    
    # Create DQN agent and load weights
    dqn_agent = DQNAgent(learning_rate=0.00005, gamma=0.95, epsilon=0.1)
    checkpoint = torch.load('dqn_agent.pth')
    dqn_agent.policy_net.load_state_dict(checkpoint['policy_net'])
    dqn_agent.target_net.load_state_dict(checkpoint['target_net'])
    
    print("Agents loaded!")
    print()
    
    # Statistics
    stats = {
        'tabular_as_x': {'wins': 0, 'losses': 0, 'draws': 0},
        'tabular_as_o': {'wins': 0, 'losses': 0, 'draws': 0},
        'dqn_as_x': {'wins': 0, 'losses': 0, 'draws': 0},
        'dqn_as_o': {'wins': 0, 'losses': 0, 'draws': 0}
    }
    
    # Learning curves
    tabular_x_wins = []
    tabular_o_wins = []
    dqn_x_wins = []
    dqn_o_wins = []
    episodes_recorded = []
    
    print("=" * 80)
    print("COMPETITIVE SELF-PLAY: SYMMETRIC Q-LEARNING vs DQN")
    print("=" * 80)
    print("Both agents continue learning during competition")
    print(f"Episodes: {num_episodes}")
    print("Roles alternate: 50% Tabular as X, 50% DQN as X")
    print("=" * 80)
    print()
    
    for episode in range(1, num_episodes + 1):
        # Alternate who plays first
        if episode % 2 == 1:
            # Tabular is X, DQN is O
            outcome = play_competitive_game(env, tabular_agent, dqn_agent, 'X', training=True)
            
            if outcome == 'agent1_win':
                stats['tabular_as_x']['wins'] += 1
                stats['dqn_as_o']['losses'] += 1
            elif outcome == 'agent2_win':
                stats['tabular_as_x']['losses'] += 1
                stats['dqn_as_o']['wins'] += 1
            else:
                stats['tabular_as_x']['draws'] += 1
                stats['dqn_as_o']['draws'] += 1
        else:
            # DQN is X, Tabular is O
            outcome = play_competitive_game(env, dqn_agent, tabular_agent, 'X', training=True)
            
            if outcome == 'agent1_win':
                stats['dqn_as_x']['wins'] += 1
                stats['tabular_as_o']['losses'] += 1
            elif outcome == 'agent2_win':
                stats['dqn_as_x']['losses'] += 1
                stats['tabular_as_o']['wins'] += 1
            else:
                stats['dqn_as_x']['draws'] += 1
                stats['tabular_as_o']['draws'] += 1
        
        # Record stats
        if episode % print_freq == 0:
            total_tab_x = sum(stats['tabular_as_x'].values())
            total_tab_o = sum(stats['tabular_as_o'].values())
            total_dqn_x = sum(stats['dqn_as_x'].values())
            total_dqn_o = sum(stats['dqn_as_o'].values())
            
            tab_x_win_rate = stats['tabular_as_x']['wins'] / total_tab_x * 100 if total_tab_x > 0 else 0
            tab_o_win_rate = stats['tabular_as_o']['wins'] / total_tab_o * 100 if total_tab_o > 0 else 0
            dqn_x_win_rate = stats['dqn_as_x']['wins'] / total_dqn_x * 100 if total_dqn_x > 0 else 0
            dqn_o_win_rate = stats['dqn_as_o']['wins'] / total_dqn_o * 100 if total_dqn_o > 0 else 0
            
            tabular_x_wins.append(tab_x_win_rate)
            tabular_o_wins.append(tab_o_win_rate)
            dqn_x_wins.append(dqn_x_win_rate)
            dqn_o_wins.append(dqn_o_win_rate)
            episodes_recorded.append(episode)
            
            print(f"Episode {episode}/{num_episodes}")
            print(f"  Tabular Agent: X={tab_x_win_rate:.1f}% wins, O={tab_o_win_rate:.1f}% wins")
            print(f"  DQN Agent:     X={dqn_x_win_rate:.1f}% wins, O={dqn_o_win_rate:.1f}% wins")
            print()
            
            # Reset window stats
            stats = {
                'tabular_as_x': {'wins': 0, 'losses': 0, 'draws': 0},
                'tabular_as_o': {'wins': 0, 'losses': 0, 'draws': 0},
                'dqn_as_x': {'wins': 0, 'losses': 0, 'draws': 0},
                'dqn_as_o': {'wins': 0, 'losses': 0, 'draws': 0}
            }
    
    print("=" * 80)
    print("SELF-PLAY COMPLETE")
    print("=" * 80)
    
    # Create visualizations
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Win rates over time - Tabular
    ax1 = axes[0, 0]
    ax1.plot(episodes_recorded, tabular_x_wins, label='Tabular as X', linewidth=2, color='#4472C4', marker='o')
    ax1.plot(episodes_recorded, tabular_o_wins, label='Tabular as O', linewidth=2, color='#ED7D31', marker='s')
    ax1.set_xlabel('Episode', fontsize=12)
    ax1.set_ylabel('Win Rate (%)', fontsize=12)
    ax1.set_title('Tabular Q-Learning Performance vs DQN', fontsize=14, weight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 100)
    
    # 2. Win rates over time - DQN
    ax2 = axes[0, 1]
    ax2.plot(episodes_recorded, dqn_x_wins, label='DQN as X', linewidth=2, color='#70AD47', marker='o')
    ax2.plot(episodes_recorded, dqn_o_wins, label='DQN as O', linewidth=2, color='#FFC000', marker='s')
    ax2.set_xlabel('Episode', fontsize=12)
    ax2.set_ylabel('Win Rate (%)', fontsize=12)
    ax2.set_title('DQN Performance vs Tabular Q-Learning', fontsize=14, weight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 100)
    
    # 3. Combined comparison
    ax3 = axes[1, 0]
    ax3.plot(episodes_recorded, tabular_x_wins, label='Tabular as X', linewidth=2.5, 
             color='#4472C4', marker='o', markersize=6)
    ax3.plot(episodes_recorded, dqn_x_wins, label='DQN as X', linewidth=2.5, 
             color='#70AD47', marker='s', markersize=6)
    ax3.set_xlabel('Episode', fontsize=12)
    ax3.set_ylabel('Win Rate (%)', fontsize=12)
    ax3.set_title('First Player (X) Performance Comparison', fontsize=14, weight='bold')
    ax3.legend(fontsize=11)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(0, 100)
    
    # 4. Average performance
    ax4 = axes[1, 1]
    agents = ['Tabular\nQ-Learning', 'DQN']
    avg_tab = (np.mean(tabular_x_wins) + np.mean(tabular_o_wins)) / 2
    avg_dqn = (np.mean(dqn_x_wins) + np.mean(dqn_o_wins)) / 2
    avg_tab_x = np.mean(tabular_x_wins)
    avg_tab_o = np.mean(tabular_o_wins)
    avg_dqn_x = np.mean(dqn_x_wins)
    avg_dqn_o = np.mean(dqn_o_wins)
    
    x_pos = np.arange(len(agents))
    width = 0.25
    
    bars1 = ax4.bar(x_pos - width, [avg_tab_x, avg_dqn_x], width, 
                    label='As X (First)', color='#4472C4')
    bars2 = ax4.bar(x_pos, [avg_tab_o, avg_dqn_o], width, 
                    label='As O (Second)', color='#ED7D31')
    bars3 = ax4.bar(x_pos + width, [avg_tab, avg_dqn], width, 
                    label='Average', color='#70AD47')
    
    ax4.set_ylabel('Average Win Rate (%)', fontsize=12)
    ax4.set_title('Overall Performance in Competitive Self-Play', fontsize=14, weight='bold')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(agents)
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.set_ylim(0, 100)
    
    # Add value labels
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 2,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
    
    plt.suptitle('Competitive Self-Play: Symmetric Q-Learning vs DQN\nBoth Agents Learning Simultaneously',
                 fontsize=16, weight='bold', y=0.995)
    
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig('competitive_selfplay_results.png', dpi=300, bbox_inches='tight')
    print("📊 Saved results to 'competitive_selfplay_results.png'")
    print()
    
    # Final summary
    print("FINAL STATISTICS:")
    print(f"  Tabular Q-Learning: Avg {avg_tab:.1f}% wins (X: {avg_tab_x:.1f}%, O: {avg_tab_o:.1f}%)")
    print(f"  DQN:                Avg {avg_dqn:.1f}% wins (X: {avg_dqn_x:.1f}%, O: {avg_dqn_o:.1f}%)")
    print()
    
    if avg_tab > avg_dqn:
        diff = avg_tab - avg_dqn
        print(f"🏆 WINNER: Tabular Q-Learning (+{diff:.1f} percentage points)")
    else:
        diff = avg_dqn - avg_tab
        print(f"🏆 WINNER: DQN (+{diff:.1f} percentage points)")
    
    print()
    print("=" * 80)


def play_until_dqn_wins(print_freq=500, check_freq=1000, max_episodes=100000):
    """Keep playing until DQN pulls ahead of Tabular Q-Learning"""
    
    env = TicTacToe()
    
    # Load pre-trained agents
    print("Loading pre-trained agents...")
    with open('q_agent_symmetric.pkl', 'rb') as f:
        tabular_agent_loaded = pickle.load(f)
    
    # Create new agent with same Q-table but controllable parameters
    tabular_agent = SymmetricQLearningAgent(learning_rate=0.05, gamma=0.95, epsilon=0.05)
    tabular_agent.q_table = tabular_agent_loaded.q_table
    
    # Create DQN agent and load weights
    dqn_agent = DQNAgent(learning_rate=0.0001, gamma=0.95, epsilon=0.15)
    checkpoint = torch.load('dqn_agent.pth')
    dqn_agent.policy_net.load_state_dict(checkpoint['policy_net'])
    dqn_agent.target_net.load_state_dict(checkpoint['target_net'])
    
    print("Agents loaded!")
    print()
    
    # Statistics tracking
    window_stats = {
        'tabular_as_x': {'wins': 0, 'losses': 0, 'draws': 0},
        'tabular_as_o': {'wins': 0, 'losses': 0, 'draws': 0},
        'dqn_as_x': {'wins': 0, 'losses': 0, 'draws': 0},
        'dqn_as_o': {'wins': 0, 'losses': 0, 'draws': 0}
    }
    
    # Overall statistics
    overall_stats = {
        'tabular_as_x': {'wins': 0, 'losses': 0, 'draws': 0},
        'tabular_as_o': {'wins': 0, 'losses': 0, 'draws': 0},
        'dqn_as_x': {'wins': 0, 'losses': 0, 'draws': 0},
        'dqn_as_o': {'wins': 0, 'losses': 0, 'draws': 0}
    }
    
    # Learning curves
    tabular_x_wins = []
    tabular_o_wins = []
    dqn_x_wins = []
    dqn_o_wins = []
    tabular_avg = []
    dqn_avg = []
    episodes_recorded = []
    
    print("=" * 80)
    print("EXTENDED COMPETITIVE SELF-PLAY: TRAINING UNTIL DQN PULLS AHEAD")
    print("=" * 80)
    print("Both agents continue learning during competition")
    print(f"Maximum episodes: {max_episodes}")
    print("Stopping condition: DQN average win rate > Tabular average win rate")
    print("=" * 80)
    print()
    
    episode = 0
    dqn_ahead = False
    
    while episode < max_episodes and not dqn_ahead:
        episode += 1
        
        # Alternate who plays first
        if episode % 2 == 1:
            # Tabular is X, DQN is O
            outcome = play_competitive_game(env, tabular_agent, dqn_agent, 'X', training=True)
            
            if outcome == 'agent1_win':
                window_stats['tabular_as_x']['wins'] += 1
                overall_stats['tabular_as_x']['wins'] += 1
                window_stats['dqn_as_o']['losses'] += 1
                overall_stats['dqn_as_o']['losses'] += 1
            elif outcome == 'agent2_win':
                window_stats['tabular_as_x']['losses'] += 1
                overall_stats['tabular_as_x']['losses'] += 1
                window_stats['dqn_as_o']['wins'] += 1
                overall_stats['dqn_as_o']['wins'] += 1
            else:
                window_stats['tabular_as_x']['draws'] += 1
                overall_stats['tabular_as_x']['draws'] += 1
                window_stats['dqn_as_o']['draws'] += 1
                overall_stats['dqn_as_o']['draws'] += 1
        else:
            # DQN is X, Tabular is O
            outcome = play_competitive_game(env, dqn_agent, tabular_agent, 'X', training=True)
            
            if outcome == 'agent1_win':
                window_stats['dqn_as_x']['wins'] += 1
                overall_stats['dqn_as_x']['wins'] += 1
                window_stats['tabular_as_o']['losses'] += 1
                overall_stats['tabular_as_o']['losses'] += 1
            elif outcome == 'agent2_win':
                window_stats['dqn_as_x']['losses'] += 1
                overall_stats['dqn_as_x']['losses'] += 1
                window_stats['tabular_as_o']['wins'] += 1
                overall_stats['tabular_as_o']['wins'] += 1
            else:
                window_stats['dqn_as_x']['draws'] += 1
                overall_stats['dqn_as_x']['draws'] += 1
                window_stats['tabular_as_o']['draws'] += 1
                overall_stats['tabular_as_o']['draws'] += 1
        
        # Print progress
        if episode % print_freq == 0:
            total_tab_x = sum(window_stats['tabular_as_x'].values())
            total_tab_o = sum(window_stats['tabular_as_o'].values())
            total_dqn_x = sum(window_stats['dqn_as_x'].values())
            total_dqn_o = sum(window_stats['dqn_as_o'].values())
            
            tab_x_win_rate = window_stats['tabular_as_x']['wins'] / total_tab_x * 100 if total_tab_x > 0 else 0
            tab_o_win_rate = window_stats['tabular_as_o']['wins'] / total_tab_o * 100 if total_tab_o > 0 else 0
            dqn_x_win_rate = window_stats['dqn_as_x']['wins'] / total_dqn_x * 100 if total_dqn_x > 0 else 0
            dqn_o_win_rate = window_stats['dqn_as_o']['wins'] / total_dqn_o * 100 if total_dqn_o > 0 else 0
            
            tabular_x_wins.append(tab_x_win_rate)
            tabular_o_wins.append(tab_o_win_rate)
            dqn_x_wins.append(dqn_x_win_rate)
            dqn_o_wins.append(dqn_o_win_rate)
            episodes_recorded.append(episode)
            
            tab_avg_rate = (tab_x_win_rate + tab_o_win_rate) / 2
            dqn_avg_rate = (dqn_x_win_rate + dqn_o_win_rate) / 2
            tabular_avg.append(tab_avg_rate)
            dqn_avg.append(dqn_avg_rate)
            
            print(f"Episode {episode}/{max_episodes}")
            print(f"  Tabular: X={tab_x_win_rate:.1f}%, O={tab_o_win_rate:.1f}%, Avg={tab_avg_rate:.1f}%")
            print(f"  DQN:     X={dqn_x_win_rate:.1f}%, O={dqn_o_win_rate:.1f}%, Avg={dqn_avg_rate:.1f}%")
            print()
            
            # Reset window stats
            window_stats = {
                'tabular_as_x': {'wins': 0, 'losses': 0, 'draws': 0},
                'tabular_as_o': {'wins': 0, 'losses': 0, 'draws': 0},
                'dqn_as_x': {'wins': 0, 'losses': 0, 'draws': 0},
                'dqn_as_o': {'wins': 0, 'losses': 0, 'draws': 0}
            }
        
        # Check if DQN is ahead (every check_freq episodes)
        if episode % check_freq == 0 and episode > 5000:
            # Calculate overall averages
            total_tab_x = sum(overall_stats['tabular_as_x'].values())
            total_tab_o = sum(overall_stats['tabular_as_o'].values())
            total_dqn_x = sum(overall_stats['dqn_as_x'].values())
            total_dqn_o = sum(overall_stats['dqn_as_o'].values())
            
            overall_tab_x = overall_stats['tabular_as_x']['wins'] / total_tab_x * 100 if total_tab_x > 0 else 0
            overall_tab_o = overall_stats['tabular_as_o']['wins'] / total_tab_o * 100 if total_tab_o > 0 else 0
            overall_dqn_x = overall_stats['dqn_as_x']['wins'] / total_dqn_x * 100 if total_dqn_x > 0 else 0
            overall_dqn_o = overall_stats['dqn_as_o']['wins'] / total_dqn_o * 100 if total_dqn_o > 0 else 0
            
            overall_tab_avg = (overall_tab_x + overall_tab_o) / 2
            overall_dqn_avg = (overall_dqn_x + overall_dqn_o) / 2
            
            if overall_dqn_avg > overall_tab_avg:
                print("=" * 80)
                print(f"🎉 DQN PULLED AHEAD AT EPISODE {episode}!")
                print(f"  DQN overall average: {overall_dqn_avg:.2f}%")
                print(f"  Tabular overall average: {overall_tab_avg:.2f}%")
                print(f"  Difference: +{overall_dqn_avg - overall_tab_avg:.2f} percentage points")
                print("=" * 80)
                print()
                dqn_ahead = True
    
    # Final results
    if not dqn_ahead:
        print("=" * 80)
        print(f"REACHED MAXIMUM EPISODES ({max_episodes}) - DQN DID NOT PULL AHEAD")
        print("=" * 80)
        print()
    
    # Calculate final overall stats
    total_tab_x = sum(overall_stats['tabular_as_x'].values())
    total_tab_o = sum(overall_stats['tabular_as_o'].values())
    total_dqn_x = sum(overall_stats['dqn_as_x'].values())
    total_dqn_o = sum(overall_stats['dqn_as_o'].values())
    
    final_tab_x = overall_stats['tabular_as_x']['wins'] / total_tab_x * 100 if total_tab_x > 0 else 0
    final_tab_o = overall_stats['tabular_as_o']['wins'] / total_tab_o * 100 if total_tab_o > 0 else 0
    final_dqn_x = overall_stats['dqn_as_x']['wins'] / total_dqn_x * 100 if total_dqn_x > 0 else 0
    final_dqn_o = overall_stats['dqn_as_o']['wins'] / total_dqn_o * 100 if total_dqn_o > 0 else 0
    
    final_tab_avg = (final_tab_x + final_tab_o) / 2
    final_dqn_avg = (final_dqn_x + final_dqn_o) / 2
    
    print("FINAL OVERALL STATISTICS:")
    print(f"  Total episodes: {episode}")
    print(f"  Tabular: X={final_tab_x:.1f}%, O={final_tab_o:.1f}%, Avg={final_tab_avg:.1f}%")
    print(f"  DQN:     X={final_dqn_x:.1f}%, O={final_dqn_o:.1f}%, Avg={final_dqn_avg:.1f}%")
    print()
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Average win rates over time
    ax1 = axes[0, 0]
    ax1.plot(episodes_recorded, tabular_avg, label='Tabular Q-Learning', 
             linewidth=2.5, color='#4472C4', marker='o', markersize=4)
    ax1.plot(episodes_recorded, dqn_avg, label='DQN', 
             linewidth=2.5, color='#ED7D31', marker='s', markersize=4)
    ax1.set_xlabel('Episode', fontsize=12)
    ax1.set_ylabel('Average Win Rate (%)', fontsize=12)
    ax1.set_title('Overall Performance: Will DQN Catch Up?', fontsize=14, weight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 100)
    
    if dqn_ahead:
        ax1.axvline(x=episode, color='green', linestyle='--', linewidth=2, alpha=0.7)
        ax1.text(episode, 90, f'DQN wins!\nEp {episode}', ha='center', 
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    # 2. Tabular performance
    ax2 = axes[0, 1]
    ax2.plot(episodes_recorded, tabular_x_wins, label='As X (First)', 
             linewidth=2, color='#4472C4', marker='o', markersize=3)
    ax2.plot(episodes_recorded, tabular_o_wins, label='As O (Second)', 
             linewidth=2, color='#70AD47', marker='s', markersize=3)
    ax2.set_xlabel('Episode', fontsize=12)
    ax2.set_ylabel('Win Rate (%)', fontsize=12)
    ax2.set_title('Tabular Q-Learning Performance', fontsize=14, weight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 100)
    
    # 3. DQN performance
    ax3 = axes[1, 0]
    ax3.plot(episodes_recorded, dqn_x_wins, label='As X (First)', 
             linewidth=2, color='#ED7D31', marker='o', markersize=3)
    ax3.plot(episodes_recorded, dqn_o_wins, label='As O (Second)', 
             linewidth=2, color='#FFC000', marker='s', markersize=3)
    ax3.set_xlabel('Episode', fontsize=12)
    ax3.set_ylabel('Win Rate (%)', fontsize=12)
    ax3.set_title('DQN Performance (Learning Over Time)', fontsize=14, weight='bold')
    ax3.legend(fontsize=11)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(0, 100)
    
    # 4. Gap analysis
    ax4 = axes[1, 1]
    gap = [t - d for t, d in zip(tabular_avg, dqn_avg)]
    colors = ['green' if g < 0 else 'red' for g in gap]
    ax4.plot(episodes_recorded, gap, linewidth=2.5, color='purple', marker='o', markersize=4)
    ax4.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax4.fill_between(episodes_recorded, 0, gap, where=[g > 0 for g in gap], 
                     color='red', alpha=0.3, label='Tabular ahead')
    ax4.fill_between(episodes_recorded, 0, gap, where=[g < 0 for g in gap], 
                     color='green', alpha=0.3, label='DQN ahead')
    ax4.set_xlabel('Episode', fontsize=12)
    ax4.set_ylabel('Performance Gap (Tabular - DQN) %', fontsize=12)
    ax4.set_title('Lead Changes Over Time', fontsize=14, weight='bold')
    ax4.legend(fontsize=11)
    ax4.grid(True, alpha=0.3)
    
    if dqn_ahead:
        ax4.axvline(x=episode, color='green', linestyle='--', linewidth=2, alpha=0.7)
    
    plt.suptitle(f'Extended Training: {"DQN Victory!" if dqn_ahead else "Tabular Still Leads"}\nTotal Episodes: {episode}',
                 fontsize=16, weight='bold', y=0.995)
    
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig('extended_selfplay_results.png', dpi=300, bbox_inches='tight')
    print("📊 Saved results to 'extended_selfplay_results.png'")
    print()
    
    return dqn_ahead, episode


if __name__ == "__main__":
    dqn_won, episodes = play_until_dqn_wins(print_freq=500, check_freq=1000, max_episodes=100000)
    
    if dqn_won:
        print(f"✅ DQN successfully pulled ahead after {episodes} episodes!")
    else:
        print(f"❌ DQN did not pull ahead within {episodes} episodes")
        print("   Tabular Q-Learning maintains superiority on this discrete game.")
    
    print("\nDone!")
