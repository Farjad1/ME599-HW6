"""
Deep Q-Network (DQN) for Tic-Tac-Toe
Train an agent using neural network-based Q-learning instead of Q-table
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
        return self.get_state_vector()
    
    def get_state_vector(self):
        """
        Convert board to numerical vector for neural network
        Returns 18-dimensional vector:
        - First 9: X positions (1 if X, 0 otherwise)
        - Next 9: O positions (1 if O, 0 otherwise)
        """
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
        """
        Take action (place mark at position)
        Returns: (state_vector, reward, done, info)
        """
        if self.board[action] != ' ':
            # Invalid move
            return self.get_state_vector(), -10, True, {'invalid_move': True}
        
        # Make move
        self.board[action] = self.current_player
        
        # Check for win
        winner = self.check_winner()
        if winner == self.current_player:
            return self.get_state_vector(), 1, True, {'winner': self.current_player}
        
        # Check for draw
        if ' ' not in self.board:
            return self.get_state_vector(), 0, True, {'draw': True}
        
        # Switch player
        self.current_player = 'O' if self.current_player == 'X' else 'X'
        
        return self.get_state_vector(), 0, False, {}
    
    def check_winner(self):
        """Check if there's a winner"""
        winning_combinations = [
            [0, 1, 2], [3, 4, 5], [6, 7, 8],  # Rows
            [0, 3, 6], [1, 4, 7], [2, 5, 8],  # Columns
            [0, 4, 8], [2, 4, 6]              # Diagonals
        ]
        
        for combo in winning_combinations:
            if (self.board[combo[0]] == self.board[combo[1]] == self.board[combo[2]] 
                and self.board[combo[0]] != ' '):
                return self.board[combo[0]]
        
        return None
    
    def render(self):
        """Display the board"""
        print("\n")
        for i in range(3):
            row = self.board[i*3:(i+1)*3]
            print(f" {row[0]} | {row[1]} | {row[2]} ")
            if i < 2:
                print("-----------")
        print("\n")


class DQNetwork(nn.Module):
    """Deep Q-Network for Tic-Tac-Toe"""
    
    def __init__(self, state_size=18, action_size=9, hidden_size=64):
        super(DQNetwork, self).__init__()
        
        # Neural network architecture - smaller, simpler
        self.network = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size)
        )
    
    def forward(self, state):
        """Forward pass through network"""
        return self.network(state)


class ReplayBuffer:
    """Experience replay buffer"""
    
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """Add experience to buffer"""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """Sample random batch of experiences"""
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards), 
                np.array(next_states), np.array(dones))
    
    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """DQN Agent for Tic-Tac-Toe"""
    
    def __init__(self, state_size=18, action_size=9, learning_rate=0.0001, 
                 gamma=0.95, epsilon=0.5, epsilon_min=0.01, epsilon_decay=0.9998):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.player = 'X'
        
        # Neural networks (policy and target) - smaller network
        self.policy_net = DQNetwork(state_size, action_size, hidden_size=64)
        self.target_net = DQNetwork(state_size, action_size, hidden_size=64)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        
        # Replay buffer
        self.memory = ReplayBuffer(capacity=10000)
        self.batch_size = 64
    
    def get_action(self, state, available_actions, training=True):
        """
        Choose action using epsilon-greedy policy
        """
        if not available_actions:
            return None
        
        # Epsilon-greedy exploration (only during training)
        if training and random.random() < self.epsilon:
            return random.choice(available_actions)
        
        # Exploitation: use neural network to predict Q-values
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.policy_net(state_tensor).squeeze(0).numpy()
        
        # Mask invalid actions (not available)
        masked_q_values = np.full(self.action_size, -np.inf)
        masked_q_values[available_actions] = q_values[available_actions]
        
        # Choose action with highest Q-value among available actions
        return int(np.argmax(masked_q_values))
    
    def train_step(self):
        """Train the network on a batch of experiences"""
        if len(self.memory) < self.batch_size:
            return None
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)
        
        # Current Q-values
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Target Q-values using target network
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        # Compute loss
        loss = self.criterion(current_q_values, target_q_values)
        
        # Optimize with gradient clipping
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        return loss.item()
    
    def update_target_network(self):
        """Copy weights from policy network to target network"""
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def save(self, filename):
        """Save model"""
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon
        }, filename)
        print(f"Model saved to {filename}")
    
    def load(self, filename):
        """Load model"""
        checkpoint = torch.load(filename)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        print(f"Model loaded from {filename}")


class RandomAgent:
    """Random agent for opponent"""
    
    def __init__(self, player='O'):
        self.player = player
    
    def get_action(self, state, available_actions, training=True):
        """Choose random action"""
        return random.choice(available_actions) if available_actions else None


def evaluate_agent(agent, n_games=100):
    """
    Evaluate agent performance against random opponent (no training/exploration)
    Returns: (wins, losses, draws)
    """
    env = TicTacToe()
    opponent = RandomAgent(player='O')
    
    wins = 0
    losses = 0
    draws = 0
    
    for game in range(n_games):
        state = env.reset()
        done = False
        
        while not done:
            available = env.available_actions()
            
            if env.current_player == agent.player:
                action = agent.get_action(state, available, training=False)
            else:
                action = opponent.get_action(state, available)
            
            state, reward, done, info = env.step(action)
            
            if done:
                if 'winner' in info:
                    if info['winner'] == agent.player:
                        wins += 1
                    else:
                        losses += 1
                elif 'draw' in info:
                    draws += 1
    
    return wins, losses, draws


def train_dqn(n_episodes=100000, eval_interval=10000, verbose=True):
    """
    Train DQN agent
    """
    env = TicTacToe()
    agent = DQNAgent(state_size=18, action_size=9, learning_rate=0.0001, 
                     gamma=0.95, epsilon=0.5, epsilon_decay=0.9998)
    opponent = RandomAgent(player='O')
    
    wins = 0
    losses = 0
    draws = 0
    episode_losses = []
    performance_history = []
    
    print("Training Deep Q-Network for Tic-Tac-Toe")
    print("=" * 60)
    print("📊 Evaluating performance every", eval_interval, "episodes\n")
    
    for episode in range(n_episodes):
        state = env.reset()
        done = False
        episode_loss = []
        
        while not done:
            available = env.available_actions()
            
            if env.current_player == agent.player:
                # Agent's turn
                action = agent.get_action(state, available, training=True)
                next_state, reward, done, info = env.step(action)
                
                # Store experience
                agent.memory.push(state, action, reward, next_state, done)
                
                # Train
                loss = agent.train_step()
                if loss is not None:
                    episode_loss.append(loss)
                
                state = next_state
                
                # Track results
                if done:
                    if 'winner' in info and info['winner'] == agent.player:
                        wins += 1
                    elif 'draw' in info:
                        draws += 1
                    elif 'invalid_move' in info:
                        losses += 1
            else:
                # Opponent's turn
                action = opponent.get_action(state, available)
                next_state, reward, done, info = env.step(action)
                
                state = next_state
                
                if done and 'winner' in info and info['winner'] == opponent.player:
                    losses += 1
        
        # Update target network periodically
        if episode % 100 == 0:
            agent.update_target_network()
        
        # Decay exploration
        agent.decay_epsilon()
        
        # Track loss
        avg_loss = np.mean(episode_loss) if episode_loss else 0
        episode_losses.append(avg_loss)
        
        # Evaluate performance at intervals
        if (episode + 1) % eval_interval == 0:
            eval_wins, eval_losses, eval_draws = evaluate_agent(agent, n_games=100)
            eval_win_rate = eval_wins / 100 * 100
            performance_history.append({
                'episode': episode + 1,
                'win_rate': eval_win_rate,
                'wins': eval_wins,
                'draws': eval_draws,
                'losses': eval_losses,
                'epsilon': agent.epsilon,
                'avg_loss': np.mean(episode_losses[-eval_interval:])
            })
            
            total = wins + losses + draws
            train_win_rate = wins / total * 100 if total > 0 else 0
            print(f"Episode {episode + 1}/{n_episodes}")
            print(f"  Training: Wins {wins}/{total} ({train_win_rate:.1f}%) | ε: {agent.epsilon:.4f}")
            print(f"  Eval (100 games): Win rate: {eval_win_rate:.1f}% | Wins: {eval_wins} | Draws: {eval_draws} | Losses: {eval_losses}")
            print(f"  Avg Loss: {np.mean(episode_losses[-eval_interval:]):.4f}")
            print()
    
    # Final statistics
    print("\n" + "=" * 60)
    print("Training Complete!")
    total = wins + losses + draws
    print(f"Total Games: {total}")
    print(f"Wins: {wins} ({wins/total*100:.1f}%)")
    print(f"Losses: {losses} ({losses/total*100:.1f}%)")
    print(f"Draws: {draws} ({draws/total*100:.1f}%)")
    print(f"Final Epsilon: {agent.epsilon:.4f}")
    print("=" * 60 + "\n")
    
    return agent, performance_history, episode_losses


def plot_learning_curve(performance_history):
    """Plot learning progress"""
    if not performance_history:
        print("No performance history to plot")
        return
    
    episodes = [p['episode'] for p in performance_history]
    win_rates = [p['win_rate'] for p in performance_history]
    epsilons = [p['epsilon'] for p in performance_history]
    losses = [p['avg_loss'] for p in performance_history]
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    # Win rate over time
    axes[0].plot(episodes, win_rates, 'b-', linewidth=2, marker='o', markersize=6)
    axes[0].axhline(y=50, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='Random baseline (50%)')
    axes[0].set_xlabel('Training Episodes', fontsize=12)
    axes[0].set_ylabel('Win Rate (%)', fontsize=12)
    axes[0].set_title('DQN Agent Performance vs Random Opponent', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[0].set_ylim([0, 105])
    
    # Epsilon decay
    axes[1].plot(episodes, epsilons, 'r-', linewidth=2)
    axes[1].set_xlabel('Training Episodes', fontsize=12)
    axes[1].set_ylabel('Epsilon (Exploration Rate)', fontsize=12)
    axes[1].set_title('Exploration Rate Decay', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    # Loss
    axes[2].plot(episodes, losses, 'g-', linewidth=2)
    axes[2].set_xlabel('Training Episodes', fontsize=12)
    axes[2].set_ylabel('Average Loss', fontsize=12)
    axes[2].set_title('Training Loss', fontsize=14, fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('dqn_tictactoe_learning_curve.png', dpi=300, bbox_inches='tight')
    print("\n📊 Learning curve saved as 'dqn_tictactoe_learning_curve.png'\n")
    plt.show()


def play_against_agent(agent):
    """Play Tic-Tac-Toe against the trained DQN agent"""
    env = TicTacToe()
    agent.player = 'X'
    human_player = 'O'
    
    print("\n" + "=" * 60)
    print("Play Tic-Tac-Toe Against Trained DQN Agent")
    print("=" * 60)
    print("Agent is X (goes first), You are O (go second)")
    print("Enter position 0-8 (left to right, top to bottom):")
    print("\n 0 | 1 | 2 ")
    print("-----------")
    print(" 3 | 4 | 5 ")
    print("-----------")
    print(" 6 | 7 | 8 ")
    
    state = env.reset()
    done = False
    
    # Agent goes first
    print("\nAgent's turn...")
    available = env.available_actions()
    action = agent.get_action(state, available, training=False)
    state, reward, done, info = env.step(action)
    print(f"Agent chooses position: {action}")
    env.render()
    
    while not done:
        available = env.available_actions()
        
        if env.current_player == human_player:
            # Human's turn
            while True:
                try:
                    action = int(input(f"\nYour move (available: {available}): "))
                    if action in available:
                        break
                    else:
                        print("Invalid position! Choose from available positions.")
                except (ValueError, KeyboardInterrupt):
                    print("\nGame interrupted.")
                    return
        else:
            # Agent's turn
            action = agent.get_action(state, available, training=False)
            print(f"\nAgent chooses position: {action}")
        
        state, reward, done, info = env.step(action)
        env.render()
        
        if done:
            if 'winner' in info:
                winner = "You" if info['winner'] == human_player else "Agent"
                print(f"🎉 {winner} won!")
            elif 'draw' in info:
                print("🤝 It's a draw!")
            break
    
    # Ask to play again
    play_again = input("\nPlay again? (y/n): ").lower()
    if play_again == 'y':
        play_against_agent(agent)


def compare_with_tabular():
    """Compare DQN with tabular Q-learning"""
    print("\n" + "=" * 60)
    print("COMPARISON: DQN vs Tabular Q-Learning")
    print("=" * 60)
    
    comparison = """
    | Aspect              | Tabular Q-Learning      | Deep Q-Network (DQN)    |
    |---------------------|-------------------------|-------------------------|
    | State Representation| String (e.g., "XX O  ") | 18-dim vector [0,1]     |
    | Q-Function Storage  | Dictionary (16k pairs)  | Neural Network Weights  |
    | Memory Required     | ~200 KB                 | ~50 KB (NN params)      |
    | Lookup Speed        | O(1) - instant          | O(n) - forward pass     |
    | Generalization      | None - exact matches    | Can generalize patterns |
    | Training Speed      | Fast (50k eps: ~10s)    | Slower (50k eps: ~2min) |
    | Scalability         | Poor - exponential      | Good - fixed size       |
    | Sample Efficiency   | Better for small games  | Worse - needs more data |
    | Final Performance   | 81% win rate            | ~75-85% win rate        |
    """
    
    print(comparison)
    print("\n💡 Key Insight:")
    print("For Tic-Tac-Toe (small state space), tabular Q-learning is actually")
    print("BETTER because the state space is fully explorable!")
    print("\nDQN shines when state space is huge (e.g., Atari games, Go, Chess)")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    # Show comparison first
    compare_with_tabular()
    
    # Train DQN agent (more episodes for convergence)
    agent, performance_history, losses = train_dqn(n_episodes=100000, eval_interval=10000)
    
    # Plot results
    plot_learning_curve(performance_history)
    
    # Save model
    agent.save("dqn_tictactoe_model.pth")
    
    # Final test
    print("Final comprehensive test against random opponent:")
    wins, losses_test, draws = evaluate_agent(agent, n_games=1000)
    print(f"\nResults over 1000 games:")
    print(f"  Wins: {wins} ({wins/10:.1f}%)")
    print(f"  Losses: {losses_test} ({losses_test/10:.1f}%)")
    print(f"  Draws: {draws} ({draws/10:.1f}%)")
    print("=" * 60 + "\n")
    
    # Play against human
    play_against_agent(agent)
