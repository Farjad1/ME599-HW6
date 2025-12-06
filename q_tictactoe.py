"""
Q-Learning for Tic-Tac-Toe
Train an agent to play Tic-Tac-Toe using tabular Q-learning
"""

import numpy as np
import pickle
from collections import defaultdict
import random
import matplotlib.pyplot as plt


class TicTacToe:
    """Tic-Tac-Toe environment"""
    
    def __init__(self):
        self.board = [' '] * 9  # 3x3 board flattened
        self.current_player = 'X'
        
    def reset(self):
        """Reset the game"""
        self.board = [' '] * 9
        self.current_player = 'X'
        return self.get_state()
    
    def get_state(self):
        """Get current board state as a string"""
        return ''.join(self.board)
    
    def available_actions(self):
        """Return list of available positions (0-8)"""
        return [i for i, cell in enumerate(self.board) if cell == ' ']
    
    def step(self, action):
        """
        Take action (place mark at position)
        Returns: (state, reward, done, info)
        """
        if self.board[action] != ' ':
            # Invalid move
            return self.get_state(), -10, True, {'invalid_move': True}
        
        # Make move
        self.board[action] = self.current_player
        
        # Check for win
        winner = self.check_winner()
        if winner == self.current_player:
            return self.get_state(), 1, True, {'winner': self.current_player}
        
        # Check for draw
        if ' ' not in self.board:
            return self.get_state(), 0, True, {'draw': True}
        
        # Switch player
        self.current_player = 'O' if self.current_player == 'X' else 'X'
        
        return self.get_state(), 0, False, {}
    
    def check_winner(self):
        """Check if there's a winner"""
        # All possible winning combinations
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


class QLearningAgent:
    """Q-Learning agent for Tic-Tac-Toe"""
    
    def __init__(self, player='X', learning_rate=0.1, discount_factor=0.95, epsilon=0.1):
        self.player = player
        self.opponent = 'O' if player == 'X' else 'X'
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        
        # Q-table: {(state, action): value}
        self.q_table = defaultdict(float)
        
    def get_q_value(self, state, action):
        """Get Q-value for state-action pair"""
        return self.q_table[(state, action)]
    
    def get_action(self, state, available_actions, training=True):
        """
        Choose action using epsilon-greedy policy
        
        Args:
            state: Current board state
            available_actions: List of valid positions
            training: If True, use epsilon-greedy; if False, always exploit
        """
        if not available_actions:
            return None
        
        # Epsilon-greedy exploration (only during training)
        if training and random.random() < self.epsilon:
            return random.choice(available_actions)
        
        # Exploitation: choose action with highest Q-value
        q_values = [self.get_q_value(state, action) for action in available_actions]
        max_q = max(q_values)
        
        # If multiple actions have same max Q-value, choose randomly among them
        best_actions = [action for action, q in zip(available_actions, q_values) if q == max_q]
        return random.choice(best_actions)
    
    def update_q_value(self, state, action, reward, next_state, next_available_actions, done):
        """
        Update Q-value using Q-learning update rule
        Q(s,a) ← Q(s,a) + α[r + γ·max_a' Q(s',a') - Q(s,a)]
        """
        current_q = self.get_q_value(state, action)
        
        if done:
            # Terminal state: no future rewards
            target = reward
        else:
            # Get max Q-value for next state
            if next_available_actions:
                next_q_values = [self.get_q_value(next_state, a) for a in next_available_actions]
                max_next_q = max(next_q_values)
            else:
                max_next_q = 0
            
            target = reward + self.gamma * max_next_q
        
        # Q-learning update
        self.q_table[(state, action)] = current_q + self.lr * (target - current_q)
    
    def save(self, filename):
        """Save Q-table to file"""
        with open(filename, 'wb') as f:
            pickle.dump(dict(self.q_table), f)
        print(f"Q-table saved to {filename}")
    
    def load(self, filename):
        """Load Q-table from file"""
        with open(filename, 'rb') as f:
            self.q_table = defaultdict(float, pickle.load(f))
        print(f"Q-table loaded from {filename}")


class RandomAgent:
    """Random agent for opponent"""
    
    def __init__(self, player='O'):
        self.player = player
    
    def get_action(self, state, available_actions, training=True):
        """Choose random action"""
        return random.choice(available_actions) if available_actions else None


def train_agent(n_episodes=50000, verbose=True, eval_interval=5000):
    """
    Train Q-learning agent by self-play and playing against random opponent
    """
    env = TicTacToe()
    agent = QLearningAgent(player='X', learning_rate=0.1, discount_factor=0.95, epsilon=0.2)
    opponent = RandomAgent(player='O')
    
    wins = 0
    losses = 0
    draws = 0
    
    # Track performance over time
    performance_history = []
    
    print("Training Q-Learning Agent for Tic-Tac-Toe")
    print("=" * 60)
    print("📊 Evaluating performance every", eval_interval, "episodes\n")
    
    for episode in range(n_episodes):
        state = env.reset()
        done = False
        
        while not done:
            available = env.available_actions()
            
            if env.current_player == agent.player:
                # Agent's turn
                action = agent.get_action(state, available, training=True)
                next_state, reward, done, info = env.step(action)
                
                # Update Q-table
                next_available = env.available_actions()
                agent.update_q_value(state, action, reward, next_state, next_available, done)
                
                state = next_state
                
                # Track results
                if done:
                    if 'winner' in info and info['winner'] == agent.player:
                        wins += 1
                    elif 'draw' in info:
                        draws += 1
                    elif 'invalid_move' in info:
                        losses += 1  # Invalid move counts as loss
            else:
                # Opponent's turn
                action = opponent.get_action(state, available)
                next_state, reward, done, info = env.step(action)
                
                state = next_state
                
                # Track opponent win as agent loss
                if done and 'winner' in info and info['winner'] == opponent.player:
                    losses += 1
        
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
                'q_table_size': len(agent.q_table)
            })
            
            total = wins + losses + draws
            train_win_rate = wins / total * 100 if total > 0 else 0
            print(f"Episode {episode + 1}/{n_episodes}")
            print(f"  Training: Wins {wins}/{total} ({train_win_rate:.1f}%) | Q-table: {len(agent.q_table)}")
            print(f"  Eval (100 games): Win rate: {eval_win_rate:.1f}% | Wins: {eval_wins} | Draws: {eval_draws} | Losses: {eval_losses}")
            print()
    
    # Final statistics
    print("\n" + "=" * 60)
    print("Training Complete!")
    total = wins + losses + draws
    print(f"Total Games: {total}")
    print(f"Wins: {wins} ({wins/total*100:.1f}%)")
    print(f"Losses: {losses} ({losses/total*100:.1f}%)")
    print(f"Draws: {draws} ({draws/total*100:.1f}%)")
    print(f"Q-table size: {len(agent.q_table)} state-action pairs")
    print("=" * 60 + "\n")
    
    return agent, performance_history


def play_against_agent(agent):
    """
    Play Tic-Tac-Toe against the trained agent
    """
    env = TicTacToe()
    # Keep agent as X (trained role) - agent goes first
    agent.player = 'X'
    human_player = 'O'
    
    print("\n" + "=" * 60)
    print("Play Tic-Tac-Toe Against Trained Agent")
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


def test_agent(agent, n_games=100):
    """
    Test trained agent against random opponent
    """
    env = TicTacToe()
    opponent = RandomAgent(player='O')
    
    wins = 0
    losses = 0
    draws = 0
    
    print("\n" + "=" * 60)
    print(f"Testing Agent Against Random Opponent ({n_games} games)")
    print("=" * 60)
    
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
    
    print(f"\nResults:")
    print(f"Wins: {wins} ({wins/n_games*100:.1f}%)")
    print(f"Losses: {losses} ({losses/n_games*100:.1f}%)")
    print(f"Draws: {draws} ({draws/n_games*100:.1f}%)")
    print("=" * 60 + "\n")
    
    return wins, losses, draws


def plot_learning_curve(performance_history):
    """Plot learning progress over time"""
    if not performance_history:
        print("No performance history to plot")
        return
    
    episodes = [p['episode'] for p in performance_history]
    win_rates = [p['win_rate'] for p in performance_history]
    q_table_sizes = [p['q_table_size'] for p in performance_history]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Win rate over time
    ax1.plot(episodes, win_rates, 'b-', linewidth=2, marker='o', markersize=6)
    ax1.axhline(y=50, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='Random baseline (50%)')
    ax1.set_xlabel('Training Episodes', fontsize=12)
    ax1.set_ylabel('Win Rate (%)', fontsize=12)
    ax1.set_title('Q-Learning Agent Performance vs Random Opponent', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_ylim([0, 105])
    
    # Add annotations for key milestones
    if win_rates:
        max_idx = np.argmax(win_rates)
        ax1.annotate(f'Peak: {win_rates[max_idx]:.1f}%',
                    xy=(episodes[max_idx], win_rates[max_idx]),
                    xytext=(10, -20), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    # Q-table growth
    ax2.plot(episodes, q_table_sizes, 'g-', linewidth=2, marker='s', markersize=6)
    ax2.set_xlabel('Training Episodes', fontsize=12)
    ax2.set_ylabel('Q-Table Size (State-Action Pairs)', fontsize=12)
    ax2.set_title('Knowledge Base Growth', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('tictactoe_learning_curve.png', dpi=300, bbox_inches='tight')
    print("\n📊 Learning curve saved as 'tictactoe_learning_curve.png'\n")
    plt.show()


if __name__ == "__main__":
    # Train the agent with progress tracking
    agent, performance_history = train_agent(n_episodes=50000, verbose=True, eval_interval=5000)
    
    # Plot learning curve
    plot_learning_curve(performance_history)
    
    # Save trained agent
    agent.save("tictactoe_agent.pkl")
    
    # Final comprehensive test
    test_agent(agent, n_games=1000)
    
    # Play against human
    play_against_agent(agent)
