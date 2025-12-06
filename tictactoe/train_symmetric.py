"""
Symmetric Q-Learning Agent for Tic-Tac-Toe
Uses symmetric representation to learn both first and second player perspectives simultaneously
"""

import numpy as np
import pickle
from collections import defaultdict
import matplotlib.pyplot as plt


class TicTacToe:
    """Tic-Tac-Toe environment"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset to empty board"""
        self.board = ['-'] * 9
        self.current_player = 'X'
        return self.get_state()
    
    def get_state(self):
        """Return board as string"""
        return ''.join(self.board)
    
    def available_actions(self):
        """Return list of empty positions"""
        return [i for i, cell in enumerate(self.board) if cell == '-']
    
    def step(self, action):
        """Execute action, return (next_state, reward, done)"""
        if self.board[action] != '-':
            return self.get_state(), -10, True
        
        self.board[action] = self.current_player
        
        winner = self.check_winner()
        if winner:
            reward = 1 if winner == 'X' else -1
            return self.get_state(), reward, True
        
        if '-' not in self.board:
            return self.get_state(), 0, True
        
        self.current_player = 'O' if self.current_player == 'X' else 'X'
        return self.get_state(), 0, False
    
    def check_winner(self):
        """Check if there's a winner, return 'X', 'O', or None"""
        wins = [
            [0, 1, 2], [3, 4, 5], [6, 7, 8],  # Rows
            [0, 3, 6], [1, 4, 7], [2, 5, 8],  # Columns
            [0, 4, 8], [2, 4, 6]              # Diagonals
        ]
        
        for combo in wins:
            if (self.board[combo[0]] == self.board[combo[1]] == self.board[combo[2]] 
                and self.board[combo[0]] != '-'):
                return self.board[combo[0]]
        return None
    
    def render(self):
        """Print the board"""
        print()
        for i in range(0, 9, 3):
            print(f" {self.board[i]} | {self.board[i+1]} | {self.board[i+2]}")
            if i < 6:
                print("-----------")
        print()


class SymmetricQLearningAgent:
    """
    Symmetric Q-Learning agent that learns from both player perspectives
    
    Key innovation: Represents state from "my perspective" vs "opponent perspective"
    - Always stores states as (my_pieces, opponent_pieces, empty_spaces)
    - When playing as X: my=X, opponent=O
    - When playing as O: my=O, opponent=X (flip representation)
    
    This allows single Q-table to work for both first and second player!
    """
    
    def __init__(self, learning_rate=0.1, discount=0.95, epsilon=0.2):
        self.lr = learning_rate
        self.gamma = discount
        self.epsilon = epsilon
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.9995
        
        # Q-table: (symmetric_state, action) -> value
        self.q_table = defaultdict(float)
        
        # Training stats
        self.wins_as_x = 0
        self.losses_as_x = 0
        self.draws_as_x = 0
        self.wins_as_o = 0
        self.losses_as_o = 0
        self.draws_as_o = 0
    
    def get_symmetric_state(self, board_string, my_player):
        """
        Convert board to symmetric representation from my perspective
        
        Args:
            board_string: "XXO-X-O--" format
            my_player: 'X' or 'O'
        
        Returns:
            Canonical state where positions are marked as:
            'M' = my piece, 'O' = opponent's piece, '-' = empty
        """
        symmetric = []
        for cell in board_string:
            if cell == my_player:
                symmetric.append('M')  # My piece
            elif cell == '-':
                symmetric.append('-')  # Empty
            else:
                symmetric.append('O')  # Opponent's piece
        return ''.join(symmetric)
    
    def get_action(self, board_state, my_player, available_actions, training=True):
        """
        Choose action using symmetric state representation
        
        Args:
            board_state: Current board as string
            my_player: 'X' or 'O' (which player am I?)
            available_actions: List of available positions
            training: Whether to use epsilon-greedy
        """
        # Convert to symmetric state
        sym_state = self.get_symmetric_state(board_state, my_player)
        
        if training and np.random.random() < self.epsilon:
            return np.random.choice(available_actions)
        else:
            q_values = [self.q_table[(sym_state, a)] for a in available_actions]
            max_q = max(q_values)
            best_actions = [a for a, q in zip(available_actions, q_values) if q == max_q]
            return np.random.choice(best_actions)
    
    def update(self, board_state, my_player, action, reward, next_board_state, 
               next_available, done):
        """
        Q-learning update using symmetric representation
        
        Args:
            board_state: State before action
            my_player: Which player am I ('X' or 'O')
            action: Action taken
            reward: Reward from MY perspective (positive = I won)
            next_board_state: State after action
            next_available: Available actions in next state
            done: Whether episode is done
        """
        sym_state = self.get_symmetric_state(board_state, my_player)
        current_q = self.q_table[(sym_state, action)]
        
        if done:
            target_q = reward
        else:
            if next_available:
                next_sym_state = self.get_symmetric_state(next_board_state, my_player)
                max_next_q = max([self.q_table[(next_sym_state, a)] for a in next_available])
            else:
                max_next_q = 0
            target_q = reward + self.gamma * max_next_q
        
        self.q_table[(sym_state, action)] += self.lr * (target_q - current_q)
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


class RandomAgent:
    """Random player"""
    
    def __init__(self):
        pass
    
    def get_action(self, board_state, my_player, available_actions, training=True):
        return np.random.choice(available_actions)


def play_training_game(agent, opponent, env, agent_player):
    """
    Play one training game with symmetric agent
    
    Args:
        agent: SymmetricQLearningAgent (learns from both perspectives)
        opponent: Random agent
        env: TicTacToe environment
        agent_player: 'X' or 'O' (which player is the learning agent)
    
    Returns:
        Result from agent's perspective: 'win', 'loss', or 'draw'
    """
    state = env.reset()
    done = False
    
    # Store experiences for learning agent
    experiences = []
    
    while not done:
        available = env.available_actions()
        
        if not available:
            break
        
        # Determine whose turn
        if env.current_player == agent_player:
            # Agent's turn
            action = agent.get_action(state, agent_player, available, training=True)
            experiences.append({
                'state': state,
                'action': action,
                'available': available
            })
        else:
            # Opponent's turn
            action = opponent.get_action(state, env.current_player, available, training=True)
        
        next_state, reward, done = env.step(action)
        
        # Update agent if episode done
        if done and experiences:
            # Determine reward from agent's perspective
            winner = env.check_winner()
            if winner == agent_player:
                final_reward = 1  # Agent won
                result = 'win'
            elif winner is None:
                final_reward = 0  # Draw
                result = 'draw'
            else:
                final_reward = -1  # Agent lost
                result = 'loss'
            
            # Update all experiences
            for i, exp in enumerate(experiences):
                if i == len(experiences) - 1:
                    # Last move
                    agent.update(exp['state'], agent_player, exp['action'], 
                               final_reward, next_state, [], done=True)
                else:
                    # Earlier moves
                    next_exp = experiences[i + 1]
                    agent.update(exp['state'], agent_player, exp['action'], 0,
                               next_exp['state'], next_exp['available'], done=False)
        
        state = next_state
    
    if not done:
        result = 'invalid'
    
    return result


def train_symmetric_agent(n_episodes=50000, eval_interval=1000):
    """Train symmetric agent playing as both X and O"""
    
    env = TicTacToe()
    agent = SymmetricQLearningAgent(learning_rate=0.1, discount=0.95, epsilon=0.2)
    opponent = RandomAgent()
    
    # Training stats
    episode_results_x = []
    episode_results_o = []
    win_rates_x = []
    win_rates_o = []
    eval_episodes = []
    
    print("=" * 70)
    print("TRAINING SYMMETRIC Q-LEARNING AGENT")
    print("=" * 70)
    print("Strategy: Learn from BOTH player perspectives simultaneously")
    print("  - 50% games as first player (X)")
    print("  - 50% games as second player (O)")
    print("  - Single Q-table with symmetric state representation")
    print(f"Episodes: {n_episodes}")
    print("=" * 70 + "\n")
    
    for episode in range(n_episodes):
        # Alternate between playing as X and O
        if episode % 2 == 0:
            # Play as X (first player)
            result = play_training_game(agent, opponent, env, agent_player='X')
            episode_results_x.append(result)
            
            if result == 'win':
                agent.wins_as_x += 1
            elif result == 'loss':
                agent.losses_as_x += 1
            elif result == 'draw':
                agent.draws_as_x += 1
        else:
            # Play as O (second player)
            result = play_training_game(agent, opponent, env, agent_player='O')
            episode_results_o.append(result)
            
            if result == 'win':
                agent.wins_as_o += 1
            elif result == 'loss':
                agent.losses_as_o += 1
            elif result == 'draw':
                agent.draws_as_o += 1
        
        agent.decay_epsilon()
        
        # Evaluation
        if (episode + 1) % eval_interval == 0:
            # Calculate win rates for both roles
            recent_x = episode_results_x[-(eval_interval//2):]
            recent_o = episode_results_o[-(eval_interval//2):]
            
            wins_x = recent_x.count('win')
            wins_o = recent_o.count('win')
            
            win_rate_x = wins_x / len(recent_x) * 100 if recent_x else 0
            win_rate_o = wins_o / len(recent_o) * 100 if recent_o else 0
            
            win_rates_x.append(win_rate_x)
            win_rates_o.append(win_rate_o)
            eval_episodes.append(episode + 1)
            
            print(f"Episode {episode + 1}/{n_episodes}")
            print(f"  As X (first):  Win rate {win_rate_x:.1f}%")
            print(f"  As O (second): Win rate {win_rate_o:.1f}%")
            print(f"  Q-table size: {len(agent.q_table)} (symmetric states)")
            print(f"  Epsilon: {agent.epsilon:.4f}")
            print()
    
    # Final statistics
    total_games = n_episodes
    games_as_x = len(episode_results_x)
    games_as_o = len(episode_results_o)
    
    print("=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"Total episodes: {n_episodes}")
    print(f"\nAs FIRST PLAYER (X) - {games_as_x} games:")
    print(f"  Wins:   {agent.wins_as_x} ({agent.wins_as_x/games_as_x*100:.1f}%)")
    print(f"  Losses: {agent.losses_as_x} ({agent.losses_as_x/games_as_x*100:.1f}%)")
    print(f"  Draws:  {agent.draws_as_x} ({agent.draws_as_x/games_as_x*100:.1f}%)")
    print(f"\nAs SECOND PLAYER (O) - {games_as_o} games:")
    print(f"  Wins:   {agent.wins_as_o} ({agent.wins_as_o/games_as_o*100:.1f}%)")
    print(f"  Losses: {agent.losses_as_o} ({agent.losses_as_o/games_as_o*100:.1f}%)")
    print(f"  Draws:  {agent.draws_as_o} ({agent.draws_as_o/games_as_o*100:.1f}%)")
    print(f"\nQ-table entries: {len(agent.q_table)} (symmetric representation)")
    print(f"Final epsilon: {agent.epsilon:.4f}")
    print("=" * 70 + "\n")
    
    return agent, win_rates_x, win_rates_o, eval_episodes


def test_symmetric_agent(agent, n_games=1000):
    """Test symmetric agent as both first and second player"""
    
    env = TicTacToe()
    opponent = RandomAgent()
    
    print("=" * 70)
    print("TESTING SYMMETRIC AGENT")
    print("=" * 70)
    
    # Test as first player
    print(f"\nTesting as FIRST PLAYER (X) - {n_games} games:")
    wins_x = 0
    losses_x = 0
    draws_x = 0
    
    for _ in range(n_games):
        result = play_training_game(agent, opponent, env, agent_player='X')
        if result == 'win':
            wins_x += 1
        elif result == 'loss':
            losses_x += 1
        elif result == 'draw':
            draws_x += 1
    
    print(f"  Wins:   {wins_x} ({wins_x/n_games*100:.1f}%)")
    print(f"  Losses: {losses_x} ({losses_x/n_games*100:.1f}%)")
    print(f"  Draws:  {draws_x} ({draws_x/n_games*100:.1f}%)")
    
    # Test as second player
    print(f"\nTesting as SECOND PLAYER (O) - {n_games} games:")
    wins_o = 0
    losses_o = 0
    draws_o = 0
    
    for _ in range(n_games):
        result = play_training_game(agent, opponent, env, agent_player='O')
        if result == 'win':
            wins_o += 1
        elif result == 'loss':
            losses_o += 1
        elif result == 'draw':
            draws_o += 1
    
    print(f"  Wins:   {wins_o} ({wins_o/n_games*100:.1f}%)")
    print(f"  Losses: {losses_o} ({losses_o/n_games*100:.1f}%)")
    print(f"  Draws:  {draws_o} ({draws_o/n_games*100:.1f}%)")
    
    print("\n" + "=" * 70)
    print("KEY INSIGHT: Symmetric representation enables learning both roles!")
    print("=" * 70 + "\n")
    
    return wins_x, wins_o


def plot_learning_curves(win_rates_x, win_rates_o, eval_episodes):
    """Plot training progress for both player roles"""
    
    plt.figure(figsize=(12, 6))
    
    plt.plot(eval_episodes, win_rates_x, linewidth=2, color='blue', 
             label='As First Player (X)', marker='o', markersize=4)
    plt.plot(eval_episodes, win_rates_o, linewidth=2, color='red', 
             label='As Second Player (O)', marker='s', markersize=4)
    
    plt.axhline(y=50, color='gray', linestyle='--', label='50% baseline', linewidth=1)
    
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Win Rate (%)', fontsize=12)
    plt.title('Symmetric Q-Learning: Learning Both Player Perspectives', 
              fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig('tictactoe_symmetric_training.png', dpi=300, bbox_inches='tight')
    print("📊 Training curves saved as 'tictactoe_symmetric_training.png'\n")
    plt.show()


if __name__ == "__main__":
    # Train symmetric agent
    agent, win_rates_x, win_rates_o, eval_episodes = train_symmetric_agent(
        n_episodes=50000, eval_interval=1000
    )
    
    # Plot learning curves
    plot_learning_curves(win_rates_x, win_rates_o, eval_episodes)
    
    # Test agent
    test_symmetric_agent(agent, n_games=1000)
    
    # Save agent
    with open('q_agent_symmetric.pkl', 'wb') as f:
        pickle.dump(agent, f)
    print("✅ Symmetric agent saved to 'q_agent_symmetric.pkl'\n")
    
    print("Done!")
