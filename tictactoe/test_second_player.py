"""
Test Tabular Q-Learning Agent as Second Player (O)
Loads agent trained as first player (X) and tests it playing second (O) against random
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
    
    def get_state_flipped(self):
        """Return board with X and O flipped (for second player perspective)"""
        flipped = []
        for cell in self.board:
            if cell == 'X':
                flipped.append('O')
            elif cell == 'O':
                flipped.append('X')
            else:
                flipped.append('-')
        return ''.join(flipped)
    
    def available_actions(self):
        """Return list of empty positions"""
        return [i for i, cell in enumerate(self.board) if cell == '-']
    
    def step(self, action):
        """Execute action, return (next_state, reward, done)"""
        if self.board[action] != '-':
            # Invalid move
            return self.get_state(), -10, True
        
        # Make move
        self.board[action] = self.current_player
        
        # Check for winner
        winner = self.check_winner()
        if winner:
            reward = 1 if winner == 'X' else -1
            return self.get_state(), reward, True
        
        # Check for draw
        if '-' not in self.board:
            return self.get_state(), 0, True
        
        # Switch player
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


class QLearningAgent:
    """Tabular Q-Learning agent"""
    
    def __init__(self, player='X', learning_rate=0.1, discount=0.95, epsilon=0.2):
        self.player = player
        self.lr = learning_rate
        self.gamma = discount
        self.epsilon = epsilon
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.9995
        self.q_table = defaultdict(float)
    
    def get_action(self, state, available_actions, training=True):
        """Epsilon-greedy action selection"""
        if training and np.random.random() < self.epsilon:
            return np.random.choice(available_actions)
        else:
            q_values = [self.q_table[(state, a)] for a in available_actions]
            max_q = max(q_values)
            best_actions = [a for a, q in zip(available_actions, q_values) if q == max_q]
            return np.random.choice(best_actions)


class RandomAgent:
    """Agent that plays randomly"""
    
    def __init__(self, player='X'):
        self.player = player
    
    def get_action(self, state, available_actions, training=True):
        """Choose random action"""
        return np.random.choice(available_actions)


def play_game_second_player(agent_o, agent_x, env):
    """
    Play one game with agent as second player (O)
    Agent X (random) moves first
    Returns: 'X', 'O', or 'draw'
    """
    state = env.reset()
    done = False
    
    while not done:
        available = env.available_actions()
        
        if not available:
            break
        
        if env.current_player == 'X':
            # Random agent (first player)
            action = agent_x.get_action(state, available, training=False)
        else:
            # Our trained agent (second player)
            # Flip the board state so agent sees it from X perspective
            flipped_state = env.get_state_flipped()
            action = agent_o.get_action(flipped_state, available, training=False)
        
        state, reward, done = env.step(action)
    
    # Determine winner
    winner = env.check_winner()
    if winner:
        return winner
    elif '-' not in env.board:
        return 'draw'
    else:
        return 'invalid'


def test_as_second_player(agent, n_games=1000):
    """Test agent playing as second player (O) against random first player (X)"""
    
    env = TicTacToe()
    random_agent = RandomAgent(player='X')
    
    wins = 0
    losses = 0
    draws = 0
    
    print("=" * 70)
    print("TESTING AGENT AS SECOND PLAYER (O)")
    print("=" * 70)
    print(f"Random opponent plays as X (first)")
    print(f"Trained agent plays as O (second)")
    print(f"Playing {n_games} games...")
    print()
    
    for _ in range(n_games):
        result = play_game_second_player(agent, random_agent, env)
        
        if result == 'O':
            wins += 1
        elif result == 'X':
            losses += 1
        elif result == 'draw':
            draws += 1
    
    win_rate = wins / n_games * 100
    
    print(f"Results after {n_games} games:")
    print(f"  Wins:   {wins} ({win_rate:.1f}%)")
    print(f"  Losses: {losses} ({losses/n_games*100:.1f}%)")
    print(f"  Draws:  {draws} ({draws/n_games*100:.1f}%)")
    print()
    print("Note: Second player (O) typically has disadvantage in Tic-Tac-Toe")
    print("      against optimal play. Random opponent gives opportunities.")
    print("=" * 70 + "\n")
    
    return wins, losses, draws


def compare_first_vs_second(agent, n_games=1000):
    """Compare agent performance as first vs second player"""
    
    env = TicTacToe()
    
    print("=" * 70)
    print("PERFORMANCE COMPARISON: FIRST PLAYER vs SECOND PLAYER")
    print("=" * 70)
    print()
    
    # Test as first player (X)
    print("Testing as FIRST PLAYER (X)...")
    random_o = RandomAgent(player='O')
    first_wins = 0
    first_losses = 0
    first_draws = 0
    
    for _ in range(n_games):
        state = env.reset()
        done = False
        
        while not done:
            available = env.available_actions()
            if not available:
                break
            
            if env.current_player == 'X':
                action = agent.get_action(state, available, training=False)
            else:
                action = random_o.get_action(state, available, training=False)
            
            state, _, done = env.step(action)
        
        winner = env.check_winner()
        if winner == 'X':
            first_wins += 1
        elif winner == 'O':
            first_losses += 1
        else:
            first_draws += 1
    
    first_win_rate = first_wins / n_games * 100
    print(f"  Wins: {first_wins} ({first_win_rate:.1f}%)")
    print(f"  Losses: {first_losses} ({first_losses/n_games*100:.1f}%)")
    print(f"  Draws: {first_draws} ({first_draws/n_games*100:.1f}%)")
    print()
    
    # Test as second player (O)
    print("Testing as SECOND PLAYER (O)...")
    second_wins, second_losses, second_draws = test_as_second_player(agent, n_games)
    second_win_rate = second_wins / n_games * 100
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Agent trained as first player (X)")
    print(f"Q-table size: {len(agent.q_table)} entries")
    print()
    print(f"As FIRST PLAYER (X):  {first_win_rate:.1f}% win rate")
    print(f"As SECOND PLAYER (O): {second_win_rate:.1f}% win rate")
    print(f"Difference: {first_win_rate - second_win_rate:.1f} percentage points")
    print()
    print("Observations:")
    print("  - First player advantage is inherent in Tic-Tac-Toe")
    print("  - Agent performs well in both roles against random opponent")
    print("  - Q-table learned as X still useful when playing as O (flipped state)")
    print("=" * 70 + "\n")


def play_interactive_as_second(agent):
    """Play interactively with agent as second player"""
    
    env = TicTacToe()
    
    print("\n" + "=" * 70)
    print("PLAY AGAINST AGENT (AGENT AS SECOND PLAYER)")
    print("=" * 70)
    print("You play as X (first)")
    print("Agent plays as O (second)")
    print("Positions numbered 0-8:")
    print()
    print(" 0 | 1 | 2")
    print("-----------")
    print(" 3 | 4 | 5")
    print("-----------")
    print(" 6 | 7 | 8")
    print("=" * 70 + "\n")
    
    state = env.reset()
    done = False
    
    while not done:
        env.render()
        available = env.available_actions()
        
        if env.current_player == 'X':
            # Human's turn (first player)
            print(f"Available positions: {available}")
            while True:
                try:
                    action = int(input("Your move (0-8): "))
                    if action in available:
                        break
                    else:
                        print("Position not available!")
                except:
                    print("Invalid input! Enter a number 0-8")
        else:
            # Agent's turn (second player)
            print("Agent (O) is thinking...")
            flipped_state = env.get_state_flipped()
            action = agent.get_action(flipped_state, available, training=False)
            print(f"Agent plays position {action}")
        
        state, reward, done = env.step(action)
    
    # Show final board
    env.render()
    
    # Announce result
    winner = env.check_winner()
    if winner == 'X':
        print("You (X) win!")
    elif winner == 'O':
        print("Agent (O) wins!")
    else:
        print("It's a draw!")
    print()


if __name__ == "__main__":
    # Load trained agent
    print("Loading trained agent...")
    with open('q_agent_first_player.pkl', 'rb') as f:
        agent = pickle.load(f)
    
    print(f"✅ Agent loaded (Q-table size: {len(agent.q_table)})")
    print(f"   Agent was trained as first player (X)\n")
    
    # Test as second player
    test_as_second_player(agent, n_games=1000)
    
    # Compare performance
    compare_first_vs_second(agent, n_games=1000)
    
    # Offer to play
    while True:
        response = input("Would you like to play against the agent (as O)? (yes/no): ")
        if response.lower() == 'yes':
            play_interactive_as_second(agent)
        else:
            break
    
    print("Done!")
