"""
Tabular Q-Learning Agent for Tic-Tac-Toe
Agent plays as X (first player) and trains against random opponent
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
            # Invalid move - heavily penalize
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
        # Winning combinations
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
    """Tabular Q-Learning agent for Tic-Tac-Toe"""
    
    def __init__(self, player='X', learning_rate=0.1, discount=0.95, epsilon=0.2):
        self.player = player
        self.lr = learning_rate
        self.gamma = discount
        self.epsilon = epsilon
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.9995
        
        # Q-table: (state, action) -> value
        self.q_table = defaultdict(float)
        
        # Training stats
        self.wins = 0
        self.losses = 0
        self.draws = 0
    
    def get_action(self, state, available_actions, training=True):
        """Epsilon-greedy action selection"""
        if training and np.random.random() < self.epsilon:
            # Explore: random action
            return np.random.choice(available_actions)
        else:
            # Exploit: best action
            q_values = [self.q_table[(state, a)] for a in available_actions]
            max_q = max(q_values)
            # If multiple actions have same max Q, choose randomly among them
            best_actions = [a for a, q in zip(available_actions, q_values) if q == max_q]
            return np.random.choice(best_actions)
    
    def update(self, state, action, reward, next_state, next_actions, done):
        """Q-learning update"""
        current_q = self.q_table[(state, action)]
        
        if done:
            target_q = reward
        else:
            # Max Q-value for next state
            if next_actions:
                max_next_q = max([self.q_table[(next_state, a)] for a in next_actions])
            else:
                max_next_q = 0
            target_q = reward + self.gamma * max_next_q
        
        # TD update
        self.q_table[(state, action)] += self.lr * (target_q - current_q)
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


class RandomAgent:
    """Agent that plays randomly"""
    
    def __init__(self, player='O'):
        self.player = player
    
    def get_action(self, state, available_actions, training=True):
        """Choose random action"""
        return np.random.choice(available_actions)


def play_game(agent_x, agent_o, env, training=True):
    """
    Play one game between two agents
    Agent X moves first
    Returns: 'X', 'O', 'draw', or 'invalid'
    """
    state = env.reset()
    done = False
    
    # Store experiences for agent X (our learning agent)
    experiences = []
    
    while not done:
        available = env.available_actions()
        
        if not available:
            break
        
        # Current player makes move
        if env.current_player == 'X':
            action = agent_x.get_action(state, available, training)
            
            # Store experience before taking action
            if training:
                experiences.append({
                    'state': state,
                    'action': action,
                    'available': available
                })
        else:
            action = agent_o.get_action(state, available, training)
        
        # Execute action
        next_state, reward, done = env.step(action)
        
        # If done, update all experiences for agent X
        if done and training and isinstance(agent_x, QLearningAgent):
            # Final reward from X's perspective
            final_reward = reward  # Already from X's perspective
            
            # Update all stored experiences
            for i, exp in enumerate(experiences):
                if i == len(experiences) - 1:
                    # Last move gets immediate reward
                    agent_x.update(exp['state'], exp['action'], final_reward, 
                                 next_state, [], done=True)
                else:
                    # Earlier moves get delayed reward
                    next_exp = experiences[i + 1]
                    agent_x.update(exp['state'], exp['action'], 0,
                                 next_exp['state'], next_exp['available'], done=False)
        
        state = next_state
    
    # Determine winner
    winner = env.check_winner()
    if winner:
        return winner
    elif '-' not in env.board:
        return 'draw'
    else:
        return 'invalid'


def train_agent(n_episodes=50000, eval_interval=1000):
    """Train Q-learning agent as first player (X) against random opponent"""
    
    env = TicTacToe()
    agent = QLearningAgent(player='X', learning_rate=0.1, discount=0.95, epsilon=0.2)
    opponent = RandomAgent(player='O')
    
    # Training stats
    episode_results = []
    win_rates = []
    eval_episodes = []
    
    print("=" * 70)
    print("TRAINING TIC-TAC-TOE Q-LEARNING AGENT")
    print("=" * 70)
    print(f"Agent: X (first player, Q-learning)")
    print(f"Opponent: O (random player)")
    print(f"Episodes: {n_episodes}")
    print(f"Initial epsilon: {agent.epsilon}")
    print("=" * 70 + "\n")
    
    for episode in range(n_episodes):
        # Play game
        result = play_game(agent, opponent, env, training=True)
        episode_results.append(result)
        
        # Update stats
        if result == 'X':
            agent.wins += 1
        elif result == 'O':
            agent.losses += 1
        elif result == 'draw':
            agent.draws += 1
        
        # Decay epsilon
        agent.decay_epsilon()
        
        # Evaluation
        if (episode + 1) % eval_interval == 0:
            # Calculate win rate over last interval
            recent_results = episode_results[-eval_interval:]
            wins = recent_results.count('X')
            losses = recent_results.count('O')
            draws = recent_results.count('draw')
            win_rate = wins / eval_interval * 100
            
            win_rates.append(win_rate)
            eval_episodes.append(episode + 1)
            
            print(f"Episode {episode + 1}/{n_episodes}")
            print(f"  Last {eval_interval}: Wins {wins} | Losses {losses} | Draws {draws}")
            print(f"  Win Rate: {win_rate:.1f}%")
            print(f"  Q-table size: {len(agent.q_table)}")
            print(f"  Epsilon: {agent.epsilon:.4f}")
            print()
    
    print("=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"Total games: {n_episodes}")
    print(f"Wins: {agent.wins} ({agent.wins/n_episodes*100:.1f}%)")
    print(f"Losses: {agent.losses} ({agent.losses/n_episodes*100:.1f}%)")
    print(f"Draws: {agent.draws} ({agent.draws/n_episodes*100:.1f}%)")
    print(f"Q-table entries: {len(agent.q_table)}")
    print(f"Final epsilon: {agent.epsilon:.4f}")
    print("=" * 70 + "\n")
    
    return agent, win_rates, eval_episodes


def test_agent(agent, n_games=1000):
    """Test trained agent against random opponent"""
    
    env = TicTacToe()
    opponent = RandomAgent(player='O')
    
    wins = 0
    losses = 0
    draws = 0
    
    print("=" * 70)
    print("TESTING TRAINED AGENT")
    print("=" * 70)
    print(f"Playing {n_games} games against random opponent")
    print(f"Agent plays as X (first)")
    print()
    
    for _ in range(n_games):
        result = play_game(agent, opponent, env, training=False)
        
        if result == 'X':
            wins += 1
        elif result == 'O':
            losses += 1
        elif result == 'draw':
            draws += 1
    
    win_rate = wins / n_games * 100
    
    print(f"Results after {n_games} games:")
    print(f"  Wins:   {wins} ({win_rate:.1f}%)")
    print(f"  Losses: {losses} ({losses/n_games*100:.1f}%)")
    print(f"  Draws:  {draws} ({draws/n_games*100:.1f}%)")
    print("=" * 70 + "\n")
    
    return win_rate


def play_interactive(agent):
    """Play interactively against the trained agent"""
    
    env = TicTacToe()
    
    print("\n" + "=" * 70)
    print("PLAY AGAINST TRAINED AGENT")
    print("=" * 70)
    print("Agent plays as X (goes first)")
    print("You play as O")
    print("Positions are numbered 0-8:")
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
            # Agent's turn
            print("Agent (X) is thinking...")
            action = agent.get_action(state, available, training=False)
            print(f"Agent plays position {action}")
        else:
            # Human's turn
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
        
        state, reward, done = env.step(action)
    
    # Show final board
    env.render()
    
    # Announce result
    winner = env.check_winner()
    if winner == 'X':
        print("Agent (X) wins!")
    elif winner == 'O':
        print("You (O) win!")
    else:
        print("It's a draw!")
    print()


def plot_learning_curve(win_rates, eval_episodes):
    """Plot training progress"""
    
    plt.figure(figsize=(10, 6))
    plt.plot(eval_episodes, win_rates, linewidth=2, color='blue')
    plt.axhline(y=50, color='red', linestyle='--', label='50% baseline', linewidth=1)
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Win Rate (%)', fontsize=12)
    plt.title('Q-Learning Agent Training Progress (X vs Random O)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    
    plt.savefig('tictactoe_first_player_training.png', dpi=300, bbox_inches='tight')
    print("📊 Training curve saved as 'tictactoe_first_player_training.png'\n")
    plt.show()


if __name__ == "__main__":
    # Train agent
    agent, win_rates, eval_episodes = train_agent(n_episodes=50000, eval_interval=1000)
    
    # Plot learning curve
    plot_learning_curve(win_rates, eval_episodes)
    
    # Test agent
    test_win_rate = test_agent(agent, n_games=1000)
    
    # Save agent
    with open('q_agent_first_player.pkl', 'wb') as f:
        pickle.dump(agent, f)
    print("✅ Agent saved to 'q_agent_first_player.pkl'\n")
    
    # Offer to play
    while True:
        response = input("Would you like to play against the agent? (yes/no): ")
        if response.lower() == 'yes':
            play_interactive(agent)
        else:
            break
    
    print("Done!")
