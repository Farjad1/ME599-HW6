"""
DQN Agent for Tic-Tac-Toe
Train a Deep Q-Network to play tic-tac-toe against a random opponent.
Uses symmetric state representation for learning both player perspectives.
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
            # Invalid move
            return self.get_state(), -10, True
        
        # Make move
        self.board[action] = self.current_player
        
        # Check win
        if self.check_win(self.current_player):
            return self.get_state(), 1, True
        
        # Check draw
        if '-' not in self.board:
            return self.get_state(), 0, True
        
        # Switch player
        self.current_player = 'O' if self.current_player == 'X' else 'X'
        
        return self.get_state(), 0, False
    
    def check_win(self, player):
        """Check if player has won"""
        wins = [
            [0, 1, 2], [3, 4, 5], [6, 7, 8],  # rows
            [0, 3, 6], [1, 4, 7], [2, 5, 8],  # cols
            [0, 4, 8], [2, 4, 6]              # diagonals
        ]
        for combo in wins:
            if all(self.board[i] == player for i in combo):
                return True
        return False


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
        
        # Initialize weights with smaller values
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.network(x)


class DQNAgent:
    """DQN Agent with symmetric state representation"""
    
    def __init__(self, learning_rate=0.0001, gamma=0.95, epsilon=1.0, 
                 epsilon_min=0.01, epsilon_decay=0.9995):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Networks
        self.policy_net = DQNetwork().to(self.device)
        self.target_net = DQNetwork().to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # Training parameters
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        
        # Replay buffer
        self.memory = deque(maxlen=20000)
        self.batch_size = 32
        
        # Update frequency
        self.target_update_freq = 100
        self.update_counter = 0
    
    def state_to_tensor(self, board_string, my_player):
        """Convert board state to symmetric tensor representation
        
        Args:
            board_string: 9-character string like 'XXO-X-O--'
            my_player: 'X' or 'O' - which player we are
        
        Returns:
            18D tensor: [my_pieces, opponent_pieces] one-hot encoded
        """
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
            else:  # empty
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
        
        # Mask invalid actions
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
        
        # Sample batch
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.stack(states)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.stack(next_states)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # Current Q values
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze()
        
        # Target Q values
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + self.gamma * next_q * (1 - dones)
            # Clip target Q values to prevent explosion
            target_q = torch.clamp(target_q, -10, 10)
        
        # Compute loss with Huber loss (more robust to outliers)
        loss = nn.SmoothL1Loss()(current_q, target_q)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 0.5)
        self.optimizer.step()
        
        # Update target network
        self.update_counter += 1
        if self.update_counter % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        
        return loss.item()
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


class RandomAgent:
    """Agent that plays randomly"""
    
    def choose_action(self, board_string, available_actions, my_player, training=True):
        return random.choice(available_actions)


def play_game(env, agent, opponent, agent_player='X', training=True):
    """Play one game and return result from agent's perspective"""
    state = env.reset()
    done = False
    
    # Track transitions for learning
    transitions = []
    
    while not done:
        available_actions = env.get_available_actions()
        
        if env.current_player == agent_player:
            # Agent's turn
            action = agent.choose_action(state, available_actions, agent_player, training)
            next_state, reward, done = env.step(action)
            
            # Store transition
            transitions.append((state, action, reward, next_state, done))
            state = next_state
            
        else:
            # Opponent's turn
            opponent_player = 'O' if agent_player == 'X' else 'X'
            action = opponent.choose_action(state, available_actions, opponent_player, training)
            state, _, done = env.step(action)
    
    # Determine final outcome
    if env.check_win(agent_player):
        outcome = 'win'
        final_reward = 1.0
    elif env.check_win('O' if agent_player == 'X' else 'X'):
        outcome = 'loss'
        final_reward = -1.0
    else:
        outcome = 'draw'
        final_reward = 0.5
    
    # Update final transition reward
    if training and transitions:
        transitions[-1] = (transitions[-1][0], transitions[-1][1], final_reward, 
                          transitions[-1][3], transitions[-1][4])
        
        # Store all transitions in replay buffer
        for trans in transitions:
            agent.store_transition(*trans, agent_player)
    
    return outcome


def train_dqn_agent(num_episodes=50000, print_freq=1000):
    """Train DQN agent on both player perspectives"""
    env = TicTacToe()
    agent = DQNAgent(learning_rate=0.0001, gamma=0.95, epsilon=1.0, 
                     epsilon_min=0.01, epsilon_decay=0.9995)
    opponent = RandomAgent()
    
    # Statistics
    stats_x = {'win': 0, 'loss': 0, 'draw': 0}
    stats_o = {'win': 0, 'loss': 0, 'draw': 0}
    
    # Training curves
    win_rates_x = []
    win_rates_o = []
    losses = []
    epsilons = []
    
    print("=" * 70)
    print("TRAINING DQN AGENT")
    print("=" * 70)
    print("Strategy: Deep Q-Network with symmetric state representation")
    print("  - 50% games as first player (X)")
    print("  - 50% games as second player (O)")
    print("  - Experience replay and target network")
    print(f"Episodes: {num_episodes}")
    print("=" * 70)
    print()
    
    for episode in range(1, num_episodes + 1):
        # Alternate between playing as X and O
        if episode % 2 == 1:
            agent_player = 'X'
            stats = stats_x
        else:
            agent_player = 'O'
            stats = stats_o
        
        # Play game
        outcome = play_game(env, agent, opponent, agent_player, training=True)
        stats[outcome] += 1
        
        # Train on batch
        loss = agent.train_step()
        losses.append(loss)
        
        # Decay epsilon
        agent.decay_epsilon()
        
        # Print progress
        if episode % print_freq == 0:
            total_x = stats_x['win'] + stats_x['loss'] + stats_x['draw']
            total_o = stats_o['win'] + stats_o['loss'] + stats_o['draw']
            
            win_rate_x = stats_x['win'] / total_x * 100 if total_x > 0 else 0
            win_rate_o = stats_o['win'] / total_o * 100 if total_o > 0 else 0
            
            win_rates_x.append(win_rate_x)
            win_rates_o.append(win_rate_o)
            epsilons.append(agent.epsilon)
            
            print(f"Episode {episode}/{num_episodes}")
            print(f"  As X (first):  Win rate {win_rate_x:.1f}%")
            print(f"  As O (second): Win rate {win_rate_o:.1f}%")
            print(f"  Replay buffer: {len(agent.memory)}")
            print(f"  Epsilon: {agent.epsilon:.4f}")
            print(f"  Avg loss: {np.mean(losses[-print_freq:]):.4f}")
            print()
            
            # Reset stats for next window
            stats_x = {'win': 0, 'loss': 0, 'draw': 0}
            stats_o = {'win': 0, 'loss': 0, 'draw': 0}
    
    print("=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    
    # Plot training curves
    plt.figure(figsize=(15, 5))
    
    episodes_x = list(range(print_freq, num_episodes + 1, print_freq))
    
    plt.subplot(1, 3, 1)
    plt.plot(episodes_x, win_rates_x, label='As X (first)', linewidth=2)
    plt.plot(episodes_x, win_rates_o, label='As O (second)', linewidth=2)
    plt.xlabel('Episode')
    plt.ylabel('Win Rate (%)')
    plt.title('DQN Win Rates During Training')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 2)
    plt.plot(episodes_x, epsilons, linewidth=2, color='green')
    plt.xlabel('Episode')
    plt.ylabel('Epsilon')
    plt.title('Exploration Rate')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 3)
    loss_smooth = []
    window = 1000
    for i in range(0, len(losses), window):
        loss_smooth.append(np.mean(losses[i:i+window]))
    plt.plot(loss_smooth, linewidth=2, color='red')
    plt.xlabel(f'Training Steps (x{window})')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('tictactoe_dqn_training.png', dpi=150, bbox_inches='tight')
    print("📊 Training curves saved as 'tictactoe_dqn_training.png'")
    print()
    
    return agent


def test_dqn_agent(agent, num_games=1000):
    """Test trained DQN agent"""
    env = TicTacToe()
    opponent = RandomAgent()
    
    print("=" * 70)
    print("TESTING DQN AGENT")
    print("=" * 70)
    print()
    
    # Test as X
    stats_x = {'win': 0, 'loss': 0, 'draw': 0}
    for _ in range(num_games):
        outcome = play_game(env, agent, opponent, agent_player='X', training=False)
        stats_x[outcome] += 1
    
    print(f"Testing as FIRST PLAYER (X) - {num_games} games:")
    print(f"  Wins:   {stats_x['win']} ({stats_x['win']/num_games*100:.1f}%)")
    print(f"  Losses: {stats_x['loss']} ({stats_x['loss']/num_games*100:.1f}%)")
    print(f"  Draws:  {stats_x['draw']} ({stats_x['draw']/num_games*100:.1f}%)")
    print()
    
    # Test as O
    stats_o = {'win': 0, 'loss': 0, 'draw': 0}
    for _ in range(num_games):
        outcome = play_game(env, agent, opponent, agent_player='O', training=False)
        stats_o[outcome] += 1
    
    print(f"Testing as SECOND PLAYER (O) - {num_games} games:")
    print(f"  Wins:   {stats_o['win']} ({stats_o['win']/num_games*100:.1f}%)")
    print(f"  Losses: {stats_o['loss']} ({stats_o['loss']/num_games*100:.1f}%)")
    print(f"  Draws:  {stats_o['draw']} ({stats_o['draw']/num_games*100:.1f}%)")
    print()


def play_interactive(agent):
    """Play against the trained DQN agent"""
    env = TicTacToe()
    
    print("\n" + "=" * 70)
    print("PLAY AGAINST DQN AGENT")
    print("=" * 70)
    print("You are X, DQN agent is O")
    print("Enter position 0-8 (top-left to bottom-right)")
    print()
    
    while True:
        state = env.reset()
        done = False
        
        while not done:
            # Display board
            print_board(state)
            
            if env.current_player == 'X':
                # Human's turn
                available = env.get_available_actions()
                print(f"Available positions: {available}")
                
                try:
                    action = int(input("Your move: "))
                    if action not in available:
                        print("Invalid move! Try again.")
                        continue
                except (ValueError, KeyboardInterrupt):
                    print("\nGame ended.")
                    return
                
                state, _, done = env.step(action)
            else:
                # Agent's turn
                print("DQN thinking...")
                available = env.get_available_actions()
                action = agent.choose_action(state, available, 'O', training=False)
                print(f"DQN plays position {action}")
                state, _, done = env.step(action)
        
        # Game over
        print_board(state)
        if env.check_win('X'):
            print("🎉 You win!")
        elif env.check_win('O'):
            print("🤖 DQN wins!")
        else:
            print("🤝 Draw!")
        
        again = input("\nPlay again? (y/n): ")
        if again.lower() != 'y':
            break


def print_board(state):
    """Print the tic-tac-toe board"""
    print()
    for i in range(3):
        row = state[i*3:(i+1)*3]
        print("  " + " | ".join(row))
        if i < 2:
            print("  " + "-" * 9)
    print()


if __name__ == "__main__":
    # Train agent
    agent = train_dqn_agent(num_episodes=50000, print_freq=1000)
    
    # Test agent
    test_dqn_agent(agent, num_games=1000)
    
    # Save agent
    torch.save({
        'policy_net': agent.policy_net.state_dict(),
        'target_net': agent.target_net.state_dict(),
        'optimizer': agent.optimizer.state_dict(),
        'epsilon': agent.epsilon
    }, 'dqn_agent.pth')
    print("✅ DQN agent saved to 'dqn_agent.pth'")
    print()
    
    # Optional: Play interactively
    play = input("Play against DQN agent? (y/n): ")
    if play.lower() == 'y':
        play_interactive(agent)
    
    print("\nDone!")
