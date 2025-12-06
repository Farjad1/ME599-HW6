import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import matplotlib.pyplot as plt


class DQNetwork(nn.Module):
    """
    Deep Q-Network (DQN) - A neural network that estimates Q-values
    
    Architecture:
    Input Layer: state_size neurons (4 for CartPole)
    Hidden Layer 1: 128 neurons with ReLU activation
    Hidden Layer 2: 128 neurons with ReLU activation
    Output Layer: action_size neurons (2 for CartPole - left/right)
    
    The network learns to predict Q-values (expected future rewards) for each action
    """
    def __init__(self, state_size, action_size, hidden_size=128):
        super(DQNetwork, self).__init__()
        
        # Define the neural network layers
        self.fc1 = nn.Linear(state_size, hidden_size)      # First fully connected layer
        self.fc2 = nn.Linear(hidden_size, hidden_size)     # Second fully connected layer
        self.fc3 = nn.Linear(hidden_size, action_size)     # Output layer
        
    def forward(self, state):
        """
        Forward pass through the network
        
        Args:
            state: Current observation from environment
        
        Returns:
            Q-values for each action
        """
        x = torch.relu(self.fc1(state))   # Apply ReLU activation after layer 1
        x = torch.relu(self.fc2(x))       # Apply ReLU activation after layer 2
        q_values = self.fc3(x)            # Output Q-values (no activation)
        return q_values


class ReplayBuffer:
    """
    Experience Replay Buffer
    
    Stores past experiences (state, action, reward, next_state, done)
    Allows the agent to learn from random batches of past experiences
    This breaks correlation between consecutive samples and improves learning
    """
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """Add an experience to the buffer"""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """Sample a random batch of experiences"""
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones)
        )
    
    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """
    Deep Q-Network Agent
    
    Uses a neural network to learn optimal actions through experience
    """
    def __init__(self, state_size, action_size, learning_rate=0.001, gamma=0.99, 
                 epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma              # Discount factor for future rewards
        self.epsilon = epsilon          # Exploration rate
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Create the Q-network and target network
        self.q_network = DQNetwork(state_size, action_size)
        self.target_network = DQNetwork(state_size, action_size)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Optimizer and loss function
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        
        # Replay buffer
        self.memory = ReplayBuffer(capacity=10000)
        self.batch_size = 64
    
    def get_action(self, state):
        """
        Epsilon-greedy action selection
        
        With probability epsilon: explore (random action)
        Otherwise: exploit (best action according to Q-network)
        """
        if random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        
        # Convert state to tensor and get Q-values from network
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        
        return q_values.argmax().item()
    
    def train(self):
        """
        Train the network on a batch of experiences
        
        This is where the neural network learns!
        """
        if len(self.memory) < self.batch_size:
            return
        
        # Sample a batch from replay buffer
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        # Convert to PyTorch tensors
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)
        
        # Current Q-values: Q(s, a)
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Target Q-values: r + γ * max_a' Q_target(s', a')
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        # Compute loss and backpropagate
        loss = self.criterion(current_q_values.squeeze(), target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def update_target_network(self):
        """Copy weights from Q-network to target network"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def decay_epsilon(self):
        """Decrease exploration rate over time"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_dqn(n_episodes=500, max_steps=500):
    """Train the DQN agent"""
    env = gym.make("CartPole-v1")
    
    state_size = env.observation_space.shape[0]  # 4 for CartPole
    action_size = env.action_space.n             # 2 for CartPole
    
    agent = DQNAgent(state_size, action_size)
    
    episode_rewards = []
    episode_losses = []
    moving_avg_rewards = []  # Track 100-episode moving average
    solved_at_episode = None
    
    print("Training Deep Q-Network (DQN) on CartPole-v1")
    print("=" * 60)
    print("🎯 Success Criteria: Average reward ≥ 195 over 100 consecutive episodes\n")
    
    for episode in range(n_episodes):
        state, _ = env.reset()
        total_reward = 0
        losses = []
        
        for step in range(max_steps):
            # Get action from agent
            action = agent.get_action(state)
            
            # Take action in environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Store experience in replay buffer
            agent.memory.push(state, action, reward, next_state, done)
            
            # Train the network
            loss = agent.train()
            if loss is not None:
                losses.append(loss)
            
            state = next_state
            total_reward += reward
            
            if done:
                break
        
        # Update target network every 10 episodes
        if episode % 10 == 0:
            agent.update_target_network()
        
        # Decay exploration rate
        agent.decay_epsilon()
        
        episode_rewards.append(total_reward)
        avg_loss = np.mean(losses) if losses else 0
        episode_losses.append(avg_loss)
        
        # Calculate 100-episode moving average
        if len(episode_rewards) >= 100:
            moving_avg = np.mean(episode_rewards[-100:])
            moving_avg_rewards.append(moving_avg)
            
            # Check if environment is solved
            if moving_avg >= 195.0 and solved_at_episode is None:
                solved_at_episode = episode + 1
                print(f"\n🎉 SOLVED at episode {solved_at_episode}!")
                print(f"   100-episode moving average: {moving_avg:.2f}")
                print(f"   Continuing training to ensure stability...\n")
        else:
            moving_avg_rewards.append(np.mean(episode_rewards))  # Use all available episodes
        
        # Print progress
        if (episode + 1) % 50 == 0:
            avg_reward_50 = np.mean(episode_rewards[-50:])
            avg_reward_100 = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else avg_reward_50
            status = "✓ SOLVED" if solved_at_episode and episode >= solved_at_episode - 1 else "Training"
            print(f"Episode {episode + 1}/{n_episodes} | "
                  f"50-ep avg: {avg_reward_50:.2f} | "
                  f"100-ep avg: {avg_reward_100:.2f} | "
                  f"ε: {agent.epsilon:.3f} | "
                  f"Loss: {avg_loss:.4f} | "
                  f"{status}")
    
    env.close()
    
    # Print final summary
    print("\n" + "=" * 60)
    if solved_at_episode:
        print(f"✅ Environment SOLVED at episode {solved_at_episode}")
        print(f"   Final 100-episode average: {moving_avg_rewards[-1]:.2f}")
    else:
        final_avg = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else np.mean(episode_rewards)
        print(f"⚠️  Environment NOT solved after {n_episodes} episodes")
        print(f"   Final 100-episode average: {final_avg:.2f}")
        print(f"   Target: 195.0")
        print(f"   Suggestion: Train for more episodes or tune hyperparameters")
    print("=" * 60 + "\n")
    
    return agent, episode_rewards, episode_losses, moving_avg_rewards, solved_at_episode


def test_dqn(agent, n_episodes=5):
    """Test the trained DQN agent with visualization"""
    env = gym.make("CartPole-v1", render_mode="human")
    
    print("\n" + "=" * 60)
    print("Testing Trained DQN Agent")
    print("=" * 60)
    
    test_rewards = []
    
    for episode in range(n_episodes):
        state, _ = env.reset()
        total_reward = 0
        
        while True:
            # Use greedy policy (no exploration)
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                q_values = agent.q_network(state_tensor)
            action = q_values.argmax().item()
            
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            
            if terminated or truncated:
                break
        
        test_rewards.append(total_reward)
        print(f"Test Episode {episode + 1}: {total_reward:.0f} steps")
    
    env.close()
    print(f"\nAverage Test Reward: {np.mean(test_rewards):.2f}")
    return test_rewards


def plot_results(episode_rewards, episode_losses, moving_avg_rewards, solved_at_episode=None):
    """Plot training results with convergence analysis"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Episode rewards with convergence threshold
    axes[0, 0].plot(episode_rewards, alpha=0.4, label='Episode Reward', color='lightblue')
    axes[0, 0].plot(np.convolve(episode_rewards, np.ones(50)/50, mode='valid'), 
                    linewidth=2, label='50-episode average', color='blue')
    axes[0, 0].plot(moving_avg_rewards, linewidth=2.5, label='100-episode average', color='darkblue')
    axes[0, 0].axhline(y=195, color='green', linestyle='--', linewidth=2, label='Solved Threshold (195)', alpha=0.7)
    if solved_at_episode:
        axes[0, 0].axvline(x=solved_at_episode-1, color='red', linestyle=':', linewidth=2, label=f'Solved at ep {solved_at_episode}', alpha=0.7)
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Total Reward')
    axes[0, 0].set_title('Training Progress - Rewards & Convergence')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Training loss
    axes[0, 1].plot(episode_losses, alpha=0.6, color='orange')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Average Loss')
    axes[0, 1].set_title('Training Progress - Loss')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Cumulative average reward
    cumulative_avg = np.cumsum(episode_rewards) / (np.arange(len(episode_rewards)) + 1)
    axes[1, 0].plot(cumulative_avg, color='green')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Cumulative Average Reward')
    axes[1, 0].set_title('Learning Curve')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Histogram of rewards
    axes[1, 1].hist(episode_rewards, bins=30, color='purple', alpha=0.7, edgecolor='black')
    axes[1, 1].set_xlabel('Total Reward')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Reward Distribution')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('cartpole_dqn_training.png', dpi=150, bbox_inches='tight')
    print("\nTraining plots saved as 'cartpole_dqn_training.png'")
    plt.show()


if __name__ == "__main__":
    print("\n🧠 DEEP Q-NETWORK (DQN) - NEURAL NETWORK REINFORCEMENT LEARNING 🧠\n")
    
    # Train the agent
    agent, episode_rewards, episode_losses, moving_avg_rewards, solved_at_episode = train_dqn(n_episodes=1000)
    
    # Plot results
    plot_results(episode_rewards, episode_losses, moving_avg_rewards, solved_at_episode)
    
    # Test the trained agent
    print("\nTesting trained agent...")
    test_dqn(agent, n_episodes=5)
