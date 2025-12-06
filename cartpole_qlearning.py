import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# Simple Q-Learning agent for CartPole
class QLearningAgent:
    def __init__(self, n_bins=10, learning_rate=0.1, discount_factor=0.99, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.n_bins = n_bins
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Define bins for discretizing continuous state space
        self.cart_position_bins = np.linspace(-2.4, 2.4, n_bins)
        self.cart_velocity_bins = np.linspace(-3, 3, n_bins)
        self.pole_angle_bins = np.linspace(-0.5, 0.5, n_bins)
        self.pole_velocity_bins = np.linspace(-2, 2, n_bins)
        
        # Initialize Q-table with zeros
        self.q_table = np.zeros([n_bins] * 4 + [2])  # 2 actions
    
    def discretize_state(self, observation):
        """Convert continuous state to discrete state"""
        cart_pos, cart_vel, pole_angle, pole_vel = observation
        
        discretized = [
            np.digitize(cart_pos, self.cart_position_bins),
            np.digitize(cart_vel, self.cart_velocity_bins),
            np.digitize(pole_angle, self.pole_angle_bins),
            np.digitize(pole_vel, self.pole_velocity_bins)
        ]
        
        # Clip to valid range
        discretized = [min(self.n_bins - 1, max(0, d)) for d in discretized]
        
        return tuple(discretized)
    
    def get_action(self, state):
        """Epsilon-greedy action selection"""
        if np.random.random() < self.epsilon:
            return np.random.randint(2)  # Random action
        else:
            return np.argmax(self.q_table[state])  # Best action
    
    def update_q_table(self, state, action, reward, next_state):
        """Update Q-table using Q-learning update rule"""
        best_next_action = np.argmax(self.q_table[next_state])
        td_target = reward + self.gamma * self.q_table[next_state][best_next_action]
        td_error = td_target - self.q_table[state][action]
        self.q_table[state][action] += self.lr * td_error
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_agent(n_episodes=500, max_steps=500):
    """Train the Q-learning agent"""
    env = gym.make("CartPole-v1")
    agent = QLearningAgent()
    
    episode_rewards = []
    episode_lengths = []
    
    print("Training Q-Learning Agent on CartPole-v1")
    print("=" * 50)
    
    for episode in range(n_episodes):
        observation, info = env.reset()
        state = agent.discretize_state(observation)
        
        total_reward = 0
        
        for step in range(max_steps):
            # Get action from agent
            action = agent.get_action(state)
            
            # Take action in environment
            observation, reward, terminated, truncated, info = env.step(action)
            next_state = agent.discretize_state(observation)
            
            # Update Q-table
            agent.update_q_table(state, action, reward, next_state)
            
            state = next_state
            total_reward += reward
            
            if terminated or truncated:
                break
        
        # Decay epsilon
        agent.decay_epsilon()
        
        episode_rewards.append(total_reward)
        episode_lengths.append(step + 1)
        
        # Print progress every 50 episodes
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            print(f"Episode {episode + 1}/{n_episodes} | Avg Reward (last 50): {avg_reward:.2f} | Epsilon: {agent.epsilon:.3f}")
    
    env.close()
    
    return agent, episode_rewards, episode_lengths


def test_agent(agent, n_episodes=10):
    """Test the trained agent"""
    env = gym.make("CartPole-v1", render_mode="human")
    
    print("\n" + "=" * 50)
    print("Testing Trained Agent")
    print("=" * 50)
    
    test_rewards = []
    
    for episode in range(n_episodes):
        observation, info = env.reset()
        state = agent.discretize_state(observation)
        
        total_reward = 0
        steps = 0
        
        while True:
            # Use greedy policy (no exploration)
            action = np.argmax(agent.q_table[state])
            
            observation, reward, terminated, truncated, info = env.step(action)
            state = agent.discretize_state(observation)
            
            total_reward += reward
            steps += 1
            
            if terminated or truncated:
                break
        
        test_rewards.append(total_reward)
        print(f"Test Episode {episode + 1}: {total_reward:.0f} steps")
    
    env.close()
    
    print(f"\nAverage Test Reward: {np.mean(test_rewards):.2f}")
    return test_rewards


def plot_results(episode_rewards):
    """Plot training results"""
    plt.figure(figsize=(12, 5))
    
    # Plot episode rewards
    plt.subplot(1, 2, 1)
    plt.plot(episode_rewards, alpha=0.6)
    plt.plot(np.convolve(episode_rewards, np.ones(50)/50, mode='valid'), linewidth=2, label='50-episode average')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Training Progress')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot cumulative average
    plt.subplot(1, 2, 2)
    cumulative_avg = np.cumsum(episode_rewards) / (np.arange(len(episode_rewards)) + 1)
    plt.plot(cumulative_avg)
    plt.xlabel('Episode')
    plt.ylabel('Cumulative Average Reward')
    plt.title('Cumulative Average Performance')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('cartpole_training.png', dpi=150, bbox_inches='tight')
    print("\nTraining plot saved as 'cartpole_training.png'")
    plt.show()


if __name__ == "__main__":
    # Train the agent
    agent, episode_rewards, episode_lengths = train_agent(n_episodes=500)
    
    # Plot results
    plot_results(episode_rewards)
    
    # Test the trained agent
    test_agent(agent, n_episodes=5)
