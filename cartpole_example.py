import gymnasium as gym
import numpy as np

# Create the CartPole environment
env = gym.make("CartPole-v1", render_mode="human")

# Reset the environment to get initial observation
observation, info = env.reset(seed=42)

print("=" * 50)
print("CartPole-v1 Environment Example")
print("=" * 50)
print(f"Observation space: {env.observation_space}")
print(f"Action space: {env.action_space}")
print(f"Initial observation: {observation}")
print("\nRunning a random agent for 500 steps...")
print("=" * 50)

# Run a simple random agent
total_reward = 0
steps = 0
episodes = 0

for _ in range(500):
    # Take a random action (0 = left, 1 = right)
    action = env.action_space.sample()
    
    # Step the environment
    observation, reward, terminated, truncated, info = env.step(action)
    
    total_reward += reward
    steps += 1
    
    # Check if episode ended
    if terminated or truncated:
        episodes += 1
        print(f"Episode {episodes} finished after {steps} steps with total reward: {total_reward}")
        observation, info = env.reset()
        total_reward = 0
        steps = 0

env.close()

print("=" * 50)
print("Simulation complete!")
print("=" * 50)
