"""
Bipedal Walker Demo using Gymnasium
This script demonstrates the BipedalWalker-v3 environment with random actions
"""

import gymnasium as gym
import numpy as np


def run_random_agent(episodes=5, render=True):
    """
    Run the BipedalWalker environment with random actions
    
    Args:
        episodes: Number of episodes to run
        render: Whether to render the environment
    """
    # Create the environment
    if render:
        env = gym.make('BipedalWalker-v3', render_mode='human')
    else:
        env = gym.make('BipedalWalker-v3')
    
    for episode in range(episodes):
        observation, info = env.reset()
        total_reward = 0
        steps = 0
        done = False
        
        print(f"\n{'='*50}")
        print(f"Episode {episode + 1}/{episodes}")
        print(f"{'='*50}")
        
        while not done:
            # Take a random action
            action = env.action_space.sample()
            
            # Step the environment
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            
            done = terminated or truncated
            
            if steps % 100 == 0:
                print(f"Steps: {steps}, Current Reward: {total_reward:.2f}")
        
        print(f"\nEpisode finished!")
        print(f"Total Steps: {steps}")
        print(f"Total Reward: {total_reward:.2f}")
    
    env.close()
    print(f"\n{'='*50}")
    print("Demo complete!")


def explore_environment():
    """
    Display information about the BipedalWalker environment
    """
    env = gym.make('BipedalWalker-v3')
    
    print("\n" + "="*60)
    print("BIPEDAL WALKER ENVIRONMENT INFO")
    print("="*60)
    
    print("\nObservation Space:")
    print(f"  Type: {env.observation_space}")
    print(f"  Shape: {env.observation_space.shape}")
    print(f"  Low: {env.observation_space.low}")
    print(f"  High: {env.observation_space.high}")
    
    print("\nAction Space:")
    print(f"  Type: {env.action_space}")
    print(f"  Shape: {env.action_space.shape}")
    print(f"  Low: {env.action_space.low}")
    print(f"  High: {env.action_space.high}")
    
    print("\nObservation Details (24 continuous values):")
    print("  - Hull angle")
    print("  - Hull angular velocity")
    print("  - Horizontal velocity")
    print("  - Vertical velocity")
    print("  - Hip joint 1 angle")
    print("  - Hip joint 1 speed")
    print("  - Knee joint 1 angle")
    print("  - Knee joint 1 speed")
    print("  - Leg 1 ground contact")
    print("  - Hip joint 2 angle")
    print("  - Hip joint 2 speed")
    print("  - Knee joint 2 angle")
    print("  - Knee joint 2 speed")
    print("  - Leg 2 ground contact")
    print("  - 10 LIDAR rangefinder measurements")
    
    print("\nAction Details (4 continuous values in [-1, 1]):")
    print("  - Hip joint 1 torque")
    print("  - Knee joint 1 torque")
    print("  - Hip joint 2 torque")
    print("  - Knee joint 2 torque")
    
    print("\nReward:")
    print("  - Moving forward adds reward")
    print("  - Falling down ends episode with -100 reward")
    print("  - Applying motor torque costs a small amount")
    print("  - Episode terminates if hull touches ground or walker reaches far right")
    
    print("="*60 + "\n")
    
    env.close()


if __name__ == "__main__":
    # First, explore the environment
    explore_environment()
    
    # Run random agent demo
    print("\nStarting random agent demo...")
    print("Close the rendering window to stop early, or let it complete all episodes.")
    run_random_agent(episodes=3, render=True)
