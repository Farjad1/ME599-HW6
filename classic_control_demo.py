import gymnasium as gym
import numpy as np

def test_environment(env_name, n_episodes=3, max_steps=200):
    """Test an environment with a random agent"""
    print("\n" + "=" * 60)
    print(f"Environment: {env_name}")
    print("=" * 60)
    
    env = gym.make(env_name)
    
    # Print environment info
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    
    episode_rewards = []
    
    for episode in range(n_episodes):
        observation, info = env.reset(seed=42 + episode)
        total_reward = 0
        
        for step in range(max_steps):
            # Random action
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            
            if terminated or truncated:
                break
        
        episode_rewards.append(total_reward)
        print(f"  Episode {episode + 1}: {step + 1} steps, reward = {total_reward:.2f}")
    
    env.close()
    
    print(f"  Average reward: {np.mean(episode_rewards):.2f}")
    return episode_rewards


if __name__ == "__main__":
    print("\n" + "🎮 " * 20)
    print("CLASSIC CONTROL ENVIRONMENTS DEMO")
    print("🎮 " * 20)
    
    # List of classic control environments to test
    environments = [
        "CartPole-v1",           # Balance a pole on a cart
        "MountainCar-v0",        # Drive a car up a mountain
        "Acrobot-v1",            # Swing a two-link robot to a target height
        "Pendulum-v1",           # Swing a pendulum to upright position
    ]
    
    results = {}
    
    for env_name in environments:
        try:
            rewards = test_environment(env_name, n_episodes=3, max_steps=500)
            results[env_name] = rewards
        except Exception as e:
            print(f"  Error testing {env_name}: {e}")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for env_name, rewards in results.items():
        print(f"{env_name:25} | Avg Reward: {np.mean(rewards):8.2f}")
    
    print("\n" + "💡 " * 20)
    print("TIPS:")
    print("  - CartPole: Keep the pole balanced (max 500 steps)")
    print("  - MountainCar: Build momentum to reach the flag")
    print("  - Acrobot: Swing up to the target line")
    print("  - Pendulum: Apply torque to keep pendulum upright")
    print("💡 " * 20 + "\n")
