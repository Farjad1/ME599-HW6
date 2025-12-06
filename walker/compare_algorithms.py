"""
Compare and visualize training results from different RL algorithms
"""

import os
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def plot_training_progress():
    """
    Plot training progress for all algorithms
    Reads from tensorboard event files or saved logs
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('RL Algorithm Comparison on BipedalWalker-v3', fontsize=16)
    
    algorithms = ['ppo', 'sac', 'td3']
    colors = {'ppo': 'blue', 'sac': 'red', 'td3': 'green'}
    
    # This is a placeholder - in practice, you'd parse tensorboard logs
    # For now, create a simple comparison script
    
    print("="*60)
    print("Training Comparison")
    print("="*60)
    print("\nTo visualize training progress:")
    print("1. During training, tensorboard logs are saved to logs/<algorithm>/tensorboard")
    print("2. Launch tensorboard:")
    print("   tensorboard --logdir logs")
    print("3. Open http://localhost:6006 in your browser")
    print("\nTensorboard will show:")
    print("  - Episode rewards over time")
    print("  - Learning curves")
    print("  - Loss values")
    print("  - Policy entropy (for PPO, SAC)")
    print("="*60)


def compare_models():
    """
    Compare trained models by testing them
    """
    from stable_baselines3 import PPO, SAC, TD3
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    import gymnasium as gym
    
    results = {}
    
    algorithms = [
        ('PPO', PPO, 'models/ppo/ppo_walker_final', 'models/ppo/vec_normalize.pkl'),
        ('SAC', SAC, 'models/sac/sac_walker_final', 'models/sac/vec_normalize.pkl'),
        ('TD3', TD3, 'models/td3/td3_walker_final', 'models/td3/vec_normalize.pkl'),
    ]
    
    print("\n" + "="*60)
    print("Model Comparison - Testing Trained Agents")
    print("="*60)
    
    for name, algo_class, model_path, norm_path in algorithms:
        if not os.path.exists(model_path + '.zip'):
            print(f"\n{name}: Model not found, skipping...")
            continue
        
        print(f"\nTesting {name}...")
        
        # Load model
        model = algo_class.load(model_path)
        
        # Create environment
        env = DummyVecEnv([lambda: gym.make('BipedalWalker-v3')])
        if os.path.exists(norm_path):
            env = VecNormalize.load(norm_path, env)
            env.training = False
            env.norm_reward = False
        
        # Test for 10 episodes
        episode_rewards = []
        episode_lengths = []
        
        for ep in range(10):
            obs = env.reset()
            total_reward = 0
            steps = 0
            done = False
            
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                total_reward += reward[0]
                steps += 1
            
            episode_rewards.append(total_reward)
            episode_lengths.append(steps)
        
        env.close()
        
        # Store results
        results[name] = {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_length': np.mean(episode_lengths),
            'std_length': np.std(episode_lengths),
            'rewards': episode_rewards
        }
        
        print(f"  Mean Reward: {results[name]['mean_reward']:.2f} ± {results[name]['std_reward']:.2f}")
        print(f"  Mean Length: {results[name]['mean_length']:.1f} ± {results[name]['std_length']:.1f}")
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    if results:
        best_algo = max(results.items(), key=lambda x: x[1]['mean_reward'])
        print(f"\nBest Algorithm: {best_algo[0]}")
        print(f"Mean Reward: {best_algo[1]['mean_reward']:.2f}")
        
        # Create comparison plot
        plt.figure(figsize=(12, 6))
        
        # Subplot 1: Mean rewards with error bars
        plt.subplot(1, 2, 1)
        algos = list(results.keys())
        means = [results[a]['mean_reward'] for a in algos]
        stds = [results[a]['std_reward'] for a in algos]
        plt.bar(algos, means, yerr=stds, capsize=5, alpha=0.7)
        plt.ylabel('Mean Episode Reward')
        plt.title('Algorithm Performance Comparison')
        plt.grid(axis='y', alpha=0.3)
        
        # Subplot 2: Episode lengths
        plt.subplot(1, 2, 2)
        means_len = [results[a]['mean_length'] for a in algos]
        stds_len = [results[a]['std_length'] for a in algos]
        plt.bar(algos, means_len, yerr=stds_len, capsize=5, alpha=0.7, color='orange')
        plt.ylabel('Mean Episode Length')
        plt.title('Episode Length Comparison')
        plt.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('algorithm_comparison.png', dpi=150)
        print(f"\nComparison plot saved to: algorithm_comparison.png")
    else:
        print("\nNo trained models found. Train models first using:")
        print("  python train_ppo.py")
        print("  python train_sac.py")
        print("  python train_td3.py")
    
    print("="*60)
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Compare RL algorithms")
    parser.add_argument("--mode", type=str, default="compare", 
                        choices=["compare", "tensorboard"],
                        help="Mode: compare models or show tensorboard info")
    
    args = parser.parse_args()
    
    if args.mode == "compare":
        compare_models()
    else:
        plot_training_progress()
