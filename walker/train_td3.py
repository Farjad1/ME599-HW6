"""
Train a TD3 (Twin Delayed Deep Deterministic Policy Gradient) agent on BipedalWalker-v3

TD3 is an off-policy algorithm that improves upon DDPG.
Great for continuous control with smooth policies.
"""

import gymnasium as gym
from stable_baselines3 import TD3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
import numpy as np
import os


def make_env():
    """Create and wrap the environment"""
    env = gym.make('BipedalWalker-v3')
    env = Monitor(env)
    return env


def train_td3(total_timesteps=1_000_000, save_freq=50_000):
    """
    Train TD3 agent on BipedalWalker
    
    Args:
        total_timesteps: Total training timesteps
        save_freq: How often to save checkpoints
    """
    # Create directories
    os.makedirs("models/td3", exist_ok=True)
    os.makedirs("logs/td3", exist_ok=True)
    
    # Create vectorized environment
    env = DummyVecEnv([make_env])
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)
    
    # Create eval environment
    eval_env = DummyVecEnv([make_env])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.)
    
    # Action noise for exploration
    n_actions = env.action_space.shape[-1]
    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions),
        sigma=0.1 * np.ones(n_actions)
    )
    
    # Callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./models/td3/best",
        log_path="./logs/td3/eval",
        eval_freq=10000,
        n_eval_episodes=5,
        deterministic=True,
        render=False
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=save_freq,
        save_path="./models/td3/checkpoints",
        name_prefix="td3_walker"
    )
    
    # Create TD3 model
    model = TD3(
        "MlpPolicy",
        env,
        learning_rate=1e-3,
        buffer_size=200000,
        learning_starts=10000,
        batch_size=100,
        tau=0.005,
        gamma=0.98,
        train_freq=(1, "episode"),
        gradient_steps=-1,
        action_noise=action_noise,
        policy_delay=2,
        target_policy_noise=0.2,
        target_noise_clip=0.5,
        verbose=1,
        tensorboard_log="./logs/td3/tensorboard"
    )
    
    print("="*60)
    print("Training TD3 on BipedalWalker-v3")
    print(f"Total timesteps: {total_timesteps:,}")
    print("="*60)
    
    # Train the agent
    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_callback, checkpoint_callback],
        progress_bar=True
    )
    
    # Save final model
    model.save("models/td3/td3_walker_final")
    env.save("models/td3/vec_normalize.pkl")
    
    print("\n" + "="*60)
    print("Training complete!")
    print("Model saved to: models/td3/td3_walker_final")
    print("="*60)
    
    return model, env


def test_td3(model_path="models/td3/td3_walker_final", episodes=5):
    """
    Test a trained TD3 model
    
    Args:
        model_path: Path to saved model
        episodes: Number of episodes to test
    """
    # Load model
    model = TD3.load(model_path)
    
    # Load normalization stats
    env = DummyVecEnv([lambda: gym.make('BipedalWalker-v3', render_mode='human')])
    env = VecNormalize.load("models/td3/vec_normalize.pkl", env)
    env.training = False
    env.norm_reward = False
    
    # Test episodes
    for episode in range(episodes):
        obs = env.reset()
        total_reward = 0
        steps = 0
        done = False
        
        print(f"\n{'='*50}")
        print(f"Episode {episode + 1}/{episodes}")
        print(f"{'='*50}")
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            total_reward += reward[0]
            steps += 1
        
        print(f"Steps: {steps}")
        print(f"Total Reward: {total_reward:.2f}")
    
    env.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train or test TD3 on BipedalWalker")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test"],
                        help="Mode: train or test")
    parser.add_argument("--timesteps", type=int, default=1_000_000,
                        help="Total training timesteps")
    parser.add_argument("--model", type=str, default="models/td3/td3_walker_final",
                        help="Model path for testing")
    
    args = parser.parse_args()
    
    if args.mode == "train":
        train_td3(total_timesteps=args.timesteps)
    else:
        test_td3(model_path=args.model)
