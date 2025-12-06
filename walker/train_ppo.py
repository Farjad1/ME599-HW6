"""
Train a PPO (Proximal Policy Optimization) agent on BipedalWalker-v3

PPO is a policy gradient method that's stable and sample-efficient.
Good for continuous control tasks like BipedalWalker.
"""

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
import os


def make_env():
    """Create and wrap the environment"""
    env = gym.make('BipedalWalker-v3')
    env = Monitor(env)
    return env


def train_ppo(total_timesteps=1_000_000, save_freq=50_000):
    """
    Train PPO agent on BipedalWalker
    
    Args:
        total_timesteps: Total training timesteps
        save_freq: How often to save checkpoints
    """
    # Create directories
    os.makedirs("models/ppo", exist_ok=True)
    os.makedirs("logs/ppo", exist_ok=True)
    
    # Create vectorized environment
    env = DummyVecEnv([make_env])
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)
    
    # Create eval environment
    eval_env = DummyVecEnv([make_env])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.)
    
    # Callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./models/ppo/best",
        log_path="./logs/ppo/eval",
        eval_freq=10000,
        n_eval_episodes=5,
        deterministic=True,
        render=False
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=save_freq,
        save_path="./models/ppo/checkpoints",
        name_prefix="ppo_walker"
    )
    
    # Create PPO model
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        verbose=1,
        tensorboard_log="./logs/ppo/tensorboard"
    )
    
    print("="*60)
    print("Training PPO on BipedalWalker-v3")
    print(f"Total timesteps: {total_timesteps:,}")
    print("="*60)
    
    # Train the agent
    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_callback, checkpoint_callback],
        progress_bar=True
    )
    
    # Save final model
    model.save("models/ppo/ppo_walker_final")
    env.save("models/ppo/vec_normalize.pkl")
    
    print("\n" + "="*60)
    print("Training complete!")
    print("Model saved to: models/ppo/ppo_walker_final")
    print("="*60)
    
    return model, env


def test_ppo(model_path="models/ppo/ppo_walker_final", episodes=5):
    """
    Test a trained PPO model
    
    Args:
        model_path: Path to saved model
        episodes: Number of episodes to test
    """
    # Load model
    model = PPO.load(model_path)
    
    # Load normalization stats
    env = DummyVecEnv([lambda: gym.make('BipedalWalker-v3', render_mode='human')])
    env = VecNormalize.load("models/ppo/vec_normalize.pkl", env)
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
    
    parser = argparse.ArgumentParser(description="Train or test PPO on BipedalWalker")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test"],
                        help="Mode: train or test")
    parser.add_argument("--timesteps", type=int, default=1_000_000,
                        help="Total training timesteps")
    parser.add_argument("--model", type=str, default="models/ppo/ppo_walker_final",
                        help="Model path for testing")
    
    args = parser.parse_args()
    
    if args.mode == "train":
        train_ppo(total_timesteps=args.timesteps)
    else:
        test_ppo(model_path=args.model)
