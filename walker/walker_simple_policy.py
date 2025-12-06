"""
Bipedal Walker with a Simple Heuristic Policy
This demonstrates a basic policy that tries to keep the walker balanced
"""

import gymnasium as gym
import numpy as np


class SimplePolicy:
    """
    A simple heuristic policy for BipedalWalker
    """
    
    def __init__(self):
        self.step_count = 0
    
    def get_action(self, observation):
        """
        Simple policy based on observation
        
        Observation indices:
        0: hull_angle
        1: hull_angularVelocity
        2: vel_x
        3: vel_y
        4-7: leg 1 (hip angle, hip speed, knee angle, knee speed)
        8: leg 1 ground contact
        9-12: leg 2 (hip angle, hip speed, knee angle, knee speed)
        13: leg 2 ground contact
        14-23: 10 LIDAR readings
        """
        hull_angle = observation[0]
        hull_velocity = observation[1]
        vel_x = observation[2]
        
        # Simple balancing strategy
        # Try to keep hull upright and move forward
        
        # Hip and knee actions (4 continuous actions)
        action = np.zeros(4)
        
        # Compensate for hull angle
        balance_correction = -hull_angle * 2.0 - hull_velocity * 0.5
        
        # Hip joint 1
        action[0] = np.clip(balance_correction + 0.3, -1, 1)
        # Knee joint 1
        action[1] = np.clip(0.4, -1, 1)
        # Hip joint 2
        action[2] = np.clip(balance_correction - 0.3, -1, 1)
        # Knee joint 2
        action[3] = np.clip(0.4, -1, 1)
        
        self.step_count += 1
        
        return action
    
    def reset(self):
        """Reset the policy state"""
        self.step_count = 0


def run_simple_policy(episodes=5, render=True):
    """
    Run the BipedalWalker environment with a simple heuristic policy
    
    Args:
        episodes: Number of episodes to run
        render: Whether to render the environment
    """
    # Create the environment
    if render:
        env = gym.make('BipedalWalker-v3', render_mode='human')
    else:
        env = gym.make('BipedalWalker-v3')
    
    policy = SimplePolicy()
    
    for episode in range(episodes):
        observation, info = env.reset()
        policy.reset()
        total_reward = 0
        steps = 0
        done = False
        
        print(f"\n{'='*50}")
        print(f"Episode {episode + 1}/{episodes}")
        print(f"{'='*50}")
        
        while not done:
            # Get action from policy
            action = policy.get_action(observation)
            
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
    print("Simple policy demo complete!")


if __name__ == "__main__":
    print("Running BipedalWalker with Simple Heuristic Policy")
    print("This policy tries to keep the walker balanced and moving forward")
    run_simple_policy(episodes=3, render=True)
