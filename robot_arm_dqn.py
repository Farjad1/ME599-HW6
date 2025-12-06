"""
DQN for 6-Axis Robotic Arm - Reach Target Task
Simulated robot arm learns to reach target positions in 3D space
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class RobotArm6DOF:
    """
    Simulated 6-axis robot arm (6 degrees of freedom)
    
    Joints: [shoulder_pan, shoulder_lift, elbow, wrist1, wrist2, wrist3]
    Link lengths: [0.2, 0.3, 0.25, 0.15, 0.1, 0.05] meters
    
    State: 12 dimensions
      - 6 joint angles (radians)
      - 6 joint velocities (rad/s)
    
    Actions: 18 discrete actions
      - Each joint can: rotate_left, stay, rotate_right (6 joints × 3 = 18)
    
    Goal: Move end-effector to target position in 3D space
    """
    
    def __init__(self):
        # Robot parameters
        self.num_joints = 6
        self.link_lengths = np.array([0.2, 0.3, 0.25, 0.15, 0.1, 0.05])
        self.max_angle = np.pi  # ±180 degrees
        self.max_velocity = 1.0  # rad/s
        
        # Action parameters
        self.angle_step = 0.1  # radians per step (~5.7 degrees)
        
        # Workspace limits (meters)
        self.max_reach = np.sum(self.link_lengths)  # ~1.05m
        
        # State: joint angles and velocities
        self.joint_angles = np.zeros(6)
        self.joint_velocities = np.zeros(6)
        
        # Target position (x, y, z)
        self.target_pos = np.array([0.5, 0.3, 0.4])
        
        # Episode parameters
        self.max_steps = 100
        self.current_step = 0
        
    def reset(self):
        """Reset robot to random initial configuration"""
        # Random initial joint angles
        self.joint_angles = np.random.uniform(-np.pi/2, np.pi/2, 6)
        self.joint_velocities = np.zeros(6)
        
        # Random target in reachable workspace
        distance = np.random.uniform(0.3, 0.8)
        theta = np.random.uniform(0, 2*np.pi)
        phi = np.random.uniform(-np.pi/4, np.pi/4)
        
        self.target_pos = np.array([
            distance * np.cos(theta) * np.cos(phi),
            distance * np.sin(theta) * np.cos(phi),
            distance * np.sin(phi) + 0.3  # Offset from ground
        ])
        
        self.current_step = 0
        
        return self._get_state()
    
    def _get_state(self):
        """
        Get current state (12D vector)
        
        Returns:
          - 6 normalized joint angles [-1, 1]
          - 6 normalized joint velocities [-1, 1]
        """
        normalized_angles = self.joint_angles / self.max_angle
        normalized_velocities = self.joint_velocities / self.max_velocity
        
        state = np.concatenate([normalized_angles, normalized_velocities])
        return state.astype(np.float32)
    
    def _forward_kinematics(self, angles=None):
        """
        Calculate end-effector position from joint angles
        Uses simplified 3D forward kinematics
        
        Returns: (x, y, z) position of end-effector
        """
        if angles is None:
            angles = self.joint_angles
        
        # Simplified FK (not accurate for real robot, but works for learning)
        x = 0
        y = 0
        z = 0
        
        # Accumulate transformations
        angle_sum = 0
        for i, (length, angle) in enumerate(zip(self.link_lengths, angles)):
            angle_sum += angle
            if i < 2:  # First two joints control XY plane
                x += length * np.cos(angle_sum)
                y += length * np.sin(angle_sum)
            else:  # Remaining joints add Z component
                z += length * np.sin(angle / 2)
                x += length * np.cos(angle_sum) * np.cos(angle / 2)
                y += length * np.sin(angle_sum) * np.cos(angle / 2)
        
        return np.array([x, y, z])
    
    def step(self, action):
        """
        Execute action (18 discrete actions: 3 per joint)
        
        Action mapping:
          0-2: Joint 0 (left, stay, right)
          3-5: Joint 1 (left, stay, right)
          ...
          15-17: Joint 5 (left, stay, right)
        
        Returns: (state, reward, done, info)
        """
        # Decode action
        joint_id = action // 3
        direction = action % 3 - 1  # -1, 0, or +1
        
        # Apply action to joint
        delta_angle = direction * self.angle_step
        self.joint_angles[joint_id] += delta_angle
        
        # Clip to joint limits
        self.joint_angles = np.clip(self.joint_angles, -self.max_angle, self.max_angle)
        
        # Update velocity (simple approximation)
        self.joint_velocities[joint_id] = delta_angle * 10  # Scale for visualization
        
        # Calculate end-effector position
        end_effector_pos = self._forward_kinematics()
        
        # Calculate distance to target
        distance = np.linalg.norm(end_effector_pos - self.target_pos)
        
        # Reward shaping
        # 1. Dense reward: negative distance (encourages moving closer)
        distance_reward = -distance
        
        # 2. Success bonus
        success_threshold = 0.05  # 5cm tolerance
        if distance < success_threshold:
            reward = 10.0  # Big reward for reaching target!
            done = True
            info = {'success': True, 'distance': distance}
        else:
            reward = distance_reward
            done = False
            info = {'success': False, 'distance': distance}
        
        # 3. Step penalty (encourage efficiency)
        reward -= 0.01
        
        # 4. Check max steps
        self.current_step += 1
        if self.current_step >= self.max_steps:
            done = True
        
        # 5. Collision penalty (simple: check if end-effector too low)
        if end_effector_pos[2] < 0:
            reward -= 5.0
            done = True
            info['collision'] = True
        
        return self._get_state(), reward, done, info
    
    def get_end_effector_position(self):
        """Get current end-effector position for visualization"""
        return self._forward_kinematics()
    
    def render(self):
        """Print current state"""
        ee_pos = self.get_end_effector_position()
        dist = np.linalg.norm(ee_pos - self.target_pos)
        print(f"End-effector: [{ee_pos[0]:.3f}, {ee_pos[1]:.3f}, {ee_pos[2]:.3f}]")
        print(f"Target:       [{self.target_pos[0]:.3f}, {self.target_pos[1]:.3f}, {self.target_pos[2]:.3f}]")
        print(f"Distance:     {dist:.3f}m")


class DQNetwork(nn.Module):
    """Deep Q-Network for robot control"""
    
    def __init__(self, state_size=12, action_size=18, hidden_size=128):
        super(DQNetwork, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size)
        )
    
    def forward(self, state):
        return self.network(state)


class ReplayBuffer:
    """Experience replay buffer"""
    
    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones))
    
    def __len__(self):
        return len(self.buffer)


class DQNRobotAgent:
    """DQN Agent for robot control"""
    
    def __init__(self, state_size=12, action_size=18):
        self.state_size = state_size
        self.action_size = action_size
        
        # Hyperparameters
        self.gamma = 0.99  # Discount factor
        self.epsilon = 1.0  # Exploration rate
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995
        self.learning_rate = 0.0001
        self.batch_size = 64
        
        # Networks
        self.policy_net = DQNetwork(state_size, action_size, hidden_size=128)
        self.target_net = DQNetwork(state_size, action_size, hidden_size=128)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)
        self.criterion = nn.MSELoss()
        
        # Replay buffer
        self.memory = ReplayBuffer(capacity=50000)
    
    def get_action(self, state, training=True):
        """Epsilon-greedy action selection"""
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.policy_net(state_tensor)
            return int(q_values.argmax().item())
    
    def train_step(self):
        """Train on a batch from replay buffer"""
        if len(self.memory) < self.batch_size:
            return None
        
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)
        
        # Current Q-values
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Target Q-values
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + (1 - dones) * self.gamma * next_q
        
        # Compute loss
        loss = self.criterion(current_q, target_q)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        return loss.item()
    
    def update_target_network(self):
        """Copy weights from policy to target network"""
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_robot(n_episodes=1000, eval_interval=50):
    """Train robot to reach targets"""
    env = RobotArm6DOF()
    agent = DQNRobotAgent(state_size=12, action_size=18)
    
    episode_rewards = []
    episode_distances = []
    success_count = 0
    
    print("\n" + "=" * 70)
    print("TRAINING 6-AXIS ROBOT ARM WITH DQN")
    print("=" * 70)
    print("Task: Move end-effector to random target positions in 3D space")
    print(f"State: 12D (6 joint angles + 6 velocities)")
    print(f"Actions: 18 discrete (3 per joint: left/stay/right)")
    print(f"Training for {n_episodes} episodes\n")
    
    for episode in range(n_episodes):
        state = env.reset()
        total_reward = 0
        done = False
        losses = []
        
        while not done:
            # Get action
            action = agent.get_action(state, training=True)
            
            # Execute action
            next_state, reward, done, info = env.step(action)
            
            # Store experience
            agent.memory.push(state, action, reward, next_state, done)
            
            # Train
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)
            
            state = next_state
            total_reward += reward
        
        # Update target network
        if episode % 10 == 0:
            agent.update_target_network()
        
        # Decay exploration
        agent.decay_epsilon()
        
        # Track performance
        episode_rewards.append(total_reward)
        episode_distances.append(info['distance'])
        if info.get('success', False):
            success_count += 1
        
        # Evaluation
        if (episode + 1) % eval_interval == 0:
            avg_reward = np.mean(episode_rewards[-eval_interval:])
            avg_distance = np.mean(episode_distances[-eval_interval:])
            success_rate = success_count / eval_interval * 100
            avg_loss = np.mean(losses) if losses else 0
            
            print(f"Episode {episode + 1}/{n_episodes}")
            print(f"  Avg Reward: {avg_reward:.2f}")
            print(f"  Avg Distance: {avg_distance:.4f}m")
            print(f"  Success Rate: {success_rate:.1f}%")
            print(f"  Epsilon: {agent.epsilon:.4f}")
            print(f"  Avg Loss: {avg_loss:.4f}")
            print()
            
            success_count = 0
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70 + "\n")
    
    return agent, episode_rewards, episode_distances


def test_robot(agent, n_episodes=10):
    """Test trained robot with visualization"""
    env = RobotArm6DOF()
    
    print("\n" + "=" * 70)
    print("TESTING TRAINED ROBOT")
    print("=" * 70 + "\n")
    
    successes = 0
    total_distances = []
    
    for episode in range(n_episodes):
        state = env.reset()
        done = False
        step = 0
        
        print(f"\nTest Episode {episode + 1}/{n_episodes}")
        print("-" * 50)
        env.render()
        
        trajectory = [env.get_end_effector_position()]
        
        while not done:
            action = agent.get_action(state, training=False)
            state, reward, done, info = env.step(action)
            step += 1
            
            trajectory.append(env.get_end_effector_position())
            
            if done:
                print(f"\nFinal state (step {step}):")
                env.render()
                if info.get('success', False):
                    print("✅ SUCCESS! Target reached!")
                    successes += 1
                else:
                    print("❌ Failed to reach target")
                total_distances.append(info['distance'])
    
    print("\n" + "=" * 70)
    print(f"Test Results:")
    print(f"  Success Rate: {successes}/{n_episodes} ({successes/n_episodes*100:.1f}%)")
    print(f"  Avg Final Distance: {np.mean(total_distances):.4f}m")
    print("=" * 70 + "\n")


def plot_training_results(episode_rewards, episode_distances):
    """Plot training progress"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Smooth curves
    window = 50
    smoothed_rewards = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
    smoothed_distances = np.convolve(episode_distances, np.ones(window)/window, mode='valid')
    
    # Rewards
    ax1.plot(episode_rewards, alpha=0.3, color='blue', label='Episode Reward')
    ax1.plot(range(window-1, len(episode_rewards)), smoothed_rewards, 
             color='darkblue', linewidth=2, label=f'{window}-episode average')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward')
    ax1.set_title('Robot Arm Training Progress - Rewards', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Distances
    ax2.plot(episode_distances, alpha=0.3, color='red', label='Final Distance')
    ax2.plot(range(window-1, len(episode_distances)), smoothed_distances,
             color='darkred', linewidth=2, label=f'{window}-episode average')
    ax2.axhline(y=0.05, color='green', linestyle='--', linewidth=2, 
                label='Success Threshold (5cm)', alpha=0.7)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Distance to Target (m)')
    ax2.set_title('Robot Arm Training Progress - Target Distance', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('robot_arm_training.png', dpi=300, bbox_inches='tight')
    print("📊 Training plot saved as 'robot_arm_training.png'\n")
    plt.show()


if __name__ == "__main__":
    print("\n🤖 DEEP Q-NETWORK FOR ROBOT ARM CONTROL 🤖\n")
    print("This example demonstrates DQN learning continuous control")
    print("for a 6-axis robot arm reaching target positions in 3D space.\n")
    print("Key features:")
    print("  - State: 12D continuous (joint angles + velocities)")
    print("  - Actions: 18 discrete (3 movements per joint)")
    print("  - Reward: Dense (distance-based) + sparse (success bonus)")
    print("  - Challenge: High-dimensional continuous control\n")
    
    # Train robot
    agent, rewards, distances = train_robot(n_episodes=1000, eval_interval=50)
    
    # Plot results
    plot_training_results(rewards, distances)
    
    # Test robot
    test_robot(agent, n_episodes=10)
    
    # Save model
    torch.save(agent.policy_net.state_dict(), 'robot_arm_dqn.pth')
    print("Model saved to 'robot_arm_dqn.pth'")
