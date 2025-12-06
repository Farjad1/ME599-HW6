"""
DQN for Collaborative Robot (Cobot) - Table Tennis Rally Task
6-axis cobot with paddle learns to keep a ball in play using encoder and force sensor feedback
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import matplotlib.pyplot as plt


class CobotTableTennis:
    """
    6-DOF collaborative robot with paddle learning table tennis rallies
    
    Sensors:
      - 6 joint encoders (position + velocity)
      - 6 joint torque sensors (force feedback)
      - Paddle contact sensor (binary: ball hit or not)
      - Ball tracker (estimates ball position and velocity in 3D)
    
    State: 21 dimensions
      - 6 joint positions (normalized angles)
      - 6 joint velocities (rad/s)
      - 6 joint torques (Nm)
      - 3 ball position (x, y, z relative to robot)
    
    Actions: 18 discrete
      - Each joint: speed_down (-10°/s), maintain, speed_up (+10°/s)
    
    Goal: Hit ball back and keep rally going as long as possible
    """
    
    def __init__(self):
        # Robot parameters
        self.num_joints = 6
        self.link_lengths = np.array([0.15, 0.25, 0.20, 0.12, 0.08, 0.05])  # meters
        self.max_angle = np.pi
        self.max_velocity = 2.0  # rad/s (safe for cobot)
        self.max_torque = 5.0  # Nm (safe force limits)
        
        # Action parameters
        self.velocity_step = 0.15  # rad/s change per action
        
        # Physics parameters
        self.dt = 0.05  # 50ms timestep (20 Hz control)
        self.gravity = 9.81
        
        # Table dimensions (meters)
        self.table_width = 1.525
        self.table_length = 2.74
        self.table_height = 0.76
        self.net_height = 0.1525
        
        # Robot base position (side of table)
        self.robot_base = np.array([0.0, 0.5, 0.0])
        
        # Paddle parameters
        self.paddle_radius = 0.08  # 8cm radius
        
        # State
        self.joint_angles = np.zeros(6)
        self.joint_velocities = np.zeros(6)
        self.joint_torques = np.zeros(6)
        
        # Ball state
        self.ball_pos = np.zeros(3)
        self.ball_vel = np.zeros(3)
        self.ball_radius = 0.02  # 2cm
        
        # Episode tracking
        self.rally_count = 0
        self.steps_since_hit = 0
        self.max_steps = 500
        self.current_step = 0
        self.last_hit_quality = 0.0
        
    def reset(self):
        """Reset to start of new rally"""
        # Robot starts in ready position (slightly bent, paddle forward)
        self.joint_angles = np.array([0.0, -0.5, 0.8, 0.0, -0.3, 0.0])
        self.joint_velocities = np.zeros(6)
        self.joint_torques = np.zeros(6)
        
        # Ball starts coming from opponent side
        # Random incoming ball (simulates opponent hit)
        self.ball_pos = np.array([
            np.random.uniform(-0.3, 0.3),  # x: slight variation
            np.random.uniform(1.0, 1.5),   # y: across net
            np.random.uniform(0.3, 0.8)    # z: above table
        ])
        
        self.ball_vel = np.array([
            np.random.uniform(-0.5, 0.5),  # x: slight spin
            np.random.uniform(-2.0, -1.0), # y: toward robot (negative)
            np.random.uniform(-0.5, 0.5)   # z: slight topspin/backspin
        ])
        
        self.rally_count = 0
        self.steps_since_hit = 0
        self.current_step = 0
        self.last_hit_quality = 0.0
        
        return self._get_state()
    
    def _get_state(self):
        """
        Get sensor readings (21D state vector)
        
        Simulates real cobot sensors:
          - Encoders: joint positions and velocities
          - Torque sensors: joint forces
          - Vision: ball tracking (position relative to paddle)
        """
        # Normalize joint states
        norm_angles = self.joint_angles / self.max_angle
        norm_velocities = self.joint_velocities / self.max_velocity
        norm_torques = self.joint_torques / self.max_torque
        
        # Ball position relative to paddle
        paddle_pos = self._forward_kinematics()
        relative_ball = (self.ball_pos - paddle_pos) / 2.0  # Normalize by 2m
        
        state = np.concatenate([
            norm_angles,       # 6
            norm_velocities,   # 6
            norm_torques,      # 6
            relative_ball      # 3
        ])
        
        return state.astype(np.float32)
    
    def _forward_kinematics(self):
        """
        Calculate paddle position from joint angles
        Simplified 3D kinematics for 6-DOF arm
        """
        x, y, z = 0, 0, 0
        angle_xy = 0
        angle_z = 0
        
        # Base rotation
        angle_xy += self.joint_angles[0]
        
        # Shoulder + elbow control reach
        for i in range(1, 4):
            angle_xy += self.joint_angles[i]
            length = self.link_lengths[i]
            x += length * np.cos(angle_xy)
            y += length * np.sin(angle_xy)
        
        # Wrist controls height and orientation
        for i in range(4, 6):
            angle_z += self.joint_angles[i]
            z += self.link_lengths[i] * np.sin(angle_z)
        
        z += 0.3  # Base height offset
        
        return np.array([x, y, z])
    
    def _check_ball_paddle_collision(self, paddle_pos):
        """Check if ball hits paddle (with force sensing simulation)"""
        distance = np.linalg.norm(self.ball_pos - paddle_pos)
        
        if distance < (self.ball_radius + self.paddle_radius):
            # Collision! Calculate hit quality based on paddle velocity
            paddle_vel = self._get_paddle_velocity()
            
            # Good hit: paddle moving in right direction with good speed
            desired_direction = np.array([0, 1, 0.3])  # Toward opponent, slight lift
            desired_direction /= np.linalg.norm(desired_direction)
            
            paddle_speed = np.linalg.norm(paddle_vel)
            direction_alignment = np.dot(paddle_vel / (paddle_speed + 1e-6), desired_direction)
            
            # Hit quality: 0 to 1
            speed_quality = np.clip(paddle_speed / 2.0, 0, 1)  # Ideal ~2 m/s
            direction_quality = (direction_alignment + 1) / 2  # -1 to 1 → 0 to 1
            hit_quality = 0.5 * speed_quality + 0.5 * direction_quality
            
            # Reflect ball (simplified physics)
            impact_normal = (self.ball_pos - paddle_pos) / distance
            self.ball_vel = paddle_vel + 1.5 * impact_normal  # Add paddle velocity + bounce
            
            # Add some randomness (ball spin, etc.)
            self.ball_vel += np.random.normal(0, 0.2, 3)
            
            # Simulate torque spike (force sensor reading)
            impact_force = paddle_speed * 2.0  # Simplified
            self.joint_torques += np.random.uniform(0.5, impact_force, 6)
            
            return True, hit_quality
        
        return False, 0.0
    
    def _get_paddle_velocity(self):
        """Calculate paddle velocity from joint velocities (Jacobian approximation)"""
        # Simplified: velocity is sum of joint contributions
        velocity = np.zeros(3)
        for i, (vel, length) in enumerate(zip(self.joint_velocities, self.link_lengths)):
            velocity[0] += vel * length * 0.3
            velocity[1] += vel * length * 0.5
            velocity[2] += vel * length * 0.2
        return velocity
    
    def _update_ball_physics(self):
        """Update ball position with gravity and air resistance"""
        # Gravity
        self.ball_vel[2] -= self.gravity * self.dt
        
        # Air resistance (simplified)
        self.ball_vel *= 0.99
        
        # Update position
        self.ball_pos += self.ball_vel * self.dt
    
    def step(self, action):
        """
        Execute action: change joint velocity
        
        Action space (18):
          0-2:   Joint 0 (decrease_speed, maintain, increase_speed)
          3-5:   Joint 1 (decrease_speed, maintain, increase_speed)
          ...
          15-17: Joint 5 (decrease_speed, maintain, increase_speed)
        """
        # Decode action
        joint_id = action // 3
        velocity_change = (action % 3 - 1) * self.velocity_step  # -1, 0, +1
        
        # Update target velocity
        self.joint_velocities[joint_id] += velocity_change
        self.joint_velocities = np.clip(self.joint_velocities, -self.max_velocity, self.max_velocity)
        
        # Move joints (simple integration)
        self.joint_angles += self.joint_velocities * self.dt
        self.joint_angles = np.clip(self.joint_angles, -self.max_angle, self.max_angle)
        
        # Simulate torque (proportional to velocity + small noise)
        self.joint_torques = np.abs(self.joint_velocities) * 1.5 + np.random.normal(0, 0.1, 6)
        self.joint_torques = np.clip(self.joint_torques, 0, self.max_torque)
        
        # Get paddle position
        paddle_pos = self._forward_kinematics()
        
        # Check collision
        hit, hit_quality = self._check_ball_paddle_collision(paddle_pos)
        
        # Update ball physics
        self._update_ball_physics()
        
        # Calculate reward
        reward = 0.0
        done = False
        info = {}
        
        if hit:
            # Successful hit!
            base_reward = 10.0
            quality_bonus = hit_quality * 5.0
            reward = base_reward + quality_bonus
            
            self.rally_count += 1
            self.steps_since_hit = 0
            self.last_hit_quality = hit_quality
            
            info['hit'] = True
            info['hit_quality'] = hit_quality
            info['rally_count'] = self.rally_count
            
        else:
            # No hit - small penalty for time
            reward = -0.05
            self.steps_since_hit += 1
        
        # Dense reward: move paddle toward predicted ball intercept point
        predicted_ball = self.ball_pos + self.ball_vel * 0.3  # 300ms prediction
        distance_to_intercept = np.linalg.norm(paddle_pos - predicted_ball)
        reward -= distance_to_intercept * 0.1
        
        # Check failure conditions
        # 1. Ball hit ground or went out of bounds
        if self.ball_pos[2] < 0 or abs(self.ball_pos[0]) > 2 or abs(self.ball_pos[1]) > 3:
            reward -= 5.0
            done = True
            info['reason'] = 'ball_out'
        
        # 2. Missed ball (too long since last hit)
        if self.steps_since_hit > 100:  # 5 seconds at 20Hz
            reward -= 3.0
            done = True
            info['reason'] = 'missed'
        
        # 3. Safety: excessive torque (cobot safety feature!)
        if np.any(self.joint_torques > self.max_torque * 0.9):
            reward -= 2.0
            done = True
            info['reason'] = 'torque_limit'
        
        # 4. Max steps
        self.current_step += 1
        if self.current_step >= self.max_steps:
            done = True
            info['reason'] = 'max_steps'
        
        # Bonus for long rallies
        if self.rally_count > 0:
            reward += self.rally_count * 0.5
        
        info['rally_count'] = self.rally_count
        info['distance'] = distance_to_intercept
        
        return self._get_state(), reward, done, info
    
    def render(self):
        """Print current state"""
        paddle_pos = self._forward_kinematics()
        print(f"Paddle: [{paddle_pos[0]:.2f}, {paddle_pos[1]:.2f}, {paddle_pos[2]:.2f}]")
        print(f"Ball:   [{self.ball_pos[0]:.2f}, {self.ball_pos[1]:.2f}, {self.ball_pos[2]:.2f}]")
        print(f"Ball vel: [{self.ball_vel[0]:.2f}, {self.ball_vel[1]:.2f}, {self.ball_vel[2]:.2f}]")
        print(f"Rally count: {self.rally_count}")
        print(f"Torques: {self.joint_torques}")


class DQNetwork(nn.Module):
    """Deep Q-Network for cobot control"""
    
    def __init__(self, state_size=21, action_size=18, hidden_size=256):
        super(DQNetwork, self).__init__()
        
        # Larger network for complex dynamics
        self.network = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size)
        )
    
    def forward(self, state):
        return self.network(state)


class ReplayBuffer:
    """Prioritized experience replay for better learning"""
    
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)
        self.priorities = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
        # Higher priority for successful hits
        priority = abs(reward) + 1.0
        self.priorities.append(priority)
    
    def sample(self, batch_size):
        # Sample with priorities
        priorities = np.array(self.priorities)
        probabilities = priorities / priorities.sum()
        
        indices = np.random.choice(len(self.buffer), batch_size, p=probabilities)
        batch = [self.buffer[i] for i in indices]
        
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones))
    
    def __len__(self):
        return len(self.buffer)


class DQNCobotAgent:
    """DQN Agent for cobot table tennis"""
    
    def __init__(self, state_size=21, action_size=18):
        self.state_size = state_size
        self.action_size = action_size
        
        # Hyperparameters
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.997
        self.learning_rate = 0.0001
        self.batch_size = 128
        
        # Networks
        self.policy_net = DQNetwork(state_size, action_size, hidden_size=256)
        self.target_net = DQNetwork(state_size, action_size, hidden_size=256)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)
        self.criterion = nn.SmoothL1Loss()  # Huber loss for stability
        
        # Replay buffer
        self.memory = ReplayBuffer(capacity=100000)
    
    def get_action(self, state, training=True):
        """Epsilon-greedy with action noise for exploration"""
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.policy_net(state_tensor)
            return int(q_values.argmax().item())
    
    def train_step(self):
        """Train on batch with gradient clipping"""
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
        
        # Target Q-values (Double DQN)
        with torch.no_grad():
            # Use policy net to select action
            next_actions = self.policy_net(next_states).argmax(1)
            # Use target net to evaluate
            next_q = self.target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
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
        """Soft update: slowly blend policy into target"""
        tau = 0.005  # Soft update parameter
        for target_param, policy_param in zip(self.target_net.parameters(), 
                                               self.policy_net.parameters()):
            target_param.data.copy_(tau * policy_param.data + (1 - tau) * target_param.data)
    
    def decay_epsilon(self):
        """Decay exploration"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_cobot(n_episodes=2000, eval_interval=50):
    """Train cobot to play table tennis"""
    env = CobotTableTennis()
    agent = DQNCobotAgent(state_size=21, action_size=18)
    
    episode_rewards = []
    episode_rallies = []
    episode_hit_qualities = []
    
    print("\n" + "=" * 70)
    print("🏓 TRAINING COLLABORATIVE ROBOT FOR TABLE TENNIS 🏓")
    print("=" * 70)
    print("Robot: 6-DOF cobot with paddle")
    print("Sensors: Encoders (6) + Torque sensors (6) + Ball tracker")
    print("Task: Keep rally going by hitting ball back")
    print(f"Training for {n_episodes} episodes\n")
    
    best_rally = 0
    
    for episode in range(n_episodes):
        state = env.reset()
        total_reward = 0
        done = False
        losses = []
        max_rally = 0
        best_hit_quality = 0
        
        while not done:
            action = agent.get_action(state, training=True)
            next_state, reward, done, info = env.step(action)
            
            agent.memory.push(state, action, reward, next_state, done)
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)
            
            state = next_state
            total_reward += reward
            
            if 'rally_count' in info:
                max_rally = max(max_rally, info['rally_count'])
            if 'hit_quality' in info:
                best_hit_quality = max(best_hit_quality, info['hit_quality'])
        
        # Soft update target network
        agent.update_target_network()
        agent.decay_epsilon()
        
        episode_rewards.append(total_reward)
        episode_rallies.append(max_rally)
        episode_hit_qualities.append(best_hit_quality)
        
        if max_rally > best_rally:
            best_rally = max_rally
        
        # Evaluation
        if (episode + 1) % eval_interval == 0:
            avg_reward = np.mean(episode_rewards[-eval_interval:])
            avg_rally = np.mean(episode_rallies[-eval_interval:])
            avg_quality = np.mean([q for q in episode_hit_qualities[-eval_interval:] if q > 0] or [0])
            avg_loss = np.mean(losses) if losses else 0
            
            print(f"Episode {episode + 1}/{n_episodes}")
            print(f"  Avg Reward: {avg_reward:.2f}")
            print(f"  Avg Rally Length: {avg_rally:.2f} hits")
            print(f"  Best Rally Ever: {best_rally} hits")
            print(f"  Avg Hit Quality: {avg_quality:.3f}")
            print(f"  Epsilon: {agent.epsilon:.4f}")
            print(f"  Avg Loss: {avg_loss:.4f}")
            print()
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print(f"Best rally achieved: {best_rally} consecutive hits!")
    print("=" * 70 + "\n")
    
    return agent, episode_rewards, episode_rallies, episode_hit_qualities


def test_cobot(agent, n_episodes=5):
    """Test trained cobot"""
    env = CobotTableTennis()
    
    print("\n" + "=" * 70)
    print("TESTING TRAINED COBOT")
    print("=" * 70 + "\n")
    
    for episode in range(n_episodes):
        state = env.reset()
        done = False
        step = 0
        
        print(f"\nTest Episode {episode + 1}/{n_episodes}")
        print("-" * 50)
        
        max_rally = 0
        hit_count = 0
        
        while not done:
            action = agent.get_action(state, training=False)
            state, reward, done, info = env.step(action)
            step += 1
            
            if 'hit' in info and info['hit']:
                hit_count += 1
                print(f"✅ HIT #{hit_count} at step {step} (quality: {info['hit_quality']:.3f})")
            
            if 'rally_count' in info:
                max_rally = max(max_rally, info['rally_count'])
            
            if done:
                print(f"\nEpisode ended at step {step}")
                print(f"Reason: {info.get('reason', 'unknown')}")
                print(f"Final rally: {max_rally} consecutive hits")
                break


def plot_training_results(rewards, rallies, hit_qualities):
    """Plot training progress"""
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    window = 50
    
    # Rewards
    smoothed_rewards = np.convolve(rewards, np.ones(window)/window, mode='valid')
    axes[0].plot(rewards, alpha=0.3, color='blue')
    axes[0].plot(range(window-1, len(rewards)), smoothed_rewards, 
                 color='darkblue', linewidth=2)
    axes[0].set_ylabel('Total Reward')
    axes[0].set_title('Cobot Table Tennis Training - Rewards', fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Rally length
    smoothed_rallies = np.convolve(rallies, np.ones(window)/window, mode='valid')
    axes[1].plot(rallies, alpha=0.3, color='green')
    axes[1].plot(range(window-1, len(rallies)), smoothed_rallies,
                 color='darkgreen', linewidth=2)
    axes[1].set_ylabel('Rally Length (hits)')
    axes[1].set_title('Rally Performance', fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    # Hit quality
    qualities_filtered = [q if q > 0 else np.nan for q in hit_qualities]
    axes[2].scatter(range(len(qualities_filtered)), qualities_filtered, 
                   alpha=0.3, s=10, color='red')
    axes[2].set_xlabel('Episode')
    axes[2].set_ylabel('Hit Quality (0-1)')
    axes[2].set_title('Hit Quality Over Time', fontweight='bold')
    axes[2].set_ylim([0, 1])
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('cobot_table_tennis_training.png', dpi=300, bbox_inches='tight')
    print("📊 Training plot saved as 'cobot_table_tennis_training.png'\n")
    plt.show()


if __name__ == "__main__":
    print("\n🤖🏓 COBOT TABLE TENNIS WITH DQN 🏓🤖\n")
    print("Collaborative robot with paddle learns table tennis rallies")
    print("using encoder and force sensor feedback!\n")
    
    # Train cobot
    agent, rewards, rallies, qualities = train_cobot(n_episodes=2000, eval_interval=50)
    
    # Plot results
    plot_training_results(rewards, rallies, qualities)
    
    # Test
    test_cobot(agent, n_episodes=5)
    
    # Save model
    torch.save(agent.policy_net.state_dict(), 'cobot_table_tennis.pth')
    print("\nModel saved to 'cobot_table_tennis.pth'")
