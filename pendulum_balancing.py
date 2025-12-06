"""
DQN for Inverted Pendulum Balancing with Robot Arm
6-DOF robot arm balances stick on its end-effector using ONLY internal sensors
(encoders, torque sensors, accelerometers - no cameras!)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import matplotlib.pyplot as plt


class RobotArmPendulum:
    """
    6-DOF robot arm balancing inverted pendulum (stick) on end-effector
    
    Real-world equivalent: Like balancing a broomstick on your palm
    
    SENSORS (all internal to robot):
      - 6 joint encoders: position + velocity + acceleration
      - 6 torque sensors: force at each joint
    
    NO EXTERNAL SENSORS: Robot must "feel" the pendulum ONLY through torque changes
    Key insight: Wrist torque changes reveal pendulum tilt direction!
    
    State: 24 dimensions
      - 6 joint positions
      - 6 joint velocities  
      - 6 joint accelerations (computed from velocity changes)
      - 6 joint torques (especially wrist torque reveals balance!)
      - 3 pendulum angles (roll, pitch, yaw from IMU)
    
    Actions: 6 discrete
      - Move end-effector: [+X, -X, +Y, -Y, +Z, -Z]
      - Must move base quickly to keep pendulum balanced
    
    Goal: Keep pendulum upright as long as possible
    """
    
    def __init__(self):
        # Robot parameters
        self.num_joints = 6
        self.link_lengths = np.array([0.15, 0.25, 0.20, 0.12, 0.08, 0.05])
        self.max_angle = np.pi
        self.max_velocity = 3.0  # rad/s
        self.max_acceleration = 10.0  # rad/s²
        self.max_torque = 8.0  # Nm
        
        # Pendulum parameters (short fat stick balanced on end-effector)
        self.pendulum_length = 0.15  # 15cm short stick (easy to balance)
        self.pendulum_mass = 0.5     # 500g (heavier = more stable but stronger torque signal)
        self.gravity = 9.81
        
        # Motion parameters (slow drift)
        self.drift_velocity = 0.03   # 3cm/s slow drift
        self.drift_direction = np.random.choice(6)  # Random initial direction
        
        # Control parameters
        self.dt = 0.02  # 50Hz control rate (20ms)
        self.ee_move_step = 0.015  # 1.5cm per step
        
        # State variables - Robot
        self.joint_angles = np.zeros(6)
        self.joint_velocities = np.zeros(6)
        self.joint_accelerations = np.zeros(6)
        self.joint_torques = np.zeros(6)
        self.prev_joint_velocities = np.zeros(6)
        
        # State variables - Pendulum (internal simulation only, NOT in state!)
        self.pendulum_angle = np.zeros(2)  # [pitch, roll] in radians - hidden from agent
        self.pendulum_angular_vel = np.zeros(2)  # rad/s - hidden from agent
        
        # End-effector state
        self.ee_position = np.zeros(3)
        self.ee_velocity = np.zeros(3)
        
        # Episode tracking
        self.max_steps = 1000  # 20 seconds at 50Hz
        self.current_step = 0
        self.balance_time = 0
        
    def reset(self):
        """Reset to initial balanced position with small perturbation"""
        # Robot starts in comfortable configuration
        self.joint_angles = np.array([0.0, -0.3, 0.6, 0.0, -0.3, 0.0])
        self.joint_velocities = np.zeros(6)
        self.joint_accelerations = np.zeros(6)
        self.joint_torques = np.zeros(6)
        self.prev_joint_velocities = np.zeros(6)
        
        # Pendulum starts perfectly upright (short stick is stable initially)
        self.pendulum_angle = np.zeros(2)  # Perfectly vertical
        self.pendulum_angular_vel = np.zeros(2)
        
        # Random drift direction
        self.drift_direction = np.random.choice(6)
        
        # Calculate initial end-effector position
        self.ee_position = self._forward_kinematics()
        self.ee_velocity = np.zeros(3)
        
        self.current_step = 0
        self.balance_time = 0
        
        return self._get_state()
    
    def _get_state(self):
        """
        Get state from internal sensors only (24D)
        
        Simulates real robot sensors:
          - Encoders: joint positions, velocities (computed), accelerations (computed)
          - Torque sensors: forces at each joint (KEY: wrist torque reveals tilt!)
        
        NO IMU, NO cameras, NO external tracking!
        Agent must infer pendulum state ONLY from torque changes
        """
        # Normalize all sensor readings
        norm_angles = self.joint_angles / self.max_angle
        norm_velocities = self.joint_velocities / self.max_velocity
        norm_accelerations = self.joint_accelerations / self.max_acceleration
        norm_torques = self.joint_torques / self.max_torque
        
        state = np.concatenate([
            norm_angles,              # 6 - Where are joints?
            norm_velocities,          # 6 - How fast moving?
            norm_accelerations,       # 6 - How quickly accelerating?
            norm_torques,             # 6 - How much force? (wrist torque = balance sensor!)
        ])
        
        return state.astype(np.float32)
    
    def _forward_kinematics(self):
        """Calculate end-effector position from joint angles"""
        x, y, z = 0, 0, 0
        angle_sum = 0
        
        for i, (length, angle) in enumerate(zip(self.link_lengths, self.joint_angles)):
            angle_sum += angle
            if i < 3:
                x += length * np.cos(angle_sum)
                y += length * np.sin(angle_sum)
            else:
                z += length * np.sin(angle / 2)
        
        z += 0.3  # Base height
        return np.array([x, y, z])
    
    def _inverse_kinematics_velocity(self, desired_ee_velocity):
        """
        Simplified velocity IK: convert desired end-effector velocity to joint velocities
        (In real robot, this would use Jacobian matrix)
        """
        # Simplified: distribute velocity across joints
        # Real robots use Jacobian: dq = J^(-1) * dx
        
        # Weight joints by distance from base (more distal = more effect)
        weights = np.linspace(0.5, 1.5, 6)
        
        joint_vel_contribution = np.zeros(6)
        for i in range(6):
            # Each joint contributes to end-effector motion
            if i < 2:  # Base joints mainly affect X, Y
                joint_vel_contribution[i] = (desired_ee_velocity[0] + 
                                            desired_ee_velocity[1]) * weights[i]
            elif i < 4:  # Mid joints affect all axes
                joint_vel_contribution[i] = (desired_ee_velocity[0] + 
                                            desired_ee_velocity[1] + 
                                            desired_ee_velocity[2] * 0.5) * weights[i]
            else:  # Wrist joints mainly fine tune
                joint_vel_contribution[i] = (desired_ee_velocity[2]) * weights[i]
        
        return joint_vel_contribution
    
    def _update_pendulum_physics(self, ee_acceleration):
        """
        Update pendulum dynamics based on end-effector acceleration
        The pendulum "feels" the base motion through inertia
        
        This simulates what the IMU sensor measures!
        """
        # Pendulum dynamics (simplified inverted pendulum on moving base)
        # θ̈ = (g/L)sin(θ) - (a/L)cos(θ)
        # where a is base acceleration
        
        for i in range(2):  # pitch and roll
            theta = self.pendulum_angle[i]
            
            # Gravitational torque (wants to fall)
            gravity_term = (self.gravity / self.pendulum_length) * np.sin(theta)
            
            # Acceleration torque (base movement can stabilize)
            # For pitch: use Y acceleration, for roll: use X acceleration
            base_accel = ee_acceleration[i]  # Simplified
            accel_term = (base_accel / self.pendulum_length) * np.cos(theta)
            
            # Angular acceleration
            alpha = gravity_term - accel_term
            
            # Damping (air resistance + friction)
            damping = -0.5 * self.pendulum_angular_vel[i]
            alpha += damping
            
            # Update angular velocity and angle
            self.pendulum_angular_vel[i] += alpha * self.dt
            self.pendulum_angle[i] += self.pendulum_angular_vel[i] * self.dt
    
    def _compute_torques(self):
        """
        Compute joint torques based on pendulum weight and motion
        This is what the torque sensors measure!
        
        KEY: Wrist torque (joints 4,5) reveals pendulum tilt direction!
        When pendulum tilts +X, wrist torque increases in that direction
        """
        # Base torque from pendulum weight (constant)
        pendulum_weight = self.pendulum_mass * self.gravity
        
        # Torque increases with pendulum tilt (more force to counteract)
        tilt_magnitude = np.linalg.norm(self.pendulum_angle)
        
        # Dynamic torques from pendulum motion
        angular_vel_magnitude = np.linalg.norm(self.pendulum_angular_vel)
        
        # Distribute torque across joints (distal joints feel more)
        for i in range(6):
            # Static torque (base load)
            base_torque = pendulum_weight * self.link_lengths[i] * 0.3
            
            # Dynamic torque from tilt (STRONG signal at wrist!)
            if i >= 4:  # Wrist joints (4, 5)
                # Wrist torque directly reveals tilt direction
                # Tilt in +X creates torque in joint 4, +Y in joint 5
                if i == 4:
                    tilt_torque = self.pendulum_angle[0] * 3.0  # X-axis tilt
                else:
                    tilt_torque = self.pendulum_angle[1] * 3.0  # Y-axis tilt
            else:
                tilt_torque = tilt_magnitude * 1.0 * (i + 1) / 6
            
            # Inertial torque from motion
            motion_torque = angular_vel_magnitude * (i + 1) / 6
            
            # Joint velocity contributes
            velocity_torque = abs(self.joint_velocities[i]) * 0.5
            
            # Add noise (sensor noise)
            noise = np.random.normal(0, 0.05)
            
            self.joint_torques[i] = (base_torque + tilt_torque + 
                                    motion_torque + velocity_torque + noise)
        
        # Clip to max torque
        self.joint_torques = np.clip(self.joint_torques, 0, self.max_torque)
    
    def step(self, action):
        """
        Execute action: move end-effector in one direction
        
        Actions (6):
          0: Move +X (right)
          1: Move -X (left)
          2: Move +Y (forward)
          3: Move -Y (backward)
          4: Move +Z (up)
          5: Move -Z (down)
        """
        # Apply slow constant drift in one direction
        drift_ee_vel = np.zeros(3)
        if self.drift_direction == 0:
            drift_ee_vel[0] = self.drift_velocity  # Drift +X
        elif self.drift_direction == 1:
            drift_ee_vel[0] = -self.drift_velocity  # Drift -X
        elif self.drift_direction == 2:
            drift_ee_vel[1] = self.drift_velocity  # Drift +Y
        elif self.drift_direction == 3:
            drift_ee_vel[1] = -self.drift_velocity  # Drift -Y
        elif self.drift_direction == 4:
            drift_ee_vel[2] = self.drift_velocity  # Drift +Z
        elif self.drift_direction == 5:
            drift_ee_vel[2] = -self.drift_velocity  # Drift -Z
        
        # Decode action to desired end-effector velocity (agent's correction)
        action_ee_vel = np.zeros(3)
        if action == 0:
            action_ee_vel[0] = self.ee_move_step / self.dt  # +X
        elif action == 1:
            action_ee_vel[0] = -self.ee_move_step / self.dt  # -X
        elif action == 2:
            action_ee_vel[1] = self.ee_move_step / self.dt  # +Y
        elif action == 3:
            action_ee_vel[1] = -self.ee_move_step / self.dt  # -Y
        elif action == 4:
            action_ee_vel[2] = self.ee_move_step / self.dt  # +Z
        elif action == 5:
            action_ee_vel[2] = -self.ee_move_step / self.dt  # -Z
        
        # Combine drift and action
        desired_ee_vel = drift_ee_vel + action_ee_vel
        
        # Convert to joint velocities (inverse kinematics)
        target_joint_vel = self._inverse_kinematics_velocity(desired_ee_vel)
        
        # Update joint velocities (with acceleration limits)
        max_vel_change = self.max_acceleration * self.dt
        vel_change = np.clip(target_joint_vel - self.joint_velocities, 
                            -max_vel_change, max_vel_change)
        self.joint_velocities += vel_change
        self.joint_velocities = np.clip(self.joint_velocities, 
                                        -self.max_velocity, self.max_velocity)
        
        # Compute joint accelerations (for sensors)
        self.joint_accelerations = (self.joint_velocities - self.prev_joint_velocities) / self.dt
        self.prev_joint_velocities = self.joint_velocities.copy()
        
        # Update joint positions
        self.joint_angles += self.joint_velocities * self.dt
        self.joint_angles = np.clip(self.joint_angles, -self.max_angle, self.max_angle)
        
        # Update end-effector position
        prev_ee_pos = self.ee_position.copy()
        self.ee_position = self._forward_kinematics()
        self.ee_velocity = (self.ee_position - prev_ee_pos) / self.dt
        ee_acceleration = (self.ee_velocity - desired_ee_vel) / self.dt
        
        # Update pendulum physics (affected by base acceleration)
        self._update_pendulum_physics(ee_acceleration)
        
        # Update torque sensors
        self._compute_torques()
        
        # Calculate reward
        reward, done, info = self._calculate_reward()
        
        self.current_step += 1
        if self.current_step >= self.max_steps:
            done = True
            info['reason'] = 'max_steps'
            info['success'] = True
        
        return self._get_state(), reward, done, info
    
    def _calculate_reward(self):
        """
        Reward shaping for balancing
        """
        reward = 0.0
        done = False
        info = {}
        
        # Primary: Keep pendulum upright (short stick is more stable)
        tilt = np.linalg.norm(self.pendulum_angle)
        
        # Dense reward: inversely proportional to tilt
        if tilt < 0.5:  # Within ~28 degrees (short stick more forgiving)
            balance_reward = 1.0 - (tilt / 0.5)  # 1.0 when perfect, 0 at limit
            reward += balance_reward * 10
            self.balance_time += self.dt
        else:
            # Fell over!
            reward -= 10.0
            done = True
            info['reason'] = 'fell'
        
        # Bonus for staying balanced
        reward += 0.1  # Small reward for each timestep upright
        
        # Penalty for excessive motion (energy efficiency)
        motion_penalty = np.sum(np.abs(self.joint_velocities)) * 0.01
        reward -= motion_penalty
        
        # Penalty for high torques (gentler is better)
        torque_penalty = np.sum(self.joint_torques) * 0.005
        reward -= torque_penalty
        
        # Huge penalty if torque limits exceeded (safety!)
        if np.any(self.joint_torques > self.max_torque * 0.95):
            reward -= 5.0
            done = True
            info['reason'] = 'torque_limit'
        
        # Bonus for long balance
        if self.balance_time > 5.0:  # 5 seconds
            reward += 5.0
        if self.balance_time > 10.0:  # 10 seconds
            reward += 10.0
        
        info['balance_time'] = self.balance_time
        info['tilt'] = tilt
        info['tilt_deg'] = np.degrees(tilt)
        
        return reward, done, info
    
    def render(self):
        """Print current state"""
        tilt_deg = np.degrees(np.linalg.norm(self.pendulum_angle))
        print(f"Balance time: {self.balance_time:.2f}s")
        print(f"Pendulum tilt: {tilt_deg:.1f}°")
        print(f"Pendulum angles: [{np.degrees(self.pendulum_angle[0]):.1f}°, {np.degrees(self.pendulum_angle[1]):.1f}°]")
        print(f"Angular vel: {self.pendulum_angular_vel}")
        print(f"EE position: {self.ee_position}")
        print(f"Max torque: {np.max(self.joint_torques):.2f} Nm")


class DQNetwork(nn.Module):
    """Deep Q-Network for pendulum balancing"""
    
    def __init__(self, state_size=24, action_size=6, hidden_size=256):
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
    
    def __init__(self, capacity=100000):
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


class DQNBalancingAgent:
    """DQN Agent for pendulum balancing"""
    
    def __init__(self, state_size=24, action_size=6):
        self.state_size = state_size
        self.action_size = action_size
        
        # Hyperparameters
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.9995
        self.learning_rate = 0.0001
        self.batch_size = 64
        
        # Networks
        self.policy_net = DQNetwork(state_size, action_size, hidden_size=256)
        self.target_net = DQNetwork(state_size, action_size, hidden_size=256)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)
        self.criterion = nn.SmoothL1Loss()
        
        # Replay buffer
        self.memory = ReplayBuffer(capacity=100000)
    
    def get_action(self, state, training=True):
        """Epsilon-greedy action selection"""
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.policy_net(state_tensor)
            return int(q_values.argmax().item())
    
    def train_step(self):
        """Train on batch"""
        if len(self.memory) < self.batch_size:
            return None
        
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)
        
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + (1 - dones) * self.gamma * next_q
        
        loss = self.criterion(current_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        return loss.item()
    
    def update_target_network(self):
        """Copy policy to target network"""
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def decay_epsilon(self):
        """Decay exploration"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_balancing(n_episodes=2000, eval_interval=50):
    """Train robot to balance pendulum"""
    env = RobotArmPendulum()
    agent = DQNBalancingAgent(state_size=24, action_size=6)
    
    episode_rewards = []
    episode_balance_times = []
    
    print("\n" + "=" * 70)
    print("🤖⚖️  ROBOT ARM BALANCING INVERTED PENDULUM")
    print("=" * 70)
    print("Task: Balance short fat stick while drifting slowly in one direction")
    print("Sensors: Encoders (6) + Torque (6) - NO IMU!")
    print("Challenge: Infer tilt ONLY from wrist torque changes!")
    print(f"Stick: 15cm, 500g (short & stable)")
    print(f"Training for {n_episodes} episodes\n")
    
    best_balance_time = 0
    
    for episode in range(n_episodes):
        state = env.reset()
        total_reward = 0
        done = False
        losses = []
        
        while not done:
            action = agent.get_action(state, training=True)
            next_state, reward, done, info = env.step(action)
            
            agent.memory.push(state, action, reward, next_state, done)
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)
            
            state = next_state
            total_reward += reward
        
        if episode % 10 == 0:
            agent.update_target_network()
        
        agent.decay_epsilon()
        
        episode_rewards.append(total_reward)
        balance_time = info.get('balance_time', 0)
        episode_balance_times.append(balance_time)
        
        if balance_time > best_balance_time:
            best_balance_time = balance_time
        
        # Evaluation
        if (episode + 1) % eval_interval == 0:
            avg_reward = np.mean(episode_rewards[-eval_interval:])
            avg_balance = np.mean(episode_balance_times[-eval_interval:])
            avg_loss = np.mean(losses) if losses else 0
            
            print(f"Episode {episode + 1}/{n_episodes}")
            print(f"  Avg Reward: {avg_reward:.2f}")
            print(f"  Avg Balance Time: {avg_balance:.2f}s")
            print(f"  Best Balance: {best_balance_time:.2f}s")
            print(f"  Epsilon: {agent.epsilon:.4f}")
            print(f"  Avg Loss: {avg_loss:.4f}")
            print()
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print(f"Best balance time: {best_balance_time:.2f} seconds")
    print("=" * 70 + "\n")
    
    return agent, episode_rewards, episode_balance_times


def test_balancing(agent, n_episodes=5):
    """Test trained balancing agent"""
    env = RobotArmPendulum()
    
    print("\n" + "=" * 70)
    print("TESTING TRAINED BALANCING AGENT")
    print("=" * 70 + "\n")
    
    balance_times = []
    
    for episode in range(n_episodes):
        state = env.reset()
        done = False
        step = 0
        
        print(f"\nTest Episode {episode + 1}/{n_episodes}")
        print("-" * 50)
        
        while not done and step < 1000:
            action = agent.get_action(state, training=False)
            state, reward, done, info = env.step(action)
            step += 1
            
            if step % 100 == 0:  # Print every 2 seconds
                env.render()
        
        balance_time = info.get('balance_time', 0)
        balance_times.append(balance_time)
        
        print(f"\n{'='*50}")
        print(f"Final balance time: {balance_time:.2f}s")
        print(f"Reason for ending: {info.get('reason', 'unknown')}")
        print(f"Final tilt: {info.get('tilt_deg', 0):.1f}°")
    
    print(f"\n{'='*70}")
    print(f"Average balance time: {np.mean(balance_times):.2f}s")
    print(f"Best: {np.max(balance_times):.2f}s")
    print("=" * 70 + "\n")


def plot_training_results(rewards, balance_times):
    """Plot training progress"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    window = 50
    smoothed_rewards = np.convolve(rewards, np.ones(window)/window, mode='valid')
    smoothed_balance = np.convolve(balance_times, np.ones(window)/window, mode='valid')
    
    # Rewards
    ax1.plot(rewards, alpha=0.3, color='blue')
    ax1.plot(range(window-1, len(rewards)), smoothed_rewards,
             color='darkblue', linewidth=2)
    ax1.set_ylabel('Total Reward')
    ax1.set_title('Inverted Pendulum Balancing - Training Progress', fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Balance times
    ax2.plot(balance_times, alpha=0.3, color='green')
    ax2.plot(range(window-1, len(balance_times)), smoothed_balance,
             color='darkgreen', linewidth=2)
    ax2.axhline(y=5, color='orange', linestyle='--', label='5 second goal', linewidth=2)
    ax2.axhline(y=10, color='red', linestyle='--', label='10 second goal', linewidth=2)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Balance Time (seconds)')
    ax2.set_title('Balance Duration Over Training', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('pendulum_balancing_training.png', dpi=300, bbox_inches='tight')
    print("📊 Training plot saved as 'pendulum_balancing_training.png'\n")
    plt.show()


if __name__ == "__main__":
    print("\n🤖⚖️  INVERTED PENDULUM BALANCING WITH ROBOT ARM ⚖️🤖\n")
    print("Robot learns to balance a SHORT FAT STICK using ONLY internal sensors:")
    print("  - Joint encoders (position, velocity, acceleration)")
    print("  - Torque sensors (force feedback at wrist reveals tilt!)")
    print("  - NO IMU! Must infer tilt from torque changes")
    print("\nChallenge: Balance while drifting slowly in one direction\n")
    print("Stick: 15cm long, 500g (short = stable but need subtle control)\n")
    print("Key insight: Wrist torque spikes when stick tilts!\n")
    
    # Train
    agent, rewards, balance_times = train_balancing(n_episodes=2000, eval_interval=50)
    
    # Plot
    plot_training_results(rewards, balance_times)
    
    # Test
    test_balancing(agent, n_episodes=5)
    
    # Save
    torch.save(agent.policy_net.state_dict(), 'pendulum_balancing.pth')
    print("Model saved to 'pendulum_balancing.pth'")
