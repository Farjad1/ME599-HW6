# Bipedal Walker - Gymnasium

This project demonstrates the BipedalWalker-v3 environment from the Gymnasium package.

## Environment Overview

The BipedalWalker-v3 is a Box2D-based environment where the goal is to teach a 2D bipedal robot to walk forward as fast as possible without falling.

### Observation Space
- **Type**: Box(24,) - 24 continuous values
- **Components**:
  - Hull angle and angular velocity
  - Horizontal and vertical velocity
  - Joint angles and speeds for both legs (hip and knee)
  - Ground contact flags for both legs
  - 10 LIDAR rangefinder measurements

### Action Space
- **Type**: Box(4,) - 4 continuous values in range [-1, 1]
- **Components**:
  - Torque for hip joint (leg 1)
  - Torque for knee joint (leg 1)
  - Torque for hip joint (leg 2)
  - Torque for knee joint (leg 2)

### Rewards
- Moving forward increases reward
- Falling down (hull touching ground) gives -100 and ends episode
- Motor torque costs a small penalty
- Episode can also end when walker reaches far right

## Files

### `walker_demo.py`
Demonstrates the environment with random actions and displays environment information.

**Usage**:
```bash
python walker_demo.py
```

### `walker_simple_policy.py`
Implements a simple heuristic policy that attempts to keep the walker balanced and moving forward.

**Usage**:
```bash
python walker_simple_policy.py
```

## Getting Started

1. The virtual environment has already been set up
2. Required packages are installed:
   - gymnasium[box2d]
   - numpy
   - pygame

3. Run the demos:
   ```bash
   python walker_demo.py
   python walker_simple_policy.py
   ```

## Next Steps

To improve the walker's performance, you could:

1. **Implement Reinforcement Learning**:
   - Use algorithms like PPO, SAC, or TD3
   - Libraries: Stable-Baselines3, Ray RLlib

2. **Improve the Heuristic Policy**:
   - Add state machine for walking gait
   - Use LIDAR data to avoid obstacles
   - Implement better balance control

3. **Try the Hardcore Version**:
   - `BipedalWalkerHardcore-v3` includes obstacles and uneven terrain

4. **Data Collection and Analysis**:
   - Record trajectories
   - Analyze what makes a successful episode
   - Visualize learning curves

## References

- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [BipedalWalker Environment](https://gymnasium.farama.org/environments/box2d/bipedal_walker/)
