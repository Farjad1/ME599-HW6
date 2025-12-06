# Bipedal Walker - Gymnasium

This project demonstrates the BipedalWalker-v3 environment from the Gymnasium package with implementations of three state-of-the-art reinforcement learning algorithms: PPO, SAC, and TD3.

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

### Demo Scripts
- **`walker_demo.py`** - Random action baseline with environment info
- **`walker_simple_policy.py`** - Heuristic policy using PD control

### Training Scripts
- **`train_ppo.py`** - Train PPO (Proximal Policy Optimization) agent
- **`train_sac.py`** - Train SAC (Soft Actor-Critic) agent
- **`train_td3.py`** - Train TD3 (Twin Delayed DDPG) agent

### Utilities
- **`compare_algorithms.py`** - Compare and evaluate trained models
- **`TRAINING_GUIDE.md`** - Detailed training instructions and tips

## Quick Start

### 1. Demo the Environment
```bash
python walker_demo.py              # Random actions
python walker_simple_policy.py     # Heuristic policy
```

### 2. Train RL Agents
```bash
# Train for 100k timesteps (~10-15 min each)
python train_ppo.py --mode train --timesteps 100000
python train_sac.py --mode train --timesteps 100000
python train_td3.py --mode train --timesteps 100000

# For better performance, train longer
python train_ppo.py --mode train --timesteps 500000
python train_sac.py --mode train --timesteps 500000
python train_td3.py --mode train --timesteps 500000
```

### 3. Test Trained Agents
```bash
python train_ppo.py --mode test
python train_sac.py --mode test
python train_td3.py --mode test
```

### 4. Compare Results
```bash
python compare_algorithms.py --mode compare
```

## Training Results

### Final Performance (500k timesteps)

| Algorithm | Mean Reward | Std Dev | Episode Length | Performance |
|-----------|-------------|---------|----------------|-------------|
| **TD3** 🥇 | **308.90** | ±1.51 | 745 steps | Highest reward, very consistent |
| **SAC** 🥈 | **305.79** | ±1.17 | 920 steps | Excellent stability |
| **PPO** 🥉 | **254.74** | ±13.51 | 1593 steps | Good, longer episodes |
| Random | ~-100 | - | ~400 steps | Baseline |

### Improvement with Extended Training

Comparison of 100k vs 500k timesteps shows dramatic improvement:

| Algorithm | 100k Reward | 500k Reward | Improvement | % Gain |
|-----------|-------------|-------------|-------------|--------|
| **TD3** | -15.45 | **308.90** | +324.35 | **+2100%** |
| **SAC** | 120.12 | **305.79** | +185.67 | **+155%** |
| **PPO** | 166.28 | **254.74** | +88.46 | **+53%** |

### Key Findings
- **TD3** showed the most dramatic improvement - from negative to highest reward
- **SAC** maintained good early performance and continued improving steadily
- **PPO** learned quickly but plateaued, suggesting diminishing returns beyond 100k
- **Extended training (500k)** is crucial for TD3 and SAC to reach peak performance
- All three algorithms learned successful walking policies (positive rewards!)
- TD3 achieved the best final performance with very low variance (±1.51)

## Features

✅ **Three RL Algorithms**: PPO, SAC, TD3 implementations  
✅ **Observation/Reward Normalization**: For stable training  
✅ **Automatic Checkpointing**: Models saved every 50k steps  
✅ **Best Model Tracking**: Best performing model auto-saved  
✅ **Tensorboard Logging**: Real-time training visualization  
✅ **Evaluation Callbacks**: Periodic performance assessment  
✅ **Comparison Tools**: Easy model comparison and plotting  

## Monitoring Training

```bash
# Launch tensorboard (in separate terminal)
tensorboard --logdir logs

# Open browser to http://localhost:6006
```

View:
- Episode rewards over time
- Learning curves
- Loss values
- Policy statistics

## Project Structure

```
walker/
├── walker_demo.py              # Random action demo
├── walker_simple_policy.py     # Heuristic policy
├── train_ppo.py               # PPO training script
├── train_sac.py               # SAC training script
├── train_td3.py               # TD3 training script
├── compare_algorithms.py      # Model comparison
├── README.md                  # This file
├── TRAINING_GUIDE.md         # Detailed training guide
├── models/                   # Trained models
│   ├── ppo/
│   ├── sac/
│   └── td3/
└── logs/                     # Tensorboard logs
    ├── ppo/
    ├── sac/
    └── td3/
```

## Requirements

- Python 3.14+
- gymnasium[box2d]
- stable-baselines3
- numpy
- pygame
- matplotlib
- tensorboard

All dependencies are installed in the virtual environment.

## References

- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [BipedalWalker Environment](https://gymnasium.farama.org/environments/box2d/bipedal_walker/)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- [PPO Paper](https://arxiv.org/abs/1707.06347)
- [SAC Paper](https://arxiv.org/abs/1801.01290)
- [TD3 Paper](https://arxiv.org/abs/1802.09477)
