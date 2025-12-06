# BipedalWalker Reinforcement Learning Project

**Date:** December 6, 2025  
**Environment:** Gymnasium BipedalWalker-v3  
**Algorithms Implemented:** PPO, SAC, TD3

---

## Executive Summary

This project successfully implemented and trained three state-of-the-art reinforcement learning algorithms on the BipedalWalker-v3 environment from OpenAI Gymnasium. The goal was to teach a 2D bipedal robot to walk forward efficiently without falling.

**Key Results:**
- All three algorithms learned successful walking policies
- TD3 achieved the best performance with a mean reward of 308.90
- Extended training (500k timesteps) was crucial for optimal performance
- TD3 showed the most dramatic improvement: 2100% gain from 100k to 500k timesteps

---

## 1. Environment Overview

### BipedalWalker-v3 Description

The BipedalWalker-v3 is a Box2D-based physics simulation environment where an agent must learn to control a bipedal robot to walk forward across flat terrain.

**Observation Space (24 dimensions):**
- Hull angle and angular velocity
- Horizontal and vertical velocity
- Hip joint angles and speeds (both legs)
- Knee joint angles and speeds (both legs)
- Ground contact flags (both legs)
- 10 LIDAR rangefinder measurements

**Action Space (4 dimensions):**
- Continuous values in range [-1, 1] for:
  - Hip joint 1 torque
  - Knee joint 1 torque
  - Hip joint 2 torque
  - Knee joint 2 torque

**Reward Structure:**
- Moving forward increases reward
- Falling down (hull touching ground) gives -100 penalty and terminates episode
- Applying motor torque incurs small penalty
- Maximum episode length: 1600 steps

**Challenge:**
The environment requires precise coordination of multiple joints while maintaining balance, making it an excellent testbed for continuous control algorithms.

---

## 2. Methodology

### Baseline Approaches

#### Random Policy
- Actions sampled randomly from action space
- Mean reward: ~-100
- Episode length: ~400 steps
- Purpose: Establish performance baseline

#### Heuristic PD Controller
- Simple rule-based policy using proportional-derivative control
- Formula: `balance_correction = -hull_angle * 2.0 - hull_velocity * 0.5`
- Applies opposite hip torques to create alternating leg pattern
- Constant knee torques to prevent leg collapse
- Limited performance due to lack of adaptation

### Reinforcement Learning Algorithms

#### 1. PPO (Proximal Policy Optimization)
**Algorithm Type:** On-policy policy gradient method

**Key Features:**
- Clipped surrogate objective for stable policy updates
- Generalized Advantage Estimation (GAE)
- Multiple epochs of mini-batch updates

**Hyperparameters Used:**
- Learning rate: 3e-4
- Steps per rollout: 2048
- Batch size: 64
- Number of epochs: 10
- Discount factor (γ): 0.99
- GAE lambda: 0.95
- Clip range: 0.2

**Advantages:**
- Very stable training
- Works reliably out-of-the-box
- Good for learning from scratch

**Limitations:**
- Less sample efficient than off-policy methods
- Can plateau earlier in training

---

#### 2. SAC (Soft Actor-Critic)
**Algorithm Type:** Off-policy maximum entropy RL

**Key Features:**
- Twin Q-networks for value estimation
- Automatic entropy temperature tuning
- Replay buffer for sample reuse
- Stochastic policy with entropy bonus

**Hyperparameters Used:**
- Learning rate: 3e-4
- Replay buffer size: 300,000
- Batch size: 256
- Discount factor (γ): 0.99
- Polyak averaging coefficient (τ): 0.005
- Learning starts: 10,000 steps
- Entropy coefficient: Auto-tuned

**Advantages:**
- Highly sample efficient
- Robust exploration through entropy maximization
- Stable off-policy learning

**Limitations:**
- More complex than PPO
- Requires careful tuning of buffer size

---

#### 3. TD3 (Twin Delayed Deep Deterministic Policy Gradient)
**Algorithm Type:** Off-policy deterministic actor-critic

**Key Features:**
- Twin Q-networks to reduce overestimation bias
- Delayed policy updates (every 2 critic updates)
- Target policy smoothing with noise
- Deterministic policy

**Hyperparameters Used:**
- Learning rate: 1e-3
- Replay buffer size: 200,000
- Batch size: 100
- Discount factor (γ): 0.98
- Polyak averaging coefficient (τ): 0.005
- Policy delay: 2
- Target noise: 0.2
- Noise clip: 0.5
- Learning starts: 10,000 steps

**Advantages:**
- Excellent performance on continuous control
- Deterministic policy for smooth actions
- Addresses overestimation in actor-critic methods

**Limitations:**
- Slower to learn initially
- Requires more training steps to converge

---

## 3. Training Infrastructure

### Environment Normalization
All algorithms used VecNormalize wrapper to:
- Normalize observations to zero mean, unit variance
- Normalize rewards during training (clipped to ±10)
- Ensure stable gradient updates

### Callbacks and Monitoring

**Evaluation Callback:**
- Evaluated every 10,000 steps
- 5 evaluation episodes per checkpoint
- Deterministic policy during evaluation
- Automatically saved best performing model

**Checkpoint Callback:**
- Saved model every 50,000 steps
- Enables recovery from training interruptions
- Allows analysis of learning progression

**Tensorboard Logging:**
- Real-time tracking of:
  - Episode rewards
  - Episode lengths
  - Policy loss
  - Value loss
  - Entropy (for PPO, SAC)
  - Learning rates

### Training Configuration
- **Hardware:** CPU-only training
- **Framework:** Stable-Baselines3 v2.x
- **Environment:** Gymnasium v0.29+
- **Python:** 3.14

---

## 4. Experimental Results

### Training Comparison: 100k vs 500k Timesteps

#### Performance at 100k Timesteps (~10-15 minutes)

| Algorithm | Mean Reward | Std Dev | Episode Length | Status |
|-----------|-------------|---------|----------------|--------|
| PPO | 166.28 | ±120.07 | 1340 steps | Good early learning |
| SAC | 120.12 | ±70.45 | 1600 steps | Steady progress |
| TD3 | -15.45 | ±10.87 | 1600 steps | Still learning |
| Random | ~-100 | - | ~400 steps | Baseline |

**Observations at 100k:**
- PPO showed fastest initial learning
- SAC demonstrated consistent improvement
- TD3 struggled initially (still exploring)
- All policies better than random baseline

---

#### Final Performance at 500k Timesteps (~45-60 minutes)

| Algorithm | Mean Reward | Std Dev | Episode Length | Performance |
|-----------|-------------|---------|----------------|-------------|
| **TD3** 🥇 | **308.90** | ±1.51 | 745 steps | Winner - highest reward, very consistent |
| **SAC** 🥈 | **305.79** | ±1.17 | 920 steps | Runner-up - excellent stability |
| **PPO** 🥉 | **254.74** | ±13.51 | 1593 steps | Good - longest episodes |
| Random | ~-100 | - | ~400 steps | Baseline |

**Observations at 500k:**
- TD3 emerged as clear winner with highest reward
- SAC achieved lowest variance (most consistent)
- PPO reached plateau around 200k-300k timesteps
- All three learned successful walking behaviors

---

### Improvement Analysis

| Algorithm | 100k Reward | 500k Reward | Absolute Gain | Percentage Gain |
|-----------|-------------|-------------|---------------|-----------------|
| **TD3** | -15.45 | **308.90** | **+324.35** | **+2100%** |
| **SAC** | 120.12 | **305.79** | **+185.67** | **+155%** |
| **PPO** | 166.28 | **254.74** | **+88.46** | **+53%** |

**Key Insights:**

1. **TD3 Requires Extended Training:**
   - Struggled initially at 100k (negative reward)
   - Massive improvement with more experience
   - Best final performance among all algorithms
   - Low variance indicates robust policy

2. **SAC Shows Strong Consistent Improvement:**
   - Good early performance (120 at 100k)
   - Continued steady improvement to 305
   - Lowest variance at 500k (±1.17)
   - Excellent sample efficiency

3. **PPO Has Diminishing Returns:**
   - Best at 100k timesteps (166 reward)
   - Modest improvement to 254 at 500k
   - Suggests early plateau effect
   - Still achieves longest episodes

4. **Training Duration Matters:**
   - 100k timesteps insufficient for TD3
   - 500k timesteps recommended for optimal results
   - Off-policy methods (SAC, TD3) benefit more from extended training
   - Trade-off between training time and performance

---

## 5. Algorithm Comparison

### Strengths and Weaknesses

#### PPO
**Strengths:**
- ✅ Fastest initial learning
- ✅ Most stable training process
- ✅ Simple to implement and tune
- ✅ Works well out-of-the-box
- ✅ Achieves longest episodes

**Weaknesses:**
- ❌ Plateaus earlier than off-policy methods
- ❌ Less sample efficient
- ❌ Lower final performance
- ❌ Higher variance in results

**Best Use Case:** Quick prototyping, stable training required, limited computational budget

---

#### SAC
**Strengths:**
- ✅ Excellent sample efficiency
- ✅ Lowest variance (most consistent)
- ✅ Strong early and late performance
- ✅ Automatic entropy tuning
- ✅ Robust exploration strategy

**Weaknesses:**
- ❌ Slightly lower final reward than TD3
- ❌ More complex implementation
- ❌ Larger model size (3.1 MB)
- ❌ Requires more memory (replay buffer)

**Best Use Case:** When sample efficiency matters, consistent performance needed, computational resources available

---

#### TD3
**Strengths:**
- ✅ Highest final reward (308.90)
- ✅ Very low variance (±1.51)
- ✅ Smooth deterministic policy
- ✅ Excellent long-term performance

**Weaknesses:**
- ❌ Slowest to learn initially
- ❌ Poor performance at 100k timesteps
- ❌ Largest model size (6.1 MB)
- ❌ Requires extended training

**Best Use Case:** When maximum performance is critical, sufficient training time available, deterministic policy desired

---

## 6. Qualitative Analysis

### Learned Behaviors

#### TD3 Policy
- Smooth, coordinated leg movements
- Efficient forward propulsion
- Minimal unnecessary actions
- Quick episodes (745 steps average)
- Appears to have learned optimal gait

#### SAC Policy
- Slightly more exploratory movements
- Good balance maintenance
- Medium episode length (920 steps)
- Stable walking pattern
- Consistent performance across trials

#### PPO Policy
- Longer, more cautious episodes (1593 steps)
- Conservative strategy
- Good balance but less efficient forward movement
- Higher variability in behavior
- Appears to prioritize not falling over speed

### Common Learning Patterns

All algorithms learned to:
1. Maintain hull angle near zero (balance)
2. Coordinate hip and knee joints
3. Alternate leg movements
4. Generate forward momentum
5. Avoid hull-ground contact

---

## 7. Technical Implementation Details

### Project Structure

```
walker/
├── walker_demo.py                  # Random action baseline
├── walker_simple_policy.py         # Heuristic PD controller
├── train_ppo.py                    # PPO training script
├── train_sac.py                    # SAC training script
├── train_td3.py                    # TD3 training script
├── compare_algorithms.py           # Model comparison tool
├── README.md                       # Project documentation
├── TRAINING_GUIDE.md              # Detailed training instructions
├── models/                         # Trained model checkpoints
│   ├── ppo/
│   │   ├── best/                  # Best performing model
│   │   ├── checkpoints/           # Training checkpoints
│   │   ├── ppo_walker_final.zip   # Final model
│   │   └── vec_normalize.pkl      # Normalization stats
│   ├── sac/
│   └── td3/
└── logs/                           # Tensorboard logs
    ├── ppo/tensorboard/
    ├── sac/tensorboard/
    └── td3/tensorboard/
```

### Dependencies

```
gymnasium[box2d]>=0.29.0
stable-baselines3>=2.0.0
numpy>=1.24.0
pygame>=2.0.0
matplotlib>=3.5.0
tensorboard>=2.11.0
tqdm>=4.65.0
rich>=13.0.0
```

### Training Scripts Usage

**Training:**
```bash
python train_ppo.py --mode train --timesteps 500000
python train_sac.py --mode train --timesteps 500000
python train_td3.py --mode train --timesteps 500000
```

**Testing:**
```bash
python train_ppo.py --mode test
python train_sac.py --mode test
python train_td3.py --mode test
```

**Comparison:**
```bash
python compare_algorithms.py --mode compare
```

**Tensorboard Monitoring:**
```bash
tensorboard --logdir logs
# Navigate to http://localhost:6006
```

---

## 8. Conclusions

### Summary of Findings

1. **All three algorithms successfully learned walking policies**, demonstrating the effectiveness of modern deep RL methods on continuous control tasks.

2. **TD3 achieved the best final performance** (308.90 mean reward) but required extensive training (500k timesteps).

3. **SAC offered the best balance** of sample efficiency, consistency, and final performance.

4. **PPO provided the fastest initial learning** but plateaued earlier than off-policy methods.

5. **Extended training is crucial** - performance at 100k timesteps does not predict final rankings.

6. **Variance decreased with training** - all algorithms became more consistent at 500k timesteps.

### Recommendations

**For Quick Experiments (100k-200k timesteps):**
- Use **PPO** - fastest learning, most stable

**For Best Final Performance:**
- Use **TD3** - highest reward, train for 500k+ timesteps

**For Balanced Approach:**
- Use **SAC** - excellent sample efficiency and consistency

**General Best Practices:**
- Use observation and reward normalization
- Implement evaluation callbacks for monitoring
- Save checkpoints regularly
- Train for at least 500k timesteps for optimal results
- Use Tensorboard for real-time monitoring

### Future Work

1. **Hyperparameter Optimization:**
   - Systematic grid search or Bayesian optimization
   - Test different network architectures
   - Tune learning rates and batch sizes

2. **Extended Training:**
   - Train to 1-2 million timesteps
   - Analyze convergence behavior
   - Determine optimal training duration

3. **Harder Environments:**
   - BipedalWalkerHardcore-v3 with obstacles
   - Test transfer learning
   - Compare robustness of policies

4. **Ensemble Methods:**
   - Combine predictions from multiple algorithms
   - Voting or weighted averaging
   - Analyze performance improvements

5. **Architecture Experiments:**
   - Test different policy network sizes
   - Add LSTM for temporal dependencies
   - Compare recurrent vs feedforward policies

6. **Real-World Transfer:**
   - Domain randomization
   - Sim-to-real techniques
   - Physical robot implementation

---

## 9. References

### Papers

1. **PPO:** Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal Policy Optimization Algorithms. *arXiv preprint arXiv:1707.06347*.

2. **SAC:** Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018). Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor. *arXiv preprint arXiv:1801.01290*.

3. **TD3:** Fujimoto, S., Van Hoof, H., & Meger, D. (2018). Addressing Function Approximation Error in Actor-Critic Methods. *arXiv preprint arXiv:1802.09477*.

### Libraries and Documentation

- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [BipedalWalker-v3 Environment](https://gymnasium.farama.org/environments/box2d/bipedal_walker/)
- [Stable-Baselines3 Documentation](https://stable-baselines3.readthedocs.io/)
- [OpenAI Spinning Up in Deep RL](https://spinningup.openai.com/)

### Tools Used

- **Python 3.14**
- **Stable-Baselines3** - RL algorithm implementations
- **Gymnasium** - Environment interface
- **Box2D** - Physics simulation
- **Tensorboard** - Training visualization
- **Matplotlib** - Result plotting
- **NumPy** - Numerical computations

---

## Appendix A: Training Logs Summary

### PPO Training (500k timesteps)
- Start time: 2:08 AM
- End time: 2:57 AM
- Duration: ~49 minutes
- Final FPS: 2,045 steps/second
- Best evaluation reward: 166.28 (at 100k)
- Final reward: 254.74

### SAC Training (500k timesteps)
- Start time: 2:09 AM
- End time: 3:01 AM
- Duration: ~52 minutes
- Final FPS: ~300 steps/second (slower due to gradient updates)
- Best evaluation reward: 305.79
- Final reward: 305.79

### TD3 Training (500k timesteps)
- Start time: 2:10 AM
- End time: 3:04 AM
- Duration: ~54 minutes
- Final FPS: ~250 steps/second
- Best evaluation reward: 308.90
- Final reward: 308.90

---

## Appendix B: Model Specifications

### File Sizes
- PPO: 173 KB
- SAC: 3.1 MB
- TD3: 6.1 MB

### Network Architectures
All algorithms used MlpPolicy with default architecture:
- Policy network: [64, 64] hidden layers with ReLU activation
- Value network: [64, 64] hidden layers with ReLU activation
- Actor network (SAC/TD3): [256, 256] hidden layers

---

**Project Completed:** December 6, 2025  
**Total Training Time:** ~2.5 hours  
**Total Timesteps Trained:** 1.5 million (500k × 3 algorithms)
