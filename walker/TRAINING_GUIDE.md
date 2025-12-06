# RL Training Guide for BipedalWalker

## Available Training Scripts

### 1. PPO (Proximal Policy Optimization)
**Type:** On-policy  
**Best for:** Stability, ease of use  
**Characteristics:**
- Stable training with clipped objective
- Good sample efficiency for on-policy
- Works well out-of-the-box

**Usage:**
```bash
# Train PPO (default 1M timesteps)
python train_ppo.py --mode train --timesteps 1000000

# Test trained model
python train_ppo.py --mode test

# Quick training (100k timesteps, ~10-15 min)
python train_ppo.py --mode train --timesteps 100000
```

### 2. SAC (Soft Actor-Critic)
**Type:** Off-policy  
**Best for:** Sample efficiency, maximum entropy exploration  
**Characteristics:**
- Very sample efficient
- Automatic temperature tuning
- Stochastic policy with entropy bonus

**Usage:**
```bash
# Train SAC
python train_sac.py --mode train --timesteps 1000000

# Test trained model
python train_sac.py --mode test

# Quick training
python train_sac.py --mode train --timesteps 100000
```

### 3. TD3 (Twin Delayed DDPG)
**Type:** Off-policy  
**Best for:** Deterministic policies, smooth control  
**Characteristics:**
- Twin Q-networks reduce overestimation
- Delayed policy updates
- Deterministic policy

**Usage:**
```bash
# Train TD3
python train_td3.py --mode train --timesteps 1000000

# Test trained model
python train_td3.py --mode test

# Quick training
python train_td3.py --mode train --timesteps 100000
```

## Training Features

All training scripts include:
- **Observation/Reward Normalization**: Using VecNormalize for stable training
- **Evaluation Callbacks**: Periodic evaluation every 10k steps
- **Checkpointing**: Save models every 50k steps
- **Tensorboard Logging**: Track training metrics in real-time
- **Best Model Saving**: Automatically saves the best performing model

## Monitoring Training

### Using Tensorboard
```bash
# In a separate terminal, run:
tensorboard --logdir logs

# Open browser to: http://localhost:6006
```

You'll see:
- Episode rewards over time
- Learning curves
- Loss values
- Policy statistics

## Comparing Algorithms

After training multiple algorithms:

```bash
# Compare all trained models
python compare_algorithms.py --mode compare

# Show tensorboard info
python compare_algorithms.py --mode tensorboard
```

This will:
- Test each model for 10 episodes
- Calculate mean rewards and std deviation
- Generate comparison plots
- Identify the best performing algorithm

## Expected Performance

With 1M timesteps of training:
- **PPO**: Reward ~250-300, stable walker
- **SAC**: Reward ~280-320, smooth walking
- **TD3**: Reward ~260-310, efficient walking

Random agent typically gets -50 to -150.

## Training Time Estimates

On a modern CPU:
- **100k timesteps**: ~10-15 minutes
- **500k timesteps**: ~45-60 minutes  
- **1M timesteps**: ~1.5-2 hours

GPU acceleration available but not necessary for BipedalWalker.

## Recommended Workflow

1. **Quick test** (100k timesteps) to verify setup:
   ```bash
   python train_ppo.py --mode train --timesteps 100000
   python train_ppo.py --mode test
   ```

2. **Full training** on all algorithms:
   ```bash
   python train_ppo.py --mode train --timesteps 1000000 &
   python train_sac.py --mode train --timesteps 1000000 &
   python train_td3.py --mode train --timesteps 1000000 &
   ```

3. **Monitor** with tensorboard in parallel:
   ```bash
   tensorboard --logdir logs
   ```

4. **Compare** results:
   ```bash
   python compare_algorithms.py
   ```

## Troubleshooting

**Training is unstable:**
- Reduce learning rate
- Increase batch size
- Check normalization is enabled

**Reward not improving:**
- Train longer (try 2M timesteps)
- Adjust hyperparameters
- Check tensorboard for learning curves

**Agent falls immediately:**
- Model needs more training
- Try loading best checkpoint instead of final model
- Use deterministic=True during testing

## Advanced: Hyperparameter Tuning

Key parameters to adjust:

**PPO:**
- `learning_rate`: 1e-4 to 5e-4
- `n_steps`: 1024 to 4096
- `batch_size`: 32 to 128

**SAC:**
- `learning_rate`: 1e-4 to 1e-3
- `batch_size`: 128 to 512
- `buffer_size`: 100k to 1M

**TD3:**
- `learning_rate`: 5e-4 to 2e-3
- `batch_size`: 64 to 256
- `policy_delay`: 2 to 4
