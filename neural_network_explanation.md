# Neural Network Explanation for Reinforcement Learning

## What is a Neural Network?

A neural network is like a brain made of math that learns patterns from data.

### Structure (using CartPole DQN as example):

```
INPUT LAYER (4 neurons)          HIDDEN LAYERS               OUTPUT LAYER (2 neurons)
┌─────────────────┐             ┌──────────────┐             ┌─────────────┐
│ Cart Position   │─────┐       │              │             │ Q(left)     │
│ Cart Velocity   │─────┼──────▶│ 128 neurons  │─────┐       │             │
│ Pole Angle      │─────┼──────▶│   (ReLU)     │─────┼──────▶│ Q(right)    │
│ Pole Velocity   │─────┘       │              │     │       │             │
└─────────────────┘             └──────────────┘     │       └─────────────┘
                                                      │
                                ┌──────────────┐     │
                                │              │     │
                                │ 128 neurons  │─────┘
                                │   (ReLU)     │
                                │              │
                                └──────────────┘
```

## How It Works:

### 1. **Input Layer** 
   - Takes the current state (what the agent sees)
   - CartPole: 4 numbers (cart position, velocity, pole angle, angular velocity)

### 2. **Hidden Layers** (the "brain")
   - Multiple layers of neurons that process information
   - Each neuron does: `output = ReLU(weighted_sum_of_inputs + bias)`
   - ReLU = Rectified Linear Unit (keeps positive values, zeros out negatives)
   - Learns complex patterns through training

### 3. **Output Layer**
   - Produces Q-values for each action
   - Q-value = Expected total future reward if you take that action
   - Agent picks action with highest Q-value

## Key Concepts:

### **Weights and Biases**
- **Weights**: Numbers that determine how important each input is
- **Biases**: Adjustment values added to each neuron
- These are what the network **learns** during training

### **Forward Pass**
```python
state = [0.1, -0.5, 0.2, 0.3]  # Current observation

# Layer 1
hidden1 = ReLU(weights1 @ state + bias1)  # 128 numbers

# Layer 2  
hidden2 = ReLU(weights2 @ hidden1 + bias2)  # 128 numbers

# Output
q_values = weights3 @ hidden2 + bias3  # 2 numbers [Q_left, Q_right]
```

### **Training (Backpropagation)**
1. Network makes a prediction
2. Calculate how wrong it was (loss)
3. Adjust weights to reduce the error
4. Repeat thousands of times

## DQN Specific Features:

### **Experience Replay Buffer**
- Stores past experiences: (state, action, reward, next_state)
- Trains on random batches instead of sequential experiences
- Breaks correlations, improves learning stability

### **Target Network**
- Second copy of the network
- Provides stable targets during training
- Updated less frequently than main network
- Prevents unstable learning

### **Epsilon-Greedy Exploration**
- **Explore**: Try random actions (when epsilon is high)
- **Exploit**: Use best known action (when epsilon is low)
- Epsilon decays over time: explore early, exploit later

## Training Process:

```
1. Observe state
2. Choose action (epsilon-greedy)
3. Execute action, get reward and next state
4. Store in replay buffer
5. Sample random batch from buffer
6. Calculate target: reward + γ * max(Q(next_state))
7. Update network weights to match target
8. Repeat until learned!
```

## Why Neural Networks?

### **Tabular Q-Learning** (lookup table)
- ❌ Can't handle continuous states
- ❌ Requires discretization (loses precision)
- ❌ Doesn't scale to complex environments

### **Deep Q-Network** (neural network)
- ✅ Handles continuous states naturally
- ✅ Learns complex patterns
- ✅ Can generalize to unseen states
- ✅ Scales to images, complex inputs

## The Math (simplified):

**Q-Learning Update Rule:**
```
Q(s, a) ← Q(s, a) + α * [r + γ * max Q(s', a') - Q(s, a)]
                         └──────────────┬──────────────┘
                              TD Error (what to learn)
```

Where:
- `s` = current state
- `a` = action taken
- `r` = reward received
- `s'` = next state
- `α` = learning rate
- `γ` = discount factor (how much to value future rewards)

**Neural Network Loss:**
```
Loss = MSE(predicted Q-value, target Q-value)
     = (Q(s,a) - [r + γ * max Q(s',a')])²
```

## To run the neural network example:

```bash
python cartpole_dqn.py
```

This will:
1. Train a neural network for 500 episodes
2. Show training progress with loss and rewards
3. Save training plots
4. Test the trained agent with visualization

The network learns from scratch to balance the pole perfectly!
