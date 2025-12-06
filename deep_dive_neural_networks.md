# Deep Dive: Neural Networks and Deep Q-Learning

## PART 1: How Neural Networks Actually Learn

### The Neuron - Building Block of Intelligence

A single neuron performs this computation:

```python
output = activation(w1*x1 + w2*x2 + ... + wn*xn + bias)
```

**In detail:**
- `x1, x2, ..., xn` = inputs (previous layer's outputs)
- `w1, w2, ..., wn` = weights (importance of each input)
- `bias` = threshold adjustment
- `activation` = non-linear function (e.g., ReLU, sigmoid, tanh)

**Example with real numbers:**
```python
# Input: cart position=0.5, velocity=-0.2, angle=0.1, angular_vel=0.3
inputs = [0.5, -0.2, 0.1, 0.3]
weights = [0.8, -0.3, 1.2, 0.5]
bias = 0.1

# Weighted sum
weighted_sum = (0.5 * 0.8) + (-0.2 * -0.3) + (0.1 * 1.2) + (0.3 * 0.5) + 0.1
             = 0.4 + 0.06 + 0.12 + 0.15 + 0.1
             = 0.83

# Apply ReLU activation
output = max(0, 0.83) = 0.83  # If negative, would be 0
```

### Why Activation Functions?

**Without activation (linear):**
```
Layer1: out1 = W1*x + b1
Layer2: out2 = W2*out1 + b2 = W2*(W1*x + b1) + b2 = (W2*W1)*x + (W2*b1 + b2)
```
Result: Just one big linear function! Can't learn complex patterns.

**With activation (non-linear):**
```
Layer1: out1 = ReLU(W1*x + b1)
Layer2: out2 = ReLU(W2*out1 + b2)
```
Result: Can learn curves, decisions, complex mappings!

**Common Activation Functions:**

1. **ReLU (Rectified Linear Unit)** - Most common
   ```python
   f(x) = max(0, x)
   # Derivative: 1 if x > 0, else 0
   ```
   - Fast to compute
   - Prevents vanishing gradients
   - But can "die" (output always 0)

2. **Sigmoid** - Output between 0 and 1
   ```python
   f(x) = 1 / (1 + e^(-x))
   # Derivative: f(x) * (1 - f(x))
   ```
   - Good for probabilities
   - Suffers from vanishing gradients

3. **Tanh** - Output between -1 and 1
   ```python
   f(x) = (e^x - e^(-x)) / (e^x + e^(-x))
   # Derivative: 1 - f(x)²
   ```
   - Zero-centered (better than sigmoid)
   - Still has vanishing gradient problem

### Matrix Operations - How Networks Compute Efficiently

Instead of computing one neuron at a time, we use matrix multiplication:

```python
# Layer with 4 inputs, 3 neurons
Input:   [x1, x2, x3, x4]                    Shape: (4,)

Weights: [[w11, w12, w13, w14],              Shape: (3, 4)
          [w21, w22, w23, w24],
          [w31, w32, w33, w34]]

Bias:    [b1, b2, b3]                        Shape: (3,)

# Matrix multiplication
Output = Weights @ Input + Bias               Shape: (3,)
       = [[w11*x1 + w12*x2 + w13*x3 + w14*x4 + b1],
          [w21*x1 + w22*x2 + w23*x3 + w24*x4 + b2],
          [w31*x1 + w32*x2 + w33*x3 + w34*x4 + b3]]
```

**For a batch of 64 samples:**
```python
Input:   (64, 4)    # 64 samples, 4 features each
Weights: (4, 128)   # 4 inputs → 128 outputs
Bias:    (128,)
Output:  (64, 128)  # 64 samples, 128 features each
```

## PART 2: Backpropagation - The Learning Algorithm

### Forward Pass (Making Predictions)

```python
# Given state [0.1, 0.2, -0.1, 0.3]

# Layer 1: (4, ) → (128,)
z1 = W1 @ state + b1           # Shape: (128,)
a1 = ReLU(z1)                   # Shape: (128,)

# Layer 2: (128,) → (128,)
z2 = W2 @ a1 + b2              # Shape: (128,)
a2 = ReLU(z2)                   # Shape: (128,)

# Output: (128,) → (2,)
z3 = W3 @ a2 + b3              # Shape: (2,)
q_values = z3                   # No activation on output
# Result: [Q_left=3.2, Q_right=2.8]
```

### Computing Loss

**Mean Squared Error (MSE):**
```python
# Predicted Q-value for action taken
predicted = Q(state, action) = 3.2

# Target Q-value (from Bellman equation)
target = reward + γ * max_a' Q(next_state, a')
       = 1.0 + 0.99 * 3.5
       = 4.465

# Loss
loss = (predicted - target)²
     = (3.2 - 4.465)²
     = (-1.265)²
     = 1.600225
```

### Backward Pass (Gradient Descent)

**Goal:** Adjust weights to minimize loss

**Chain Rule:** If `loss = f(g(h(x)))`, then:
```
∂loss/∂x = (∂loss/∂f) * (∂f/∂g) * (∂g/∂h) * (∂h/∂x)
```

**Step by step:**

1. **Compute gradient of loss w.r.t. output**
   ```python
   ∂loss/∂predicted = 2 * (predicted - target)
                    = 2 * (3.2 - 4.465)
                    = -2.53
   ```

2. **Compute gradient w.r.t. weights in output layer**
   ```python
   ∂loss/∂W3 = (∂loss/∂predicted) * a2
   ∂loss/∂b3 = (∂loss/∂predicted)
   ```

3. **Propagate gradient backwards through Layer 2**
   ```python
   ∂loss/∂a2 = (∂loss/∂z3) * W3
   ∂loss/∂z2 = ∂loss/∂a2 * ReLU'(z2)  # ReLU' = 1 if z2>0, else 0
   ∂loss/∂W2 = ∂loss/∂z2 * a1^T
   ```

4. **Propagate gradient backwards through Layer 1**
   ```python
   ∂loss/∂a1 = (∂loss/∂z2) * W2
   ∂loss/∂z1 = ∂loss/∂a1 * ReLU'(z1)
   ∂loss/∂W1 = ∂loss/∂z1 * state^T
   ```

5. **Update weights using gradient descent**
   ```python
   W1 = W1 - learning_rate * ∂loss/∂W1
   W2 = W2 - learning_rate * ∂loss/∂W2
   W3 = W3 - learning_rate * ∂loss/∂W3
   
   # With learning_rate = 0.001
   W3 = W3 - 0.001 * ∂loss/∂W3
   ```

**Intuition:** 
- If gradient is negative, loss decreases by increasing weight → increase weight
- If gradient is positive, loss decreases by decreasing weight → decrease weight

### PyTorch Does This Automatically!

```python
# Forward pass
q_values = model(state)
loss = criterion(q_values, target)

# Backward pass (computes all gradients)
optimizer.zero_grad()  # Clear old gradients
loss.backward()        # Backpropagation happens here!

# Update weights
optimizer.step()       # W = W - lr * gradient
```

## PART 3: Deep Q-Learning (DQN) Algorithm

### The Bellman Equation

**Core idea:** The value of a state-action pair equals immediate reward plus discounted future value.

```
Q(s, a) = r + γ * max_a' Q(s', a')
```

Where:
- `Q(s, a)` = Expected total reward starting from state `s`, taking action `a`
- `r` = Immediate reward
- `γ` = Discount factor (0 < γ ≤ 1)
- `s'` = Next state
- `max_a' Q(s', a')` = Best possible future value

**Why discount?**
- γ = 0: Only care about immediate reward (myopic)
- γ = 1: Future rewards as important as immediate (farsighted)
- γ = 0.99: Value future, but prefer sooner rather than later

**Example:**
```python
# State: Cart slightly left, pole leaning right
state = [0.1, 0.5, 0.15, -0.8]
action = 1  # Push right

# Take action
next_state = [0.2, 0.3, 0.12, -0.5]  # Better!
reward = 1.0  # Stayed balanced

# Compute target
Q_network(next_state) = [2.1, 3.5]  # Q-values for [left, right]
max_next_Q = 3.5

target = 1.0 + 0.99 * 3.5 = 4.465

# Update Q(state, right) to be closer to 4.465
```

### Why Two Networks? (Q-Network vs Target Network)

**Problem with single network:**
```python
# Network is chasing its own tail!
target = reward + γ * max_a' Q_network(s', a')
loss = (Q_network(s, a) - target)²
# Update Q_network to match target
# But target changes because we just updated Q_network!
# Result: Unstable, oscillating values
```

**Solution: Target Network**
```python
# Target network stays frozen for many updates
target = reward + γ * max_a' Q_target(s', a')
loss = (Q_network(s, a) - target)²
# Update only Q_network
# Target stays stable

# Every N steps, sync:
Q_target = Q_network.clone()
```

**Benefits:**
- Stable learning targets
- Reduced correlation between current and target Q-values
- Prevents divergence

### Experience Replay - Breaking Correlations

**Problem with sequential learning:**
```python
# Episode 1: Cart always on left side
# Episode 2: Cart always on right side
# Network overfits to recent data, forgets old lessons
```

**Solution: Replay Buffer**
```python
# Store experiences
buffer = [(s1, a1, r1, s1'), (s2, a2, r2, s2'), ..., (sN, aN, rN, sN')]

# Sample random batch
batch = random.sample(buffer, 64)

# Train on diverse experiences
# Breaks temporal correlation
# Reuses data efficiently (sample multiple times)
```

**Benefits:**
- More data-efficient (each experience used multiple times)
- Breaks correlation between consecutive samples
- Smoother, more stable learning

### Epsilon-Greedy Exploration

**Exploration-Exploitation Dilemma:**
- **Exploit:** Use current knowledge (take best known action)
- **Explore:** Try new things (might find better actions)

```python
def get_action(state, epsilon):
    if random.random() < epsilon:
        return random_action()      # Explore
    else:
        return argmax(Q(state, a))  # Exploit
```

**Epsilon Decay Schedule:**
```python
epsilon_start = 1.0     # 100% exploration at start
epsilon_end = 0.01      # 1% exploration at end
epsilon_decay = 0.995

episode 1:   epsilon = 1.000  → 100% random actions
episode 10:  epsilon = 0.951  → 95% random
episode 100: epsilon = 0.606  → 60% random
episode 200: epsilon = 0.367  → 36% random
episode 500: epsilon = 0.082  → 8% random
```

**Why this works:**
- Early: Don't know anything → explore randomly
- Middle: Learning patterns → balance explore/exploit
- Late: Know good policy → mostly exploit, little explore

## PART 4: Training Process in Detail

### Single Training Step

```python
# 1. Get current state
state = env.reset()  # [0.02, 0.01, -0.03, 0.04]

# 2. Choose action (epsilon-greedy)
if random() < epsilon:
    action = random.choice([0, 1])
else:
    q_values = Q_network(state)  # [2.3, 3.1]
    action = argmax(q_values)    # 1 (right)

# 3. Execute action
next_state, reward, done = env.step(action)
# next_state = [0.03, 0.05, -0.02, 0.01]
# reward = 1.0
# done = False

# 4. Store in replay buffer
buffer.store(state, action, reward, next_state, done)

# 5. Sample random batch (if buffer has enough samples)
batch = buffer.sample(64)
states, actions, rewards, next_states, dones = batch

# 6. Compute targets using target network
next_q_values = Q_target(next_states)     # Shape: (64, 2)
max_next_q = max(next_q_values, axis=1)  # Shape: (64,)
targets = rewards + γ * max_next_q * (1 - dones)

# 7. Compute predictions using Q-network
q_values = Q_network(states)              # Shape: (64, 2)
predictions = q_values[range(64), actions] # Shape: (64,)

# 8. Compute loss
loss = MSE(predictions, targets)

# 9. Backpropagation
optimizer.zero_grad()
loss.backward()
optimizer.step()

# 10. Update target network (every N steps)
if step % target_update_freq == 0:
    Q_target.copy(Q_network)

# 11. Decay epsilon
epsilon *= epsilon_decay
```

### Full Training Loop

```python
for episode in range(500):
    state = env.reset()
    episode_reward = 0
    
    for step in range(500):  # Max steps per episode
        # Act
        action = agent.get_action(state)
        next_state, reward, done = env.step(action)
        
        # Store
        agent.memory.push(state, action, reward, next_state, done)
        
        # Learn
        if len(agent.memory) > batch_size:
            batch = agent.memory.sample(batch_size)
            loss = agent.update(batch)
        
        # Update state
        state = next_state
        episode_reward += reward
        
        if done:
            break
    
    # Sync target network periodically
    if episode % 10 == 0:
        agent.update_target_network()
    
    # Decay exploration
    agent.decay_epsilon()
    
    print(f"Episode {episode}: Reward = {episode_reward}")
```

## PART 5: Why DQN Works

### Universal Function Approximation

**Theorem:** A neural network with one hidden layer and enough neurons can approximate any continuous function.

**Practical meaning:**
- CartPole state → Q-value mapping is a function
- Neural network can learn this function
- More layers = can learn more complex functions with fewer neurons

### Generalization

**Tabular Q-Learning:**
```python
Q_table[(0.12, 0.43, -0.05, 0.21)] = 3.2
Q_table[(0.13, 0.42, -0.04, 0.20)] = ???  # Never seen, no idea!
```

**Neural Network:**
```python
Q_network([0.12, 0.43, -0.05, 0.21]) = 3.2
Q_network([0.13, 0.42, -0.04, 0.20]) = 3.18  # Interpolates!
```

Network learns smooth Q-value surface, can generalize to unseen states.

### Representation Learning

Hidden layers learn useful features automatically:

```
Layer 1: Might learn "pole is falling left" or "cart moving fast"
Layer 2: Might learn "danger state" or "safe state"
Output:  Combines features → Q-values
```

No manual feature engineering needed!

## PART 6: Advanced Concepts

### Double DQN (DDQN)

**Problem:** Regular DQN overestimates Q-values
```python
# Q-network might randomly predict high value for bad action
max_next_q = max(Q_target(next_state))  # Picks highest, even if wrong
```

**Solution:** Use Q-network to select action, target network to evaluate
```python
best_action = argmax(Q_network(next_state))
q_value = Q_target(next_state)[best_action]
target = reward + γ * q_value
```

### Dueling DQN

**Split Q-value into two parts:**
```python
Q(s, a) = V(s) + A(s, a)
```
- `V(s)` = Value of being in state s (state-dependent)
- `A(s, a)` = Advantage of action a (action-dependent)

**Network architecture:**
```
State → Shared Layers → ┬─→ Value Stream → V(s)
                         └─→ Advantage Stream → A(s,a)
                         
Q(s,a) = V(s) + (A(s,a) - mean(A(s,:)))
```

### Prioritized Experience Replay

**Idea:** Sample important experiences more often

```python
# Compute TD error for each experience
td_error = |Q(s,a) - (r + γ * max Q(s',a'))|

# Sample probability proportional to error
P(i) = (|td_error_i| + ε)^α / Σ(|td_error_j| + ε)^α
```

High error = more to learn from = sample more often

## PART 7: Debugging and Hyperparameters

### Key Hyperparameters

```python
learning_rate = 0.001      # Too high: unstable, too low: slow
gamma = 0.99               # Discount factor (0.95-0.99 typical)
epsilon_start = 1.0        # Start with full exploration
epsilon_decay = 0.995      # Decay rate
epsilon_min = 0.01         # Always explore a bit
batch_size = 64            # Larger = more stable, slower
buffer_size = 10000        # How many experiences to remember
hidden_size = 128          # Network capacity
target_update_freq = 10    # How often to sync target network
```

### Common Issues and Solutions

**Problem:** Reward not increasing
- Check: Are you storing experiences? Is buffer filling up?
- Try: Increase learning rate, decrease network size
- Debug: Print Q-values, are they changing?

**Problem:** Unstable learning (reward oscillates wildly)
- Try: Decrease learning rate, increase target update frequency
- Try: Larger replay buffer, larger batch size

**Problem:** Network outputs all same values
- Check: Dying ReLU (all neurons output 0)
- Try: Different activation, lower learning rate
- Try: Different weight initialization

**Problem:** Never learns anything
- Check: Reward signal (is it meaningful?)
- Check: Network too small or too large
- Try: Simpler architecture first, then scale up

### Monitoring Training

**What to track:**
```python
1. Episode reward (should increase)
2. Average Q-value (should increase then stabilize)
3. Loss (should decrease then oscillate)
4. Epsilon (should decay smoothly)
5. Episode length (should increase for CartPole)
```

**Healthy training looks like:**
```
Episode 1-50:   Random exploration, low reward
Episode 50-200: Learning starts, reward increases
Episode 200-400: Refinement, reward stabilizes high
Episode 400+:   Mastery, consistent high reward
```

## Summary

**Neural Network:** Function approximator that learns from data
**DQN:** Uses neural network to estimate Q-values
**Key innovations:** Experience replay, target network, epsilon-greedy
**Result:** Can learn complex control tasks from scratch!

The magic is in the combination: neural networks provide powerful function approximation, while DQN provides stable learning through experience replay and target networks.
