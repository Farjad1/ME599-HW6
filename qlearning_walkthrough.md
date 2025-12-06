# Q-Learning Algorithm: Complete Walkthrough with Calculations

## Overview: What is Q-Learning?

Q-Learning learns the **quality** (Q-value) of taking each action in each state. The "Q" stands for "Quality" - how good is this action in this state?

**Goal:** Learn a function Q(s, a) that tells us the expected total reward from state `s` taking action `a`.

**Note:** "Q-value" = quality/action-value (different from "state-value" V(s) which doesn't depend on action)

---

## Part 1: The Q-Value - What Does It Mean?

**Q(s, a) = Expected total future reward**

Example:
```
State: Cart at position 0.1, pole tilted 0.05° right
Action: Push right

Q(state, right) = 234
```

**Interpretation:** "If I push right in this situation, I expect to survive 234 more steps before the pole falls"

---

## Part 2: The Bellman Equation - Heart of Q-Learning

### The Core Idea

```
Q(current_state, action) = immediate_reward + discounted_future_value
```

**Mathematical Form:**
```
Q(s, a) = r + γ * max_a' Q(s', a')
```

Where:
- `s` = current state
- `a` = action you take
- `r` = immediate reward you get
- `s'` = next state (where you end up)
- `a'` = all possible actions in next state
- `γ` (gamma) = discount factor (0.99 typical)
- `max_a' Q(s', a')` = value of best action in next state

### Why This Makes Sense

**Analogy:** Planning a road trip

```
Value of being in Chicago = Gas cost to get to next city
                           + Value of being in that next city

Q(Chicago, drive_to_Detroit) = 50 (gas cost)
                              + 0.99 * Q(Detroit, best_action)
```

You care about:
1. Immediate cost/reward (gas to Detroit)
2. Future opportunities from new location (what you can do from Detroit)

---

## Part 3: Step-by-Step Calculation Example

### Scenario: CartPole Episode

**Initial Setup:**
```python
state = [0.02, 0.01, -0.03, 0.04]  # Cart position, velocity, pole angle, velocity
gamma = 0.99
learning_rate = 0.1

# Q-table (or neural network) current values:
Q(state, left)  = 2.5
Q(state, right) = 3.2
```

### Step 1: Choose Action (Epsilon-Greedy)

```python
epsilon = 0.1

if random() < 0.1:  # 10% explore
    action = random.choice([left, right])
else:  # 90% exploit
    action = argmax([Q(state, left), Q(state, right)])
    action = right  # Because 3.2 > 2.5
```

**Decision:** Push cart RIGHT

### Step 2: Execute Action in Environment

```python
next_state, reward, done = env.step(action=right)

# Results:
next_state = [0.03, 0.05, -0.02, 0.01]  # New state after pushing right
reward = 1.0  # Pole stayed up, +1 reward
done = False  # Episode continues
```

### Step 3: Look Up Q-Values for Next State

```python
# What are the Q-values in the new state?
Q(next_state, left)  = 2.8
Q(next_state, right) = 3.5

# What's the best action from next_state?
max_next_q = max([2.8, 3.5]) = 3.5
```

### Step 4: Calculate Target Q-Value

**This is where the Bellman equation comes in!**

```python
target = reward + gamma * max_next_q
target = 1.0 + 0.99 * 3.5
target = 1.0 + 3.465
target = 4.465
```

**Interpretation:** 
- We got immediate reward of 1.0 for staying balanced
- From next state, we can get up to 3.5 more (discounted by 0.99)
- Total expected value: 4.465

### Step 5: Calculate TD Error (How Wrong We Were)

```python
# Our old prediction
old_q = Q(state, right) = 3.2

# Our new target (from Bellman equation)
target = 4.465

# Temporal Difference (TD) Error
td_error = target - old_q
td_error = 4.465 - 3.2
td_error = 1.265
```

**Interpretation:** Our Q-value was too LOW by 1.265. We underestimated this action's value!

### Step 6: Update Q-Value

**Update Rule:**
```python
Q(s, a) = Q(s, a) + learning_rate * td_error
```

**Calculation:**
```python
new_q = old_q + learning_rate * td_error
new_q = 3.2 + 0.1 * 1.265
new_q = 3.2 + 0.1265
new_q = 3.3265
```

**Result:** 
```python
Q(state, right) = 3.2 → 3.3265  ✓ Improved!
```

We moved our estimate 10% of the way toward the target.

---

## Part 4: Why Learning Rate Matters

### Different Learning Rates

**Learning Rate = 1.0 (Too aggressive):**
```python
new_q = 3.2 + 1.0 * 1.265 = 4.465  # Jump all the way to target
# Problem: Noisy estimates, unstable learning
```

**Learning Rate = 0.01 (Too conservative):**
```python
new_q = 3.2 + 0.01 * 1.265 = 3.21265  # Tiny change
# Problem: Very slow learning
```

**Learning Rate = 0.1 (Good balance):**
```python
new_q = 3.2 + 0.1 * 1.265 = 3.3265  # Gradual improvement
# Stable and reasonably fast
```

---

## Part 5: Why Discount Factor (γ) Matters

### Different Gamma Values

**Scenario:** Two possible paths

Path A: +1, +1, +1, +1 (consistent small rewards)
Path B: 0, 0, 0, +10 (big reward later)

**γ = 0.0 (No future planning):**
```python
# Only care about immediate reward
Q(state, path_A) = 1 + 0 * anything = 1
Q(state, path_B) = 0 + 0 * anything = 0
# Chooses Path A (shortsighted!)
```

**γ = 0.9 (Moderate future planning):**
```python
Q(state, path_A) = 1 + 0.9*(1 + 0.9*(1 + 0.9*1))
                 = 1 + 0.9 + 0.81 + 0.729 = 3.439

Q(state, path_B) = 0 + 0.9*(0 + 0.9*(0 + 0.9*10))
                 = 0.9^3 * 10 = 7.29
# Chooses Path B (considers future!)
```

**γ = 0.99 (Strong future planning):**
```python
Q(state, path_A) ≈ 3.94
Q(state, path_B) ≈ 9.7
# Even stronger preference for big future reward
```

**Typical value:** γ = 0.99 (value future highly, but prefer sooner)

---

## Part 6: Complete Episode Walkthrough

### Episode: 5 steps until pole falls

**Initial Q-table (all zeros):**
```python
Q(s0, left)  = 0.0
Q(s0, right) = 0.0
Q(s1, left)  = 0.0
Q(s1, right) = 0.0
# ... etc
```

### Step 1: First action ever

```python
State: s0 = [0.02, 0.01, -0.03, 0.04]
Action: right (random, since Q-values are equal)
Reward: 1.0
Next state: s1 = [0.03, 0.05, -0.02, 0.01]

# Calculate target
max_next_q = max(Q(s1, left), Q(s1, right)) = max(0, 0) = 0
target = 1.0 + 0.99 * 0 = 1.0

# Update
Q(s0, right) = 0.0 + 0.1 * (1.0 - 0.0) = 0.1
```

**After step 1:** Q(s0, right) = 0.1

### Step 2: Second action

```python
State: s1

# Action selection (epsilon-greedy)
# Q(s1, left) = 0.0, Q(s1, right) = 0.0  (both equal!)
# Since Q-values are tied, random choice or exploration
Action: left  # Random choice (50/50 when values are equal)

Reward: 1.0
Next state: s2

# Calculate target
max_next_q = max(Q(s2, left), Q(s2, right)) = 0
target = 1.0 + 0.99 * 0 = 1.0

# Update
Q(s1, left) = 0.0 + 0.1 * (1.0 - 0.0) = 0.1
```

**After step 2:** Q(s1, left) = 0.1

### Step 3: Third action

```python
State: s2
Action: right
Reward: 1.0
Next state: s3

# Calculate target
max_next_q = 0
target = 1.0 + 0.99 * 0 = 1.0

# Update
Q(s2, right) = 0.0 + 0.1 * 1.0 = 0.1
```

### Step 4: Fourth action

```python
State: s3
Action: left
Reward: 1.0
Next state: s4

# Calculate target
max_next_q = 0
target = 1.0 + 0.99 * 0 = 1.0

# Update
Q(s3, left) = 0.1
```

### Step 5: Final action (pole falls!)

```python
State: s4
Action: right
Reward: 1.0
Done: True  # Episode ends!

# Calculate target (no next state since done=True)
max_next_q = 0  # No future when episode ends
target = 1.0 + 0.99 * 0 = 1.0

# Update
Q(s4, right) = 0.1
```

### Second Episode: Learning Propagates Backwards!

Now Q-values from later states start to propagate backwards.

**Step 1 (visiting s3 again):**
```python
State: s3
Action: left
Reward: 1.0
Next state: s4

# This time, Q(s4) has a value!
max_next_q = max(Q(s4, left), Q(s4, right)) = max(0, 0.1) = 0.1
target = 1.0 + 0.99 * 0.1 = 1.099

# Update
Q(s3, left) = 0.1 + 0.1 * (1.099 - 0.1)
            = 0.1 + 0.1 * 0.999
            = 0.1999
```

**Q(s3, left) improved:** 0.1 → 0.1999

**Step 2 (visiting s2):**
```python
Next state: s3
max_next_q = max(Q(s3, left), Q(s3, right)) = 0.1999
target = 1.0 + 0.99 * 0.1999 = 1.198

# Update
Q(s2, action) = 0.1 + 0.1 * (1.198 - 0.1) = 0.21
```

**Pattern:** Q-values propagate backwards through the episode!
- States near the end learn first
- States near the beginning learn from states ahead
- Eventually, Q(s0) will know the full value of the entire sequence

---

## Part 7: Neural Network vs. Tabular Q-Learning

### Tabular Q-Learning (Lookup Table)

```python
# Discretize state
state_discrete = (cart_pos_bin=5, cart_vel_bin=3, angle_bin=7, angle_vel_bin=2)

# Look up in table
Q_table[5][3][7][2][action_right] = 3.2

# Update directly
Q_table[5][3][7][2][action_right] += learning_rate * td_error
```

**Problem:** Need a table entry for every possible state combination!

### Deep Q-Network (Neural Network)

```python
# State is continuous
state = [0.1, -0.2, 0.05, 0.15]

# Network predicts Q-values
q_values = network(state)  # [2.5, 3.2] for [left, right]

# Calculate target (same as tabular!)
target = reward + gamma * max(network(next_state))

# Update network weights (not just one value)
loss = (q_values[action] - target)²
network.backpropagate(loss)  # Updates all weights
```

**Advantage:** Network generalizes to unseen states!

---

## Part 8: Complete Algorithm Pseudocode

```python
def q_learning():
    # Initialize
    Q = initialize_q_network()  # or Q-table
    epsilon = 1.0
    
    for episode in range(1000):
        state = env.reset()
        
        for step in range(500):
            # 1. Choose action (epsilon-greedy)
            if random() < epsilon:
                action = random_action()
            else:
                action = argmax(Q(state, :))
            
            # 2. Execute action
            next_state, reward, done = env.step(action)
            
            # 3. Calculate target Q-value
            if done:
                target = reward  # No future
            else:
                max_next_q = max(Q(next_state, :))
                target = reward + gamma * max_next_q
            
            # 4. Calculate TD error
            current_q = Q(state, action)
            td_error = target - current_q
            
            # 5. Update Q-value
            Q(state, action) += learning_rate * td_error
            
            # 6. Move to next state
            state = next_state
            
            if done:
                break
        
        # Decay exploration
        epsilon *= 0.995
```

---

## Part 9: Key Insights

### 1. Bootstrap Learning
Q-learning uses its own estimates to update itself:
```python
target = reward + gamma * max(Q(next_state, :))
                              ↑
                    Uses its own Q-values!
```

### 2. Temporal Difference (TD) Learning
```python
td_error = target - current_q
         = (r + γ*max_Q(s',a')) - Q(s,a)
```
The "difference" between consecutive time steps.

### 3. Off-Policy Learning
Q-learning learns the value of the **optimal** policy while potentially following a different (exploratory) policy.

```python
# Might choose random action (exploration)
action = random_action()

# But learns about optimal action
target = reward + gamma * max(Q(next_state, :))
                              ↑
                        Assumes best action
```

---

## Summary: The Q-Learning Update in One Place

```
Q(s, a) ← Q(s, a) + α * [r + γ * max Q(s', a') - Q(s, a)]
   ↑         ↑       ↑    ↑   ↑        ↑            ↑
   |         |       |    |   |        |            |
State-    Current  Learn  |  Discount Best future Current
Action      Q     Rate   Immed future  Q-value    estimate
pair      value         reward value
                         
                    └──────┬──────┘  └────┬─────┘
                        Target           Error
                        Q-value       (how wrong)
```

**In words:** 
"Update my current estimate by moving it a little bit (learning rate) toward what I actually observed (reward + discounted future value)"

This simple equation, repeated millions of times, learns optimal behavior!
