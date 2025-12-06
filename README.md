# ME599-HW6: Reinforcement Learning - Tic-Tac-Toe

Comprehensive exploration of Q-Learning and Deep Q-Networks (DQN) applied to Tic-Tac-Toe, from basic implementations to competitive self-play.

## Project Overview

This project demonstrates:
- **Tabular Q-Learning** with symmetric state representation
- **Deep Q-Networks (DQN)** with experience replay and target networks
- **Transfer learning** analysis between player perspectives
- **Competitive self-play** between different RL algorithms
- **Hyperparameter optimization** and gradient stability

## Key Results

### Agent Performance Summary (vs Random Opponent)

| Agent | Win Rate (X) | Win Rate (O) | Average |
|-------|--------------|--------------|---------|
| **Tabular Q-Learning (Symmetric)** | 94.3% | 81.5% | **87.9%** 🏆 |
| Tabular Q-Learning (Asymmetric) | 94.3% | 29.4% | 61.9% |
| DQN (Improved) | 57.3% | 6.7% | 32.0% |
| DQN (Original - Failed) | 41.9% | 3.6% | 22.8% |

### Major Findings

1. **Symmetric Representation Solves Transfer Learning**
   - Asymmetric agent: 66.4 point gap between roles (94.3% as X vs 29.4% as O)
   - Symmetric agent: 12.8 point gap (94.3% as X vs 81.5% as O)
   - Single Q-table learns both offensive and defensive strategies

2. **DQN Gradient Explosion Fixed**
   - Original: Loss exploded to 2.2×10¹⁸, catastrophic failure
   - Fixed with: Lower LR (0.0001), Huber loss, Q-value clipping, smaller network
   - Result: Stable training with 0.06 final loss

3. **Competitive Self-Play Results (100K Episodes)**
   - Tabular vs DQN: 59.4% vs 13.6% average win rate
   - Tabular maintains 45.8 point lead despite both agents learning
   - DQN improved +0.5% against random after competitive training (transfer learning!)

4. **Tabular Dominates on Small Discrete Games**
   - Perfect memory of ~10,558 states
   - Instant Q-value updates vs gradient descent
   - DQN better suited for continuous/high-dimensional spaces

## Project Structure

```
hw6/
├── tictactoe/
│   ├── train_first_player.py          # Asymmetric Q-learning (first player only)
│   ├── test_second_player.py          # Test transfer to second player
│   ├── train_symmetric.py             # Symmetric Q-learning (both roles)
│   ├── train_dqn.py                   # DQN with stable hyperparameters
│   ├── competitive_selfplay.py        # 100K episode competition
│   ├── test_dqn_improvement.py        # DQN improvement analysis
│   ├── hyperparameter_analysis.py     # DQN hyperparameter comparison
│   └── performance_summary.py         # Complete results tabulation
├── .venv/                              # Virtual environment
├── .gitignore
└── README.md
```

## Installation

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install numpy torch matplotlib pandas
```

## Usage

### 1. Train Symmetric Tabular Q-Learning
```bash
cd tictactoe
python train_symmetric.py
```
- Trains agent on both X and O perspectives (50,000 episodes)
- Achieves 94.3% (X) and 81.5% (O) win rates
- Saves trained agent to `q_agent_symmetric.pkl`

### 2. Train DQN Agent
```bash
python train_dqn.py
```
- Trains DQN with stable hyperparameters (50,000 episodes)
- Achieves 56.9% (X) and 6.1% (O) win rates
- Saves model to `dqn_agent.pth`

### 3. Run Competitive Self-Play
```bash
python competitive_selfplay.py
```
- Tabular vs DQN for up to 100,000 episodes
- Both agents continue learning during competition
- Generates performance plots

### 4. Analyze Results
```bash
python performance_summary.py          # Complete performance tables
python hyperparameter_analysis.py      # DQN hyperparameter comparison
python test_dqn_improvement.py         # DQN transfer learning analysis
```

## Key Implementation Details

### Symmetric State Representation
```python
def get_symmetric_state(board_string, my_player):
    """
    Convert board to player-agnostic representation:
    'M' = my piece, 'O' = opponent piece, '-' = empty
    
    Example: "XXO-X-O--" as X → "MMO-M-O--"
             "XXO-X-O--" as O → "OOM-O-M--"
    """
```

### DQN Stability Improvements
- **Learning Rate**: 0.001 → 0.0001 (10× slower)
- **Loss Function**: MSE → Huber (robust to outliers)
- **Q-Value Clipping**: None → [-10, 10]
- **Network Size**: 3×128 → 2×64 layers (88.7% parameter reduction)
- **Target Updates**: Every 10 → Every 100 steps
- **Draw Reward**: 0.0 → 0.5 (encourages defensive play)

### Hyperparameters

**Tabular Q-Learning:**
- Learning rate α = 0.1
- Discount γ = 0.95
- Epsilon: 0.2 → 0.01 (decay 0.9995)

**DQN:**
- Learning rate = 0.0001
- Discount γ = 0.95
- Epsilon: 1.0 → 0.01 (decay 0.9995)
- Batch size = 32
- Replay buffer = 20,000
- Target update frequency = 100 steps

## Visualizations

The project generates several analysis plots:
- `tictactoe_symmetric_training.png` - Training curves for symmetric agent
- `tictactoe_dqn_training.png` - DQN training progress
- `agent_performance_summary.png` - Complete performance comparison
- `dqn_hyperparameter_comparison.png` - Hyperparameter analysis
- `competitive_selfplay_results.png` - 10K episode competition
- `extended_selfplay_results.png` - 100K episode competition
- `dqn_improvement_analysis.png` - Transfer learning effects

## Technical Insights

### Why Tabular Wins on Tic-Tac-Toe
1. **Small state space**: ~9,000 unique positions
2. **Perfect memory**: Exact Q-values for every state
3. **Sample efficiency**: Learns from single example
4. **No approximation error**: Direct lookup vs neural network

### When to Use DQN
- **Large state spaces**: Millions+ states (Atari, Go)
- **Continuous spaces**: Robot control, autonomous driving
- **Pixel inputs**: Computer vision tasks
- **Generalization needed**: Transfer between similar states

### Transfer Learning Success
- Symmetric representation enables single Q-table for both roles
- Competitive training against strong opponent (Tabular) improved DQN's performance against weak opponent (Random) by +0.5%
- Demonstrates "hard mode" training improves general skills

## Performance Data

Detailed results exported to CSV:
- `testing_results.csv` - All agent test results
- `training_results.csv` - Training statistics

## Future Improvements

Potential DQN enhancements (limited benefit on tic-tac-toe):
1. **Dueling DQN**: Separate value/advantage streams
2. **Prioritized Experience Replay**: Sample important transitions more
3. **Board Symmetries**: Augment data with rotations/reflections
4. **Reward Shaping**: Intermediate rewards for threats/blocks
5. **Self-Play Curriculum**: Progressive difficulty training

## License

MIT License

## Author

Farjad - ME599 Homework 6

## Acknowledgments

- Gymnasium framework for RL environments
- PyTorch for deep learning
- Inspiration from DeepMind's DQN paper (Mnih et al., 2015)
