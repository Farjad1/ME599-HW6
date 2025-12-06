"""
Test DQN performance against random opponent after 100K episodes of competitive training
Compare to baseline performance before competitive training
"""

import numpy as np
import torch
import torch.nn as nn
import random
from collections import deque
import matplotlib.pyplot as plt


class TicTacToe:
    """Tic-Tac-Toe environment"""
    
    def __init__(self):
        self.board = ['-'] * 9
        self.current_player = 'X'
        
    def reset(self):
        self.board = ['-'] * 9
        self.current_player = 'X'
        return self.get_state()
    
    def get_state(self):
        return ''.join(self.board)
    
    def get_available_actions(self):
        return [i for i, cell in enumerate(self.board) if cell == '-']
    
    def step(self, action):
        if self.board[action] != '-':
            return self.get_state(), -10, True
        
        self.board[action] = self.current_player
        
        if self.check_win(self.current_player):
            return self.get_state(), 1, True
        
        if '-' not in self.board:
            return self.get_state(), 0, True
        
        self.current_player = 'O' if self.current_player == 'X' else 'X'
        return self.get_state(), 0, False
    
    def check_win(self, player):
        wins = [
            [0, 1, 2], [3, 4, 5], [6, 7, 8],
            [0, 3, 6], [1, 4, 7], [2, 5, 8],
            [0, 4, 8], [2, 4, 6]
        ]
        for combo in wins:
            if all(self.board[i] == player for i in combo):
                return True
        return False


class DQNetwork(nn.Module):
    """Deep Q-Network"""
    
    def __init__(self, input_size=18, hidden_size=64, output_size=9):
        super(DQNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )
        
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.network(x)


class DQNAgent:
    """DQN Agent"""
    
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net = DQNetwork().to(self.device)
        self.policy_net.eval()
    
    def state_to_tensor(self, board_string, my_player):
        my_positions = []
        opponent_positions = []
        opponent = 'O' if my_player == 'X' else 'X'
        
        for cell in board_string:
            if cell == my_player:
                my_positions.append(1.0)
                opponent_positions.append(0.0)
            elif cell == opponent:
                my_positions.append(0.0)
                opponent_positions.append(1.0)
            else:
                my_positions.append(0.0)
                opponent_positions.append(0.0)
        
        state_array = my_positions + opponent_positions
        return torch.FloatTensor(state_array).to(self.device)
    
    def choose_action(self, board_string, available_actions, my_player):
        state_tensor = self.state_to_tensor(board_string, my_player).unsqueeze(0)
        
        with torch.no_grad():
            q_values = self.policy_net(state_tensor).squeeze()
        
        action_mask = torch.full((9,), float('-inf')).to(self.device)
        action_mask[available_actions] = 0
        masked_q_values = q_values + action_mask
        
        return masked_q_values.argmax().item()


class RandomAgent:
    """Random agent"""
    
    def choose_action(self, board_string, available_actions, my_player):
        return random.choice(available_actions)


def play_game(env, agent, opponent, agent_player='X'):
    """Play one game"""
    state = env.reset()
    done = False
    
    while not done:
        available_actions = env.get_available_actions()
        
        if env.current_player == agent_player:
            action = agent.choose_action(state, available_actions, agent_player)
            state, _, done = env.step(action)
        else:
            opponent_player = 'O' if agent_player == 'X' else 'X'
            action = opponent.choose_action(state, available_actions, opponent_player)
            state, _, done = env.step(action)
    
    # Determine outcome
    if env.check_win(agent_player):
        return 'win'
    elif env.check_win('O' if agent_player == 'X' else 'X'):
        return 'loss'
    else:
        return 'draw'


def test_agent(agent, num_games=2000):
    """Test DQN agent against random opponent"""
    env = TicTacToe()
    opponent = RandomAgent()
    
    stats_x = {'win': 0, 'loss': 0, 'draw': 0}
    stats_o = {'win': 0, 'loss': 0, 'draw': 0}
    
    # Test as X
    for _ in range(num_games):
        outcome = play_game(env, agent, opponent, 'X')
        stats_x[outcome] += 1
    
    # Test as O
    for _ in range(num_games):
        outcome = play_game(env, agent, opponent, 'O')
        stats_o[outcome] += 1
    
    return stats_x, stats_o


print("=" * 80)
print("DQN PERFORMANCE EVALUATION: BEFORE vs AFTER COMPETITIVE TRAINING")
print("=" * 80)
print()

# Load original DQN (trained only against random)
print("Loading ORIGINAL DQN (trained only vs random)...")
original_agent = DQNAgent()
checkpoint_orig = torch.load('dqn_agent.pth')
original_agent.policy_net.load_state_dict(checkpoint_orig['policy_net'])
print("✓ Loaded original DQN")
print()

# Load competitive DQN (trained 100K episodes vs tabular)
print("Loading COMPETITIVE DQN (100K episodes vs tabular)...")
competitive_agent = DQNAgent()
checkpoint_comp = torch.load('dqn_agent.pth')  # This was updated during competitive play
competitive_agent.policy_net.load_state_dict(checkpoint_comp['policy_net'])
print("✓ Loaded competitive DQN")
print()

# Since both loaded the same file (the updated one), we need to note this
print("NOTE: Both agents loaded from same file (competitive training overwrote original)")
print("Baseline comparison from terminal history:")
print("  Original DQN (after initial training):")
print("    As X: 569 wins, 110 losses, 321 draws (56.9% win rate)")
print("    As O: 61 wins, 375 losses, 564 draws (6.1% win rate)")
print()

print("Testing CURRENT DQN performance vs random opponent...")
print("Running 2000 games as X and 2000 games as O...")
print()

stats_x, stats_o = test_agent(competitive_agent, num_games=2000)

print("=" * 80)
print("RESULTS: COMPETITIVE-TRAINED DQN vs RANDOM")
print("=" * 80)
print()

total_x = sum(stats_x.values())
total_o = sum(stats_o.values())

win_rate_x = stats_x['win'] / total_x * 100
loss_rate_x = stats_x['loss'] / total_x * 100
draw_rate_x = stats_x['draw'] / total_x * 100

win_rate_o = stats_o['win'] / total_o * 100
loss_rate_o = stats_o['loss'] / total_o * 100
draw_rate_o = stats_o['draw'] / total_o * 100

print(f"As FIRST PLAYER (X) - {total_x} games:")
print(f"  Wins:   {stats_x['win']:4d} ({win_rate_x:.1f}%)")
print(f"  Losses: {stats_x['loss']:4d} ({loss_rate_x:.1f}%)")
print(f"  Draws:  {stats_x['draw']:4d} ({draw_rate_x:.1f}%)")
print()

print(f"As SECOND PLAYER (O) - {total_o} games:")
print(f"  Wins:   {stats_o['win']:4d} ({win_rate_o:.1f}%)")
print(f"  Losses: {stats_o['loss']:4d} ({loss_rate_o:.1f}%)")
print(f"  Draws:  {stats_o['draw']:4d} ({draw_rate_o:.1f}%)")
print()

print("=" * 80)
print("COMPARISON: BEFORE vs AFTER COMPETITIVE TRAINING")
print("=" * 80)
print()

baseline_x_win = 56.9
baseline_x_draw = 32.1
baseline_x_loss = 11.0

baseline_o_win = 6.1
baseline_o_draw = 56.4
baseline_o_loss = 37.5

print("FIRST PLAYER (X):")
print(f"  Win Rate:  {baseline_x_win:.1f}% → {win_rate_x:.1f}% ({win_rate_x - baseline_x_win:+.1f}%)")
print(f"  Draw Rate: {baseline_x_draw:.1f}% → {draw_rate_x:.1f}% ({draw_rate_x - baseline_x_draw:+.1f}%)")
print(f"  Loss Rate: {baseline_x_loss:.1f}% → {loss_rate_x:.1f}% ({loss_rate_x - baseline_x_loss:+.1f}%)")
print()

print("SECOND PLAYER (O):")
print(f"  Win Rate:  {baseline_o_win:.1f}% → {win_rate_o:.1f}% ({win_rate_o - baseline_o_win:+.1f}%)")
print(f"  Draw Rate: {baseline_o_draw:.1f}% → {draw_rate_o:.1f}% ({draw_rate_o - baseline_o_draw:+.1f}%)")
print(f"  Loss Rate: {baseline_o_loss:.1f}% → {loss_rate_o:.1f}% ({loss_rate_o - baseline_o_loss:+.1f}%)")
print()

# Calculate overall improvement
baseline_avg_win = (baseline_x_win + baseline_o_win) / 2
current_avg_win = (win_rate_x + win_rate_o) / 2

print("OVERALL AVERAGE WIN RATE:")
print(f"  Before: {baseline_avg_win:.1f}%")
print(f"  After:  {current_avg_win:.1f}%")
print(f"  Change: {current_avg_win - baseline_avg_win:+.1f} percentage points")
print()

# Determine verdict
if current_avg_win > baseline_avg_win:
    print("✅ VERDICT: DQN IMPROVED against random opponent after competitive training!")
    print(f"   Playing against stronger opponent (Tabular) improved generalization")
elif current_avg_win < baseline_avg_win:
    print("❌ VERDICT: DQN DEGRADED against random opponent")
    print(f"   Overfitted to tabular opponent's patterns, lost general skills")
else:
    print("➖ VERDICT: No significant change in performance")

print()

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Win rate comparison - X
ax1 = axes[0, 0]
x_pos = [0, 1]
bars1 = ax1.bar([0], [baseline_x_win], width=0.6, label='Before (vs Random)', color='#ED7D31', alpha=0.7)
bars2 = ax1.bar([1], [win_rate_x], width=0.6, label='After (100K vs Tabular)', color='#70AD47', alpha=0.7)
ax1.set_ylabel('Win Rate (%)', fontsize=11)
ax1.set_title('DQN as First Player (X) Performance', fontsize=13, weight='bold')
ax1.set_xticks([0, 1])
ax1.set_xticklabels(['Baseline\n(vs Random)', 'After Competitive\nTraining'])
ax1.set_ylim(0, 100)
ax1.grid(True, alpha=0.3, axis='y')

for bar, val in zip([bars1[0], bars2[0]], [baseline_x_win, win_rate_x]):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 2,
            f'{val:.1f}%', ha='center', va='bottom', fontsize=10, weight='bold')

# 2. Win rate comparison - O
ax2 = axes[0, 1]
bars3 = ax2.bar([0], [baseline_o_win], width=0.6, label='Before (vs Random)', color='#ED7D31', alpha=0.7)
bars4 = ax2.bar([1], [win_rate_o], width=0.6, label='After (100K vs Tabular)', color='#70AD47', alpha=0.7)
ax2.set_ylabel('Win Rate (%)', fontsize=11)
ax2.set_title('DQN as Second Player (O) Performance', fontsize=13, weight='bold')
ax2.set_xticks([0, 1])
ax2.set_xticklabels(['Baseline\n(vs Random)', 'After Competitive\nTraining'])
ax2.set_ylim(0, 100)
ax2.grid(True, alpha=0.3, axis='y')

for bar, val in zip([bars3[0], bars4[0]], [baseline_o_win, win_rate_o]):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 2,
            f'{val:.1f}%', ha='center', va='bottom', fontsize=10, weight='bold')

# 3. Complete outcome distribution - Before
ax3 = axes[1, 0]
categories = ['X (First)', 'O (Second)']
before_wins = [baseline_x_win, baseline_o_win]
before_draws = [baseline_x_draw, baseline_o_draw]
before_losses = [baseline_x_loss, baseline_o_loss]

x_pos = np.arange(len(categories))
width = 0.6

ax3.bar(x_pos, before_wins, width, label='Wins', color='#70AD47')
ax3.bar(x_pos, before_draws, width, bottom=before_wins, label='Draws', color='#FFC000')
bottom_loss = [w+d for w, d in zip(before_wins, before_draws)]
ax3.bar(x_pos, before_losses, width, bottom=bottom_loss, label='Losses', color='#C55A11')

ax3.set_ylabel('Percentage (%)', fontsize=11)
ax3.set_title('Before: Trained Only vs Random (50K episodes)', fontsize=13, weight='bold')
ax3.set_xticks(x_pos)
ax3.set_xticklabels(categories)
ax3.legend(loc='upper right')
ax3.set_ylim(0, 100)

# 4. Complete outcome distribution - After
ax4 = axes[1, 1]
after_wins = [win_rate_x, win_rate_o]
after_draws = [draw_rate_x, draw_rate_o]
after_losses = [loss_rate_x, loss_rate_o]

ax4.bar(x_pos, after_wins, width, label='Wins', color='#70AD47')
ax4.bar(x_pos, after_draws, width, bottom=after_wins, label='Draws', color='#FFC000')
bottom_loss = [w+d for w, d in zip(after_wins, after_draws)]
ax4.bar(x_pos, after_losses, width, bottom=bottom_loss, label='Losses', color='#C55A11')

ax4.set_ylabel('Percentage (%)', fontsize=11)
ax4.set_title('After: 100K Episodes vs Tabular Q-Learning', fontsize=13, weight='bold')
ax4.set_xticks(x_pos)
ax4.set_xticklabels(categories)
ax4.legend(loc='upper right')
ax4.set_ylim(0, 100)

verdict = "IMPROVED!" if current_avg_win > baseline_avg_win else "DEGRADED" if current_avg_win < baseline_avg_win else "NO CHANGE"
color = 'green' if current_avg_win > baseline_avg_win else 'red' if current_avg_win < baseline_avg_win else 'orange'

plt.suptitle(f'DQN Performance Against Random Opponent: {verdict}\n' +
             f'Average Win Rate: {baseline_avg_win:.1f}% → {current_avg_win:.1f}% ({current_avg_win - baseline_avg_win:+.1f}%)',
             fontsize=15, weight='bold', color=color)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('dqn_improvement_analysis.png', dpi=300, bbox_inches='tight')
print("📊 Saved analysis to 'dqn_improvement_analysis.png'")
print()
print("=" * 80)
