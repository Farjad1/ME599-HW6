"""
Tic-Tac-Toe Agent Performance Summary
Tabulates all results from training runs
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Data from terminal outputs
agents_data = {
    'Tabular Q-Learning (Asymmetric)': {
        'training': {
            'first_player': {'wins': 23054, 'losses': 578, 'draws': 1368, 'total': 25000},
            'second_player': None  # Not trained
        },
        'testing': {
            'first_player': {'wins': 943, 'losses': 15, 'draws': 42, 'total': 1000},
            'second_player': {'wins': 294, 'losses': 563, 'draws': 143, 'total': 1000}
        }
    },
    'Tabular Q-Learning (Symmetric)': {
        'training': {
            'first_player': {'wins': 23054, 'losses': 578, 'draws': 1368, 'total': 25000},
            'second_player': {'wins': 19564, 'losses': 1964, 'draws': 3472, 'total': 25000}
        },
        'testing': {
            'first_player': {'wins': 943, 'losses': 15, 'draws': 42, 'total': 1000},
            'second_player': {'wins': 815, 'losses': 51, 'draws': 134, 'total': 1000}
        }
    },
    'DQN (Original - Failed)': {
        'training': None,  # Training failed
        'testing': {
            'first_player': {'wins': 419, 'losses': 369, 'draws': 212, 'total': 1000},
            'second_player': {'wins': 36, 'losses': 767, 'draws': 197, 'total': 1000}
        }
    },
    'DQN (Improved - Stable)': {
        'training': None,  # No specific training window saved
        'testing': {
            'first_player': {'wins': 569, 'losses': 110, 'draws': 321, 'total': 1000},
            'second_player': {'wins': 61, 'losses': 375, 'draws': 564, 'total': 1000}
        }
    }
}

# Create comprehensive summary table
print("=" * 100)
print("TIC-TAC-TOE AGENT PERFORMANCE SUMMARY")
print("All agents trained against RandomAgent opponent")
print("=" * 100)
print()

# Testing Results Table
print("TESTING RESULTS (1000 games each)")
print("-" * 100)

test_data = []
for agent_name, data in agents_data.items():
    test = data['testing']
    
    # First player (X)
    fp = test['first_player']
    fp_win_rate = fp['wins'] / fp['total'] * 100
    fp_loss_rate = fp['losses'] / fp['total'] * 100
    fp_draw_rate = fp['draws'] / fp['total'] * 100
    
    test_data.append({
        'Agent': agent_name,
        'Role': 'X (First)',
        'Wins': fp['wins'],
        'Losses': fp['losses'],
        'Draws': fp['draws'],
        'Win %': f"{fp_win_rate:.1f}",
        'Loss %': f"{fp_loss_rate:.1f}",
        'Draw %': f"{fp_draw_rate:.1f}"
    })
    
    # Second player (O)
    sp = test['second_player']
    sp_win_rate = sp['wins'] / sp['total'] * 100
    sp_loss_rate = sp['losses'] / sp['total'] * 100
    sp_draw_rate = sp['draws'] / sp['total'] * 100
    
    test_data.append({
        'Agent': agent_name,
        'Role': 'O (Second)',
        'Wins': sp['wins'],
        'Losses': sp['losses'],
        'Draws': sp['draws'],
        'Win %': f"{sp_win_rate:.1f}",
        'Loss %': f"{sp_loss_rate:.1f}",
        'Draw %': f"{sp_draw_rate:.1f}"
    })

df_test = pd.DataFrame(test_data)
print(df_test.to_string(index=False))
print()

# Training Results Table
print("TRAINING RESULTS (25,000 games each role)")
print("-" * 100)

train_data = []
for agent_name, data in agents_data.items():
    train = data['training']
    if train is None:
        continue
    
    # First player
    if train['first_player']:
        fp = train['first_player']
        fp_win_rate = fp['wins'] / fp['total'] * 100
        fp_loss_rate = fp['losses'] / fp['total'] * 100
        fp_draw_rate = fp['draws'] / fp['total'] * 100
        
        train_data.append({
            'Agent': agent_name,
            'Role': 'X (First)',
            'Wins': fp['wins'],
            'Losses': fp['losses'],
            'Draws': fp['draws'],
            'Win %': f"{fp_win_rate:.1f}",
            'Loss %': f"{fp_loss_rate:.1f}",
            'Draw %': f"{fp_draw_rate:.1f}"
        })
    
    # Second player
    if train['second_player']:
        sp = train['second_player']
        sp_win_rate = sp['wins'] / sp['total'] * 100
        sp_loss_rate = sp['losses'] / sp['total'] * 100
        sp_draw_rate = sp['draws'] / sp['total'] * 100
        
        train_data.append({
            'Agent': agent_name,
            'Role': 'O (Second)',
            'Wins': sp['wins'],
            'Losses': sp['losses'],
            'Draws': sp['draws'],
            'Win %': f"{sp_win_rate:.1f}",
            'Loss %': f"{sp_loss_rate:.1f}",
            'Draw %': f"{sp_draw_rate:.1f}"
        })

df_train = pd.DataFrame(train_data)
print(df_train.to_string(index=False))
print()

# Key Insights
print("=" * 100)
print("KEY INSIGHTS")
print("=" * 100)
print()

print("1. ASYMMETRIC vs SYMMETRIC TABULAR Q-LEARNING:")
print("   Asymmetric (first-player only):")
print("     • As X: 94.3% wins (excellent - learned first-player strategies)")
print("     • As O: 29.4% wins (poor - failed to transfer learning)")
print("   Symmetric (both perspectives):")
print("     • As X: 94.3% wins (maintained first-player performance)")
print("     • As O: 81.5% wins (massive +52.1% improvement!)")
print()

print("2. DQN GRADIENT EXPLOSION vs STABLE:")
print("   Original (Failed):")
print("     • Loss exploded to 2.2×10¹⁸")
print("     • As X: 41.9% wins (worse than random ~50%)")
print("     • As O: 3.6% wins (catastrophic failure)")
print("   Improved (Stable):")
print("     • Loss stabilized at ~0.06")
print("     • As X: 56.9% wins (+15.0% improvement)")
print("     • As O: 6.1% wins (still poor, but learned defensive draws)")
print()

print("3. TABULAR vs DQN COMPARISON:")
print("   Tabular Q-Learning (Symmetric):")
print("     • As X: 94.3% wins, 4.2% draws, 1.5% losses")
print("     • As O: 81.5% wins, 13.4% draws, 5.1% losses")
print("   DQN (Improved):")
print("     • As X: 56.9% wins, 32.1% draws, 11.0% losses")
print("     • As O: 6.1% wins, 56.4% draws, 37.5% losses")
print()
print("   Why tabular dominates:")
print("     ✓ Small state space (~10K states) - tables excel here")
print("     ✓ Perfect memory of every position")
print("     ✓ Instant Q-value updates")
print("     ✓ No gradient descent instability")
print()

print("4. DEFENSIVE STRATEGY LEARNING:")
print("   DQN learned draws when winning isn't possible:")
print("     • As O: 56.4% draw rate (vs 13.4% for tabular)")
print("     • Draw reward (0.5) encouraged defensive play")
print("     • Good fallback when agent can't find winning moves")
print()

print("5. TRANSFER LEARNING SUCCESS:")
print("   Symmetric representation solved the transfer problem:")
print("     • Single Q-table works for both X and O")
print("     • 'M' (my piece), 'O' (opponent), '-' (empty)")
print("     • Asymmetric: 66.4 point gap between roles")
print("     • Symmetric: 12.8 point gap (natural first-player advantage)")
print()

print("=" * 100)
print()

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Win Rate Comparison
ax1 = axes[0, 0]
agents = ['Tabular\n(Asym)', 'Tabular\n(Sym)', 'DQN\n(Failed)', 'DQN\n(Stable)']
x_wins = [94.3, 94.3, 41.9, 56.9]
o_wins = [29.4, 81.5, 3.6, 6.1]

x_pos = np.arange(len(agents))
width = 0.35

bars1 = ax1.bar(x_pos - width/2, x_wins, width, label='As X (First)', color='#4472C4')
bars2 = ax1.bar(x_pos + width/2, o_wins, width, label='As O (Second)', color='#ED7D31')

ax1.set_ylabel('Win Rate (%)', fontsize=12, weight='bold')
ax1.set_title('Win Rate Comparison (Test Results)', fontsize=14, weight='bold')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(agents)
ax1.legend()
ax1.grid(True, alpha=0.3, axis='y')
ax1.set_ylim(0, 100)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9)

# 2. Complete Outcome Distribution - First Player
ax2 = axes[0, 1]
agents_short = ['Tab\nAsym', 'Tab\nSym', 'DQN\nFail', 'DQN\nStable']
x_data = {
    'Wins': [94.3, 94.3, 41.9, 56.9],
    'Draws': [4.2, 4.2, 21.2, 32.1],
    'Losses': [1.5, 1.5, 36.9, 11.0]
}

x_pos = np.arange(len(agents_short))
bottom_draws = np.array(x_data['Wins'])
bottom_losses = bottom_draws + np.array(x_data['Draws'])

ax2.bar(x_pos, x_data['Wins'], label='Wins', color='#70AD47')
ax2.bar(x_pos, x_data['Draws'], bottom=bottom_draws, label='Draws', color='#FFC000')
ax2.bar(x_pos, x_data['Losses'], bottom=bottom_losses, label='Losses', color='#C55A11')

ax2.set_ylabel('Percentage (%)', fontsize=12, weight='bold')
ax2.set_title('Complete Outcome Distribution - As X (First Player)', fontsize=14, weight='bold')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(agents_short)
ax2.legend()
ax2.set_ylim(0, 100)

# 3. Complete Outcome Distribution - Second Player
ax3 = axes[1, 0]
o_data = {
    'Wins': [29.4, 81.5, 3.6, 6.1],
    'Draws': [14.3, 13.4, 19.7, 56.4],
    'Losses': [56.3, 5.1, 76.7, 37.5]
}

bottom_draws_o = np.array(o_data['Wins'])
bottom_losses_o = bottom_draws_o + np.array(o_data['Draws'])

ax3.bar(x_pos, o_data['Wins'], label='Wins', color='#70AD47')
ax3.bar(x_pos, o_data['Draws'], bottom=bottom_draws_o, label='Draws', color='#FFC000')
ax3.bar(x_pos, o_data['Losses'], bottom=bottom_losses_o, label='Losses', color='#C55A11')

ax3.set_ylabel('Percentage (%)', fontsize=12, weight='bold')
ax3.set_title('Complete Outcome Distribution - As O (Second Player)', fontsize=14, weight='bold')
ax3.set_xticks(x_pos)
ax3.set_xticklabels(agents_short)
ax3.legend()
ax3.set_ylim(0, 100)

# 4. Transfer Learning Gap
ax4 = axes[1, 1]
gaps = [94.3 - 29.4, 94.3 - 81.5, 41.9 - 3.6, 56.9 - 6.1]
colors = ['#C55A11', '#70AD47', '#C55A11', '#ED7D31']

bars = ax4.bar(agents_short, gaps, color=colors)
ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
ax4.set_ylabel('Performance Gap (X% - O%)', fontsize=12, weight='bold')
ax4.set_title('Transfer Learning Gap (Lower is Better)', fontsize=14, weight='bold')
ax4.grid(True, alpha=0.3, axis='y')

# Annotate bars
for i, (bar, gap) in enumerate(zip(bars, gaps)):
    height = bar.get_height()
    label = f'{gap:.1f}%'
    color = 'red' if gap > 30 else 'green' if gap < 20 else 'orange'
    weight = 'bold'
    ax4.text(bar.get_x() + bar.get_width()/2., height + 1,
            label, ha='center', va='bottom', fontsize=10, weight=weight, color=color)

# Add annotations
ax4.annotate('Failed\nTransfer', xy=(0, gaps[0]), xytext=(0.5, 50),
            arrowprops=dict(arrowstyle='->', color='red', lw=2),
            fontsize=10, color='red', weight='bold')
ax4.annotate('Successful\nTransfer!', xy=(1, gaps[1]), xytext=(1.5, 20),
            arrowprops=dict(arrowstyle='->', color='green', lw=2),
            fontsize=10, color='green', weight='bold')

plt.suptitle('Tic-Tac-Toe Agent Performance Summary\nAll Agents vs RandomAgent',
             fontsize=16, weight='bold', y=0.995)

plt.tight_layout(rect=[0, 0, 1, 0.98])
plt.savefig('agent_performance_summary.png', dpi=300, bbox_inches='tight')
print("✅ Saved visualization to 'agent_performance_summary.png'")
print()

# Export to CSV
df_test.to_csv('testing_results.csv', index=False)
if len(train_data) > 0:
    df_train.to_csv('training_results.csv', index=False)
print("✅ Saved data to 'testing_results.csv' and 'training_results.csv'")
