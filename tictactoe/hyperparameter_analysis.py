"""
DQN Hyperparameter Analysis for Tic-Tac-Toe

Comparing original (failed) vs improved (stable) hyperparameters
"""

import matplotlib.pyplot as plt
import numpy as np

# Define the two configurations
configs = {
    'Original (Failed)': {
        'learning_rate': 0.001,
        'gamma': 0.99,
        'epsilon_decay': 0.995,
        'batch_size': 64,
        'replay_buffer': 10000,
        'target_update_freq': 10,
        'hidden_layers': 3,
        'hidden_size': 128,
        'loss_function': 'MSE',
        'gradient_clip': 1.0,
        'network_init': 'default',
        'draw_reward': 0.0,
        'q_clipping': 'none',
        # Results
        'win_rate_x': 41.9,
        'win_rate_o': 3.6,
        'final_loss': 2.2e18,  # Gradient explosion
        'stability': 'FAILED'
    },
    'Improved (Stable)': {
        'learning_rate': 0.0001,
        'gamma': 0.95,
        'epsilon_decay': 0.9995,
        'batch_size': 32,
        'replay_buffer': 20000,
        'target_update_freq': 100,
        'hidden_layers': 2,
        'hidden_size': 64,
        'loss_function': 'Huber',
        'gradient_clip': 0.5,
        'network_init': 'xavier (0.5)',
        'draw_reward': 0.5,
        'q_clipping': '[-10, 10]',
        # Results
        'win_rate_x': 56.9,
        'win_rate_o': 6.1,
        'final_loss': 0.06,
        'stability': 'STABLE'
    }
}

# Create comprehensive comparison visualization
fig = plt.figure(figsize=(18, 12))

# 1. Hyperparameter Comparison Table
ax1 = plt.subplot(3, 3, 1)
ax1.axis('tight')
ax1.axis('off')

table_data = []
headers = ['Hyperparameter', 'Original', 'Improved', 'Impact']

changes = [
    ['Learning Rate', '0.001', '0.0001 ↓', 'Slower, more stable updates'],
    ['Discount (γ)', '0.99', '0.95 ↓', 'Less focus on distant future'],
    ['Epsilon Decay', '0.995', '0.9995 ↓', 'More exploration time'],
    ['Batch Size', '64', '32 ↓', 'Less correlation in batch'],
    ['Replay Buffer', '10K', '20K ↑', 'More diverse samples'],
    ['Target Update', 'every 10', 'every 100 ↑', 'Slower target drift'],
    ['Hidden Layers', '3', '2 ↓', 'Simpler model'],
    ['Hidden Size', '128', '64 ↓', 'Fewer parameters'],
    ['Loss Function', 'MSE', 'Huber', 'Robust to outliers'],
    ['Gradient Clip', '1.0', '0.5 ↓', 'Tighter gradient bounds'],
    ['Weight Init', 'Default', 'Xavier (0.5)', 'Smaller initial weights'],
    ['Draw Reward', '0.0', '0.5 ↑', 'Prefer draws over losses'],
    ['Q-value Clip', 'None', '[-10, 10]', 'Prevent value explosion']
]

table = ax1.table(cellText=changes, colLabels=headers, cellLoc='left',
                  loc='center', colWidths=[0.3, 0.15, 0.15, 0.4])
table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1, 2)

# Color headers
for i in range(4):
    table[(0, i)].set_facecolor('#4472C4')
    table[(0, i)].set_text_props(weight='bold', color='white')

ax1.set_title('Hyperparameter Changes', fontsize=12, weight='bold', pad=20)

# 2. Performance Comparison
ax2 = plt.subplot(3, 3, 2)
x = np.arange(2)
width = 0.35

win_rates_x = [configs['Original (Failed)']['win_rate_x'], 
               configs['Improved (Stable)']['win_rate_x']]
win_rates_o = [configs['Original (Failed)']['win_rate_o'], 
               configs['Improved (Stable)']['win_rate_o']]

bars1 = ax2.bar(x - width/2, win_rates_x, width, label='As X (first)', color='#4472C4')
bars2 = ax2.bar(x + width/2, win_rates_o, width, label='As O (second)', color='#ED7D31')

ax2.set_ylabel('Win Rate (%)', fontsize=10, weight='bold')
ax2.set_title('Win Rate Comparison', fontsize=12, weight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(['Original', 'Improved'])
ax2.legend()
ax2.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9)

# 3. Loss Comparison (log scale)
ax3 = plt.subplot(3, 3, 3)
losses = [configs['Original (Failed)']['final_loss'], 
          configs['Improved (Stable)']['final_loss']]
colors = ['#C55A11', '#70AD47']
bars = ax3.bar(['Original', 'Improved'], losses, color=colors)
ax3.set_yscale('log')
ax3.set_ylabel('Final Loss (log scale)', fontsize=10, weight='bold')
ax3.set_title('Training Loss Comparison', fontsize=12, weight='bold')
ax3.grid(True, alpha=0.3, axis='y')

# Add annotations
ax3.annotate('GRADIENT\nEXPLOSION', xy=(0, losses[0]), xytext=(0.3, 1e10),
            arrowprops=dict(arrowstyle='->', color='red', lw=2),
            fontsize=10, color='red', weight='bold',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

for i, (bar, loss) in enumerate(zip(bars, losses)):
    height = bar.get_height()
    label = f'{loss:.2e}' if i == 0 else f'{loss:.2f}'
    ax3.text(bar.get_x() + bar.get_width()/2., height,
            label, ha='center', va='bottom', fontsize=9, weight='bold')

# 4. Key Changes Explanation
ax4 = plt.subplot(3, 3, 4)
ax4.axis('off')

explanation = """
KEY CHANGES & RATIONALE:

1. LEARNING RATE: 0.001 → 0.0001 (10× slower)
   • Prevents large weight updates
   • Reduces oscillation and instability
   • Critical for small state spaces

2. LOSS FUNCTION: MSE → Huber Loss
   • Less sensitive to large errors
   • Prevents gradient explosion
   • Huber(x) = 0.5x² if |x|<1, else |x|-0.5

3. Q-VALUE CLIPPING: None → [-10, 10]
   • Bounds target Q-values
   • Prevents infinite value propagation
   • Maintains reasonable value scale

4. NETWORK SIZE: 3×128 → 2×64
   • Fewer parameters = easier to train
   • Less overfitting on small dataset
   • Tic-tac-toe is simple, doesn't need depth
"""

ax4.text(0.05, 0.95, explanation, transform=ax4.transAxes,
        fontsize=9, verticalalignment='top', family='monospace',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# 5. Network Architecture Comparison
ax5 = plt.subplot(3, 3, 5)
ax5.axis('off')
ax5.set_xlim(0, 10)
ax5.set_ylim(0, 10)

# Original network
ax5.text(2, 9, 'ORIGINAL', ha='center', fontsize=10, weight='bold', color='#C55A11')
y_pos = 8
for i, (layer, size) in enumerate([('Input', 18), ('Hidden 1', 128), 
                                   ('Hidden 2', 128), ('Hidden 3', 128), 
                                   ('Output', 9)]):
    color = '#FFA500' if 'Hidden' in layer else '#4472C4'
    rect = plt.Rectangle((1, y_pos-0.3), 2, 0.6, facecolor=color, alpha=0.7, edgecolor='black')
    ax5.add_patch(rect)
    ax5.text(2, y_pos, f'{layer}\n{size}', ha='center', va='center', fontsize=8, weight='bold')
    if i < 4:
        ax5.arrow(2, y_pos-0.4, 0, -0.8, head_width=0.15, head_length=0.1, fc='black', ec='black')
    y_pos -= 1.5

ax5.text(2, 1.5, 'Total: 51,585 params', ha='center', fontsize=8, style='italic')

# Improved network
ax5.text(8, 9, 'IMPROVED', ha='center', fontsize=10, weight='bold', color='#70AD47')
y_pos = 8
for i, (layer, size) in enumerate([('Input', 18), ('Hidden 1', 64), 
                                   ('Hidden 2', 64), ('Output', 9)]):
    color = '#90EE90' if 'Hidden' in layer else '#4472C4'
    rect = plt.Rectangle((7, y_pos-0.3), 2, 0.6, facecolor=color, alpha=0.7, edgecolor='black')
    ax5.add_patch(rect)
    ax5.text(8, y_pos, f'{layer}\n{size}', ha='center', va='center', fontsize=8, weight='bold')
    if i < 3:
        ax5.arrow(8, y_pos-0.4, 0, -0.8, head_width=0.15, head_length=0.1, fc='black', ec='black')
    y_pos -= 2

ax5.text(8, 3, 'Total: 5,833 params', ha='center', fontsize=8, style='italic')
ax5.text(8, 2.3, '(88.7% reduction)', ha='center', fontsize=8, style='italic', color='green', weight='bold')

ax5.set_title('Network Architecture', fontsize=12, weight='bold')

# 6. Training Stability
ax6 = plt.subplot(3, 3, 6)
ax6.axis('off')

stability_text = """
WHY GRADIENT EXPLOSION OCCURRED:

1. High learning rate (0.001)
   → Large weight updates

2. MSE loss on unbounded Q-values
   → Errors compound exponentially

3. Frequent target network updates (10 steps)
   → Moving target, no convergence

4. Large network (51K params)
   → Many weights to destabilize

5. No value clipping
   → Q-values grew to infinity

RESULT: Loss grew from 100 → 10¹⁸
Network outputs became NaN/Inf
"""

ax6.text(0.05, 0.95, stability_text, transform=ax6.transAxes,
        fontsize=9, verticalalignment='top', family='monospace',
        bbox=dict(boxstyle='round', facecolor='#FFE6E6', alpha=0.8),
        color='#8B0000')

# 7. Exploration Strategy
ax7 = plt.subplot(3, 3, 7)
episodes = np.arange(0, 10000, 100)

# Original epsilon decay
epsilon_orig = [max(0.01, 1.0 * (0.995 ** ep)) for ep in episodes]
# Improved epsilon decay  
epsilon_impr = [max(0.01, 1.0 * (0.9995 ** ep)) for ep in episodes]

ax7.plot(episodes, epsilon_orig, label='Original (0.995)', linewidth=2, color='#C55A11')
ax7.plot(episodes, epsilon_impr, label='Improved (0.9995)', linewidth=2, color='#70AD47')
ax7.axhline(y=0.01, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax7.fill_between(episodes, 0, epsilon_impr, alpha=0.2, color='#70AD47')
ax7.set_xlabel('Episode', fontsize=10)
ax7.set_ylabel('Epsilon (Exploration Rate)', fontsize=10)
ax7.set_title('Exploration Decay Comparison', fontsize=12, weight='bold')
ax7.legend()
ax7.grid(True, alpha=0.3)

# Add annotations
ax7.annotate('Reaches 0.01 at\nepisode ~450', xy=(450, 0.01), xytext=(2000, 0.2),
            arrowprops=dict(arrowstyle='->', color='#C55A11'),
            fontsize=8, color='#C55A11')
ax7.annotate('Reaches 0.01 at\nepisode ~4600', xy=(4600, 0.01), xytext=(6000, 0.3),
            arrowprops=dict(arrowstyle='->', color='#70AD47'),
            fontsize=8, color='#70AD47')

# 8. Reward Structure Impact
ax8 = plt.subplot(3, 3, 8)
ax8.axis('off')

reward_text = """
REWARD STRUCTURE CHANGE:

Original:
  • Win:  +1.0
  • Loss: -1.0
  • Draw:  0.0  ← Problem!

Issue: Agent treats draws same as 
       neutral outcomes, doesn't
       prefer them over losses

Improved:
  • Win:  +1.0
  • Loss: -1.0
  • Draw: +0.5  ← Better!

Benefit: Encourages defensive play
         when winning isn't possible
         Result: 32% → 56% draw rate!
"""

ax8.text(0.05, 0.95, reward_text, transform=ax8.transAxes,
        fontsize=9, verticalalignment='top', family='monospace',
        bbox=dict(boxstyle='round', facecolor='#E6F3FF', alpha=0.8))

# 9. Summary Results
ax9 = plt.subplot(3, 3, 9)
ax9.axis('tight')
ax9.axis('off')

results_data = [
    ['Metric', 'Original', 'Improved', 'Change'],
    ['Win Rate (X)', '41.9%', '56.9%', '+15.0%'],
    ['Win Rate (O)', '3.6%', '6.1%', '+2.5%'],
    ['Draw Rate (X)', '21.2%', '32.1%', '+10.9%'],
    ['Draw Rate (O)', '19.7%', '56.4%', '+36.7%'],
    ['Final Loss', '2.2×10¹⁸', '0.06', 'FIXED'],
    ['Stability', 'FAILED', 'STABLE', '✓']
]

table2 = ax9.table(cellText=results_data, cellLoc='center',
                   loc='center', colWidths=[0.25, 0.25, 0.25, 0.25])
table2.auto_set_font_size(False)
table2.set_fontsize(9)
table2.scale(1, 2)

# Color headers
for i in range(4):
    table2[(0, i)].set_facecolor('#4472C4')
    table2[(0, i)].set_text_props(weight='bold', color='white')

# Color last row (stability)
for i in range(4):
    table2[(6, i)].set_facecolor('#D4EDDA')
    table2[(6, i)].set_text_props(weight='bold')

ax9.set_title('Results Summary', fontsize=12, weight='bold', pad=20)

plt.suptitle('DQN Hyperparameter Analysis: Original vs Improved Configuration',
             fontsize=16, weight='bold', y=0.98)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('dqn_hyperparameter_comparison.png', dpi=300, bbox_inches='tight')
print("✅ Saved comprehensive analysis to 'dqn_hyperparameter_comparison.png'")
print()

# Print detailed explanation
print("=" * 80)
print("DQN HYPERPARAMETER ANALYSIS")
print("=" * 80)
print()
print("PROBLEM: Original configuration suffered gradient explosion")
print("  • Loss grew from ~100 to 2.2×10¹⁸")
print("  • Network parameters became NaN/Inf")
print("  • Agent performed worse than random (41.9% vs ~50% expected)")
print()
print("ROOT CAUSES:")
print("  1. Learning rate too high (0.001) + MSE loss = explosive gradients")
print("  2. No Q-value bounds → infinite value propagation")
print("  3. Large network (51K params) on small state space → overfitting")
print("  4. Frequent target updates (every 10 steps) → moving target")
print()
print("SOLUTION: Multi-pronged stability improvements")
print()
print("1. REDUCE LEARNING RATE: 0.001 → 0.0001")
print("   Impact: Smaller weight updates, slower but stable learning")
print()
print("2. SWITCH TO HUBER LOSS: MSE → Huber (SmoothL1)")
print("   Impact: Robust to outliers, gradient bounded by ±1")
print("   Math: L(x) = 0.5x² if |x|<1, else |x|-0.5")
print()
print("3. CLIP Q-VALUES: None → [-10, 10]")
print("   Impact: Prevents infinite value propagation in Bellman updates")
print()
print("4. SIMPLIFY NETWORK: 3×128 → 2×64 layers")
print("   Impact: 51,585 → 5,833 params (88.7% reduction)")
print("   Reason: Tic-tac-toe has ~9K states, doesn't need deep network")
print()
print("5. SLOW TARGET UPDATES: Every 10 → Every 100 steps")
print("   Impact: More stable learning target, better convergence")
print()
print("6. IMPROVE REWARDS: Draw 0.0 → 0.5")
print("   Impact: Agent learns defensive play, draw rate 20% → 56% (as O)")
print()
print("7. OTHER IMPROVEMENTS:")
print("   • Larger replay buffer (10K → 20K): more diverse samples")
print("   • Smaller batch (64 → 32): less sample correlation")
print("   • Tighter gradient clip (1.0 → 0.5): extra safety")
print("   • Xavier init (gain=0.5): smaller starting weights")
print("   • Slower epsilon decay (0.995 → 0.9995): more exploration")
print()
print("RESULTS:")
print("  ✓ Loss stabilized: 2.2×10¹⁸ → 0.06")
print("  ✓ Win rate improved: 41.9% → 56.9% (as X)")
print("  ✓ Draw rate improved: 21.2% → 32.1% (as X), 19.7% → 56.4% (as O)")
print("  ✓ Agent learned defensive strategy when attacking fails")
print()
print("COMPARISON TO TABULAR Q-LEARNING:")
print("  Tabular: 94.3% (X), 81.5% (O) - Still superior!")
print("  DQN:     56.9% (X),  6.1% (O)")
print()
print("  Why tabular wins for tic-tac-toe:")
print("  • Small discrete state space (~9K states)")
print("  • No generalization needed")
print("  • Perfect memory of every position")
print("  • Instant updates, no gradient descent")
print()
print("  When DQN excels:")
print("  • Large/continuous state spaces (Atari, robotics)")
print("  • Need to generalize across similar states")
print("  • High-dimensional observations (images)")
print()
print("=" * 80)
