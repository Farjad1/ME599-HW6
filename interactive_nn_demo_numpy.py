"""
Interactive Neural Network Visualization (NumPy-only version)
Demonstrates how a simple 2-layer network processes data
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


class SimpleNetwork:
    """Simple 2-layer network for visualization using only NumPy"""
    def __init__(self, input_size=4, hidden_size=4, output_size=2):
        # Initialize weights randomly
        self.W1 = np.random.randn(hidden_size, input_size) * 0.5
        self.b1 = np.zeros(hidden_size)
        self.W2 = np.random.randn(output_size, hidden_size) * 0.5
        self.b2 = np.zeros(output_size)
        
    def relu(self, x):
        """ReLU activation function"""
        return np.maximum(0, x)
    
    def forward(self, x, return_hidden=False):
        """Forward pass through network"""
        # Layer 1
        z1 = self.W1 @ x + self.b1
        a1 = self.relu(z1)
        
        # Layer 2
        z2 = self.W2 @ a1 + self.b2
        
        if return_hidden:
            return z2, a1
        return z2


def visualize_network_structure():
    """Visualize the network architecture"""
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Layer positions
    input_x = 1
    hidden_x = 5
    output_x = 9
    
    # Node positions
    input_y = [2, 4, 6, 8]
    hidden_y = [2, 4, 6, 8]
    output_y = [4, 6]
    
    # Draw input layer
    for i, y in enumerate(input_y):
        circle = Circle((input_x, y), 0.3, color='lightblue', ec='black', lw=2)
        ax.add_patch(circle)
        ax.text(input_x - 1.2, y, f'x{i+1}', fontsize=12, ha='center', va='center')
    
    # Draw hidden layer
    for i, y in enumerate(hidden_y):
        circle = Circle((hidden_x, y), 0.3, color='lightgreen', ec='black', lw=2)
        ax.add_patch(circle)
        ax.text(hidden_x, y, f'h{i+1}', fontsize=10, ha='center', va='center')
    
    # Draw output layer
    for i, y in enumerate(output_y):
        circle = Circle((output_x, y), 0.3, color='lightcoral', ec='black', lw=2)
        ax.add_patch(circle)
        ax.text(output_x + 1.2, y, f'Q{i+1}', fontsize=12, ha='center', va='center')
    
    # Draw connections (sample, not all)
    for iy in input_y:
        for hy in hidden_y:
            ax.plot([input_x + 0.3, hidden_x - 0.3], [iy, hy], 'k-', alpha=0.3, lw=0.5)
    
    for hy in hidden_y:
        for oy in output_y:
            ax.plot([hidden_x + 0.3, output_x - 0.3], [hy, oy], 'k-', alpha=0.3, lw=0.5)
    
    # Labels
    ax.text(input_x, 0.5, 'Input Layer\n(State)', fontsize=14, ha='center', weight='bold')
    ax.text(hidden_x, 0.5, 'Hidden Layer\n(ReLU)', fontsize=14, ha='center', weight='bold')
    ax.text(output_x, 0.5, 'Output Layer\n(Q-values)', fontsize=14, ha='center', weight='bold')
    
    # Add equations
    ax.text(3, 9.5, r'$h = ReLU(W_1 \cdot x + b_1)$', fontsize=12, bbox=dict(boxstyle='round', facecolor='wheat'))
    ax.text(7, 9.5, r'$Q = W_2 \cdot h + b_2$', fontsize=12, bbox=dict(boxstyle='round', facecolor='wheat'))
    
    plt.title('Neural Network Architecture', fontsize=16, weight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('network_architecture.png', dpi=150, bbox_inches='tight')
    print("✓ Network architecture saved as 'network_architecture.png'")
    plt.show()


def demonstrate_forward_pass():
    """Show actual computation through network"""
    print("\n" + "="*60)
    print("FORWARD PASS DEMONSTRATION")
    print("="*60)
    
    # Create a simple network
    net = SimpleNetwork(input_size=4, hidden_size=4, output_size=2)
    
    # Example input (CartPole state)
    state = np.array([0.1, -0.2, 0.05, 0.15])
    print(f"\nInput (State): {state}")
    print("  [cart_pos, cart_vel, pole_angle, pole_vel]")
    
    print(f"\nLayer 1 Weights shape: {net.W1.shape}")
    print(f"Layer 1 Bias shape: {net.b1.shape}")
    
    # Manual computation of layer 1
    z1 = net.W1 @ state + net.b1
    a1 = np.maximum(0, z1)  # ReLU
    
    print(f"\nLayer 1 Pre-activation (z1 = W1·x + b1):")
    print(f"  {z1}")
    print(f"\nLayer 1 Post-activation (a1 = ReLU(z1)):")
    print(f"  {a1}")
    
    # Manual computation of layer 2
    z2 = net.W2 @ a1 + net.b2
    
    print(f"\nOutput (Q-values):")
    print(f"  Q(left)  = {z2[0]:.4f}")
    print(f"  Q(right) = {z2[1]:.4f}")
    
    # Verify with network's forward pass
    output = net.forward(state)
    print(f"\nVerification (network.forward()):")
    print(f"  {output}")
    
    # Determine action
    action = np.argmax(output)
    print(f"\nBest action: {'LEFT' if action == 0 else 'RIGHT'}")


def visualize_activation_functions():
    """Compare different activation functions"""
    x = np.linspace(-3, 3, 1000)
    
    # Activation functions
    relu = np.maximum(0, x)
    sigmoid = 1 / (1 + np.exp(-x))
    tanh = np.tanh(x)
    leaky_relu = np.maximum(0.1 * x, x)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # ReLU
    axes[0, 0].plot(x, relu, 'b-', linewidth=2)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_title('ReLU: f(x) = max(0, x)', fontsize=12, weight='bold')
    axes[0, 0].axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    axes[0, 0].axvline(x=0, color='k', linestyle='-', linewidth=0.5)
    axes[0, 0].set_ylabel('Output', fontsize=11)
    
    # Sigmoid
    axes[0, 1].plot(x, sigmoid, 'g-', linewidth=2)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_title('Sigmoid: f(x) = 1/(1+e^-x)', fontsize=12, weight='bold')
    axes[0, 1].axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    axes[0, 1].axvline(x=0, color='k', linestyle='-', linewidth=0.5)
    
    # Tanh
    axes[1, 0].plot(x, tanh, 'r-', linewidth=2)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_title('Tanh: f(x) = (e^x - e^-x)/(e^x + e^-x)', fontsize=12, weight='bold')
    axes[1, 0].axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    axes[1, 0].axvline(x=0, color='k', linestyle='-', linewidth=0.5)
    axes[1, 0].set_xlabel('Input', fontsize=11)
    axes[1, 0].set_ylabel('Output', fontsize=11)
    
    # Leaky ReLU
    axes[1, 1].plot(x, leaky_relu, 'm-', linewidth=2)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_title('Leaky ReLU: f(x) = max(0.1x, x)', fontsize=12, weight='bold')
    axes[1, 1].axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    axes[1, 1].axvline(x=0, color='k', linestyle='-', linewidth=0.5)
    axes[1, 1].set_xlabel('Input', fontsize=11)
    
    plt.suptitle('Common Activation Functions', fontsize=16, weight='bold')
    plt.tight_layout()
    plt.savefig('activation_functions.png', dpi=150, bbox_inches='tight')
    print("✓ Activation functions saved as 'activation_functions.png'")
    plt.show()


def demonstrate_gradient_descent():
    """Visualize gradient descent optimization"""
    print("\n" + "="*60)
    print("GRADIENT DESCENT DEMONSTRATION")
    print("="*60)
    
    # Simple quadratic function: f(x) = (x - 3)^2 + 2
    def f(x):
        return (x - 3)**2 + 2
    
    def df(x):  # Derivative
        return 2 * (x - 3)
    
    # Starting point
    x = 0.0
    learning_rate = 0.1
    history = [x]
    
    print(f"\nOptimizing f(x) = (x - 3)² + 2")
    print(f"Starting at x = {x:.4f}")
    print(f"Learning rate = {learning_rate}")
    print(f"\nTarget: x = 3 (minimum)")
    
    # Perform gradient descent
    for i in range(20):
        gradient = df(x)
        x = x - learning_rate * gradient
        history.append(x)
        if i < 5 or i % 5 == 0:
            print(f"Step {i+1:2d}: x = {x:.4f}, f(x) = {f(x):.4f}, gradient = {gradient:.4f}")
    
    # Visualize
    x_range = np.linspace(-1, 6, 1000)
    y_range = f(x_range)
    
    plt.figure(figsize=(12, 6))
    
    # Plot function
    plt.plot(x_range, y_range, 'b-', linewidth=2, label='f(x) = (x-3)² + 2')
    
    # Plot optimization path
    for i in range(len(history) - 1):
        plt.plot([history[i], history[i+1]], [f(history[i]), f(history[i+1])], 
                'ro-', markersize=8, alpha=0.6)
    
    # Mark start and end
    plt.plot(history[0], f(history[0]), 'go', markersize=15, label='Start', zorder=5)
    plt.plot(history[-1], f(history[-1]), 'r*', markersize=20, label='End', zorder=5)
    plt.plot(3, 2, 'y^', markersize=15, label='Minimum', zorder=5)
    
    plt.xlabel('x', fontsize=12)
    plt.ylabel('f(x)', fontsize=12)
    plt.title('Gradient Descent Optimization', fontsize=14, weight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('gradient_descent.png', dpi=150, bbox_inches='tight')
    print("✓ Gradient descent plot saved as 'gradient_descent.png'")
    plt.show()


def demonstrate_q_learning():
    """Show Q-value updates"""
    print("\n" + "="*60)
    print("Q-LEARNING UPDATE DEMONSTRATION")
    print("="*60)
    
    # Create network
    net = SimpleNetwork(input_size=4, hidden_size=4, output_size=2)
    
    # Example experience
    state = np.array([0.1, -0.2, 0.05, 0.15])
    action = 1  # right
    reward = 1.0
    next_state = np.array([0.12, -0.15, 0.04, 0.12])
    gamma = 0.99
    learning_rate = 0.01
    
    print(f"\nExperience:")
    print(f"  State:      {state}")
    print(f"  Action:     {action} (right)")
    print(f"  Reward:     {reward}")
    print(f"  Next State: {next_state}")
    
    # Current Q-values
    q_values = net.forward(state)
    current_q = q_values[action]
    
    print(f"\nCurrent Q-values: {q_values}")
    print(f"Q(state, right) = {current_q:.4f}")
    
    # Target Q-value
    next_q_values = net.forward(next_state)
    max_next_q = np.max(next_q_values)
    target_q = reward + gamma * max_next_q
    
    print(f"\nTarget Calculation:")
    print(f"  Next Q-values: {next_q_values}")
    print(f"  max Q(next_state) = {max_next_q:.4f}")
    print(f"  Target = {reward} + {gamma} × {max_next_q:.4f} = {target_q:.4f}")
    
    # Compute loss
    loss = (current_q - target_q) ** 2
    print(f"\nLoss = (Q - Target)² = ({current_q:.4f} - {target_q:.4f})² = {loss:.6f}")
    
    # Simple gradient descent update (simplified, not full backprop)
    # In reality, backpropagation would update all weights
    # This is just for demonstration
    td_error = target_q - current_q
    print(f"\nTD Error = Target - Current = {td_error:.4f}")
    print(f"Interpretation: Q-value is too {'low' if td_error > 0 else 'high'}")
    
    # Simulate update (in practice, backprop updates all layers)
    print(f"\nIn real training, backpropagation would:")
    print(f"  1. Compute gradients through all layers")
    print(f"  2. Update W1, b1, W2, b2 to reduce loss")
    print(f"  3. Move Q(state, action) closer to target")


if __name__ == "__main__":
    print("\n" + "🧠 " * 20)
    print("INTERACTIVE NEURAL NETWORK DEMONSTRATIONS (NumPy Edition)")
    print("🧠 " * 20)
    
    # 1. Network structure
    print("\n1. Visualizing network architecture...")
    visualize_network_structure()
    
    # 2. Forward pass
    demonstrate_forward_pass()
    
    # 3. Activation functions
    print("\n2. Comparing activation functions...")
    visualize_activation_functions()
    
    # 4. Gradient descent
    print("\n3. Demonstrating gradient descent...")
    demonstrate_gradient_descent()
    
    # 5. Q-learning update
    print("\n4. Demonstrating Q-learning update...")
    demonstrate_q_learning()
    
    print("\n" + "="*60)
    print("✅ All demonstrations complete!")
    print("📊 Check the saved images for visualizations:")
    print("   - network_architecture.png")
    print("   - activation_functions.png")
    print("   - gradient_descent.png")
    print("="*60 + "\n")
