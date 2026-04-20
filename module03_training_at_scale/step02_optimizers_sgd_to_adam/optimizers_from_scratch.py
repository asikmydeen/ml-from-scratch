"""
Module 03, Step 02: Optimizers from Scratch
=============================================

Implement SGD, SGD+Momentum, and Adam from scratch.
Train the same network with each and compare convergence.

This demystifies what torch.optim.Adam does under the hood.
"""

import numpy as np
import time


# ===================================================================
# 1. A SIMPLE NETWORK TO OPTIMIZE
# ===================================================================

def create_network(hidden_size=32):
    """Create a simple 2-layer network with random weights."""
    np.random.seed(42)
    params = {
        'W1': np.random.randn(2, hidden_size) * 0.5,
        'b1': np.zeros(hidden_size),
        'W2': np.random.randn(hidden_size, 1) * 0.5,
        'b2': np.zeros(1),
    }
    return params


def forward_backward(params, X, y):
    """
    Forward and backward pass for a 2-layer network.
    Architecture: 2 → hidden → 1 (regression)
    Returns loss and gradients.
    """
    # Forward
    z1 = X @ params['W1'] + params['b1']
    a1 = np.maximum(0, z1)  # ReLU
    z2 = a1 @ params['W2'] + params['b2']
    y_pred = z2

    # MSE Loss
    batch_size = X.shape[0]
    loss = np.mean((y_pred - y) ** 2)

    # Backward
    dz2 = 2 * (y_pred - y) / batch_size
    grads = {
        'W2': a1.T @ dz2,
        'b2': np.sum(dz2, axis=0),
    }
    da1 = dz2 @ params['W2'].T
    dz1 = da1 * (z1 > 0).astype(float)
    grads['W1'] = X.T @ dz1
    grads['b1'] = np.sum(dz1, axis=0)

    return loss, grads


# ===================================================================
# 2. OPTIMIZERS FROM SCRATCH
# ===================================================================

class SGD:
    """
    Stochastic Gradient Descent: the simplest optimizer.

    Update rule: w = w - lr * gradient

    Problems:
    - Same learning rate for all parameters
    - Noisy (follows every gradient wiggle)
    - Slow in flat regions
    """

    def __init__(self, params, lr=0.01):
        self.params = params
        self.lr = lr

    def step(self, grads):
        for key in self.params:
            self.params[key] -= self.lr * grads[key]


class SGDMomentum:
    """
    SGD with Momentum: adds a "velocity" that accumulates past gradients.

    Update rule:
        velocity = beta * velocity + gradient
        w = w - lr * velocity

    Think of a ball rolling downhill:
    - Consistent gradient direction → accelerates (faster convergence)
    - Oscillating gradients → velocity averages them out (smoother path)
    """

    def __init__(self, params, lr=0.01, beta=0.9):
        self.params = params
        self.lr = lr
        self.beta = beta
        # Initialize velocity to zero for each parameter
        self.velocity = {key: np.zeros_like(val) for key, val in params.items()}

    def step(self, grads):
        for key in self.params:
            # Update velocity: weighted average of old velocity and new gradient
            self.velocity[key] = self.beta * self.velocity[key] + grads[key]
            # Update parameters using velocity (not raw gradient)
            self.params[key] -= self.lr * self.velocity[key]


class Adam:
    """
    Adam: Adaptive Moment Estimation.

    Combines momentum (1st moment) with adaptive learning rates (2nd moment).

    Update rule:
        m = beta1 * m + (1 - beta1) * gradient          (momentum)
        v = beta2 * v + (1 - beta2) * gradient^2         (adaptive scaling)
        m_hat = m / (1 - beta1^t)                         (bias correction)
        v_hat = v / (1 - beta2^t)                         (bias correction)
        w = w - lr * m_hat / (sqrt(v_hat) + eps)          (update)

    Why it works:
    - m_hat gives the direction (smoothed gradient, like momentum)
    - v_hat gives the scale (large gradients → smaller steps)
    - Bias correction fixes the initial zero-bias of m and v
    """

    def __init__(self, params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0  # Step counter (for bias correction)

        # Initialize moments to zero
        self.m = {key: np.zeros_like(val) for key, val in params.items()}  # 1st moment
        self.v = {key: np.zeros_like(val) for key, val in params.items()}  # 2nd moment

    def step(self, grads):
        self.t += 1

        for key in self.params:
            # Update 1st moment (mean of gradients)
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grads[key]

            # Update 2nd moment (mean of squared gradients)
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * grads[key] ** 2

            # Bias correction
            # Without this, m and v are biased toward zero in early steps
            # because they're initialized to zero and beta1/beta2 are close to 1
            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)

            # Update parameters
            self.params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ===================================================================
# 3. TRAINING COMPARISON
# ===================================================================

print("=" * 60)
print("OPTIMIZER COMPARISON: SGD vs Momentum vs Adam")
print("=" * 60)

# Generate synthetic data: learn y = sin(x1) + cos(x2)
np.random.seed(42)
n_samples = 500
X_train = np.random.randn(n_samples, 2)
y_train = np.sin(X_train[:, 0:1]) + np.cos(X_train[:, 1:2]) + np.random.randn(n_samples, 1) * 0.1

print(f"\nTask: Learn y = sin(x1) + cos(x2) + noise")
print(f"Data: {n_samples} samples, 2 features")
print(f"Network: 2 → 32 (ReLU) → 1")

# Train with each optimizer
optimizers_config = [
    ("SGD (lr=0.01)", lambda p: SGD(p, lr=0.01)),
    ("SGD+Momentum (lr=0.01, beta=0.9)", lambda p: SGDMomentum(p, lr=0.01, beta=0.9)),
    ("Adam (lr=0.001)", lambda p: Adam(p, lr=0.001)),
]

n_steps = 1000
batch_size = 64
results = {}

for name, opt_factory in optimizers_config:
    # Fresh network for each optimizer (same initialization)
    params = create_network(hidden_size=32)
    optimizer = opt_factory(params)
    losses = []

    start_time = time.time()

    for step in range(n_steps):
        # Random mini-batch
        idx = np.random.choice(n_samples, batch_size, replace=False)
        X_batch = X_train[idx]
        y_batch = y_train[idx]

        # Forward + backward
        loss, grads = forward_backward(params, X_batch, y_batch)
        losses.append(loss)

        # Update
        optimizer.step(grads)

    elapsed = time.time() - start_time
    results[name] = losses

    print(f"\n{name}:")
    print(f"  Initial loss: {losses[0]:.4f}")
    print(f"  Final loss:   {losses[-1]:.4f}")
    print(f"  Time: {elapsed:.3f}s")
    print(f"  Loss at steps 0/100/500/999: "
          f"{losses[0]:.4f} / {losses[100]:.4f} / {losses[500]:.4f} / {losses[-1]:.4f}")

# ===================================================================
# 4. ASCII LOSS CURVE
# ===================================================================

print(f"\n{'=' * 60}")
print("LOSS CURVES (ASCII)")
print("=" * 60)

# Plot all three loss curves as ASCII art
height = 15
width = 60

for name, losses in results.items():
    print(f"\n{name}:")

    # Sample losses to fit width
    sampled = [losses[int(i * len(losses) / width)] for i in range(width)]
    max_loss = max(max(l) for l in results.values())
    min_loss = min(min(l) for l in results.values())
    loss_range = max_loss - min_loss if max_loss > min_loss else 1

    for row in range(height):
        threshold = max_loss - (row / height) * loss_range
        line = "  "
        for val in sampled:
            if val >= threshold:
                line += "#"
            else:
                line += " "
        # Add axis label
        if row == 0:
            line += f"  {max_loss:.3f}"
        elif row == height - 1:
            line += f"  {min_loss:.3f}"
        print(line)
    print("  " + "-" * width)
    print(f"  Step 0{' ' * (width - 12)}Step {n_steps}")


# ===================================================================
# 5. ADAM INTERNALS
# ===================================================================

print(f"\n{'=' * 60}")
print("ADAM INTERNALS: What the optimizer tracks")
print("=" * 60)

# Show what Adam stores
params = create_network(hidden_size=4)
adam = Adam(params, lr=0.001)

# Run a few steps and inspect internal state
for step in range(5):
    idx = np.random.choice(n_samples, 32, replace=False)
    loss, grads = forward_backward(params, X_train[idx], y_train[idx])
    adam.step(grads)

    if step < 3:
        print(f"\nStep {step + 1}:")
        print(f"  Gradient W1[0,:4]:  {grads['W1'][0, :4]}")
        print(f"  m (1st moment):     {adam.m['W1'][0, :4]}")
        print(f"  v (2nd moment):     {adam.v['W1'][0, :4]}")
        m_hat = adam.m['W1'][0, :4] / (1 - adam.beta1 ** adam.t)
        v_hat = adam.v['W1'][0, :4] / (1 - adam.beta2 ** adam.t)
        print(f"  m_hat (corrected):  {m_hat}")
        print(f"  v_hat (corrected):  {v_hat}")
        effective_lr = adam.lr * m_hat / (np.sqrt(v_hat) + adam.eps)
        print(f"  Effective step:     {effective_lr}")

print(f"""
Notice:
  - m (1st moment) smooths out noisy gradients → better direction
  - v (2nd moment) adapts step size per parameter → no manual tuning
  - Bias correction is crucial for early steps (when m,v are near zero)
  - Each parameter gets its own effective learning rate
""")


# ===================================================================
# Summary
# ===================================================================

print(f"""
{'=' * 60}
OPTIMIZER SUMMARY
{'=' * 60}

SGD:          w -= lr * grad
              Simple but slow, same LR for all parameters.

SGD+Momentum: v = beta*v + grad;  w -= lr * v
              Smooths out oscillations, accelerates in consistent directions.

Adam:         m = beta1*m + (1-beta1)*grad         (direction)
              v = beta2*v + (1-beta2)*grad^2        (scale)
              w -= lr * m_hat / (sqrt(v_hat) + eps) (adaptive update)

              Combines momentum + adaptive LR. Fast and robust.

AdamW:        Same as Adam but weight decay is applied directly to weights
              instead of through the gradient. Standard for transformers.

Memory cost:
  SGD:          1x model size
  SGD+Momentum: 2x model size (velocity)
  Adam:         3x model size (m + v)

For a 7B model in fp32:
  SGD:   28 GB
  Adam:  84 GB  (this is why optimizer memory matters!)

Next: Learning rate schedules — how to change LR during training.
""")
