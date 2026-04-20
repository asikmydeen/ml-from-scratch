# Step 02: Optimizers — From SGD to Adam

## Prerequisites
- Module 01 (gradient descent, training loop)
- Basic understanding of gradients and parameter updates

## The Big Idea

In Module 01, we used the simplest optimizer: Stochastic Gradient Descent (SGD) -- just `w = w - lr * gradient`. This works, but it has problems. It uses the same learning rate for every parameter, even though some parameters need large updates and others need tiny ones. It is noisy, oscillating wildly when the loss landscape has narrow valleys. It can get stuck in flat regions where gradients are tiny.

Modern optimizers solve these problems by being **adaptive** -- they adjust the learning rate for each parameter individually based on the history of gradients. **Momentum** adds a rolling average of past gradients (like a ball rolling downhill gaining speed). **RMSprop** scales learning rates based on how large recent gradients were. **Adam** combines both ideas: momentum for direction, adaptive scaling for step size. This is why Adam is the default optimizer for training transformers and most deep learning models.

Understanding optimizers is not just academic -- choosing the right optimizer and hyperparameters can mean the difference between a model that trains successfully and one that fails to converge.

## Key Concepts

### 1. The Problem with Plain SGD

```
w = w - lr * gradient
```

Issues:
- **Same learning rate for all parameters**: Some weights need big updates, others small
- **Noisy gradients**: Mini-batch gradients are noisy estimates; SGD follows every wiggle
- **Saddle points/flat regions**: When gradients are tiny, SGD barely moves
- **Narrow valleys**: SGD oscillates across the valley instead of moving along it

### 2. SGD with Momentum

Add a "velocity" that accumulates past gradients:

```
velocity = beta * velocity + gradient         (rolling average)
w = w - lr * velocity                         (update with velocity)
```

`beta` is typically 0.9 (90% of previous velocity, 10% new gradient).

Think of a ball rolling downhill:
- On a flat surface: momentum keeps it moving
- Down a consistent slope: it accelerates
- Oscillating directions: momentum cancels out the oscillations

### 3. RMSprop (Adaptive Learning Rates)

Track the average magnitude of recent gradients for each parameter:

```
v = beta * v + (1 - beta) * gradient^2       (running average of squared gradients)
w = w - lr * gradient / sqrt(v + eps)         (scale by inverse of gradient magnitude)
```

Effect:
- Parameters with consistently large gradients get a smaller effective LR
- Parameters with consistently small gradients get a larger effective LR
- This adapts automatically to each parameter's scale

### 4. Adam (Adaptive Moment Estimation)

Adam = Momentum + RMSprop. It tracks two quantities:

```
m = beta1 * m + (1 - beta1) * gradient        (1st moment: mean of gradients)
v = beta2 * v + (1 - beta2) * gradient^2       (2nd moment: mean of squared gradients)

# Bias correction (important for early steps when m,v are still near zero)
m_hat = m / (1 - beta1^t)
v_hat = v / (1 - beta2^t)

w = w - lr * m_hat / (sqrt(v_hat) + eps)
```

Default hyperparameters (almost never need changing):
- `beta1 = 0.9` (momentum decay)
- `beta2 = 0.999` (RMSprop decay)
- `eps = 1e-8` (numerical stability)
- `lr = 0.001` (learning rate -- this one you do tune)

### 5. AdamW (Decoupled Weight Decay)

Standard Adam applies weight decay (L2 regularization) through the gradient, which interacts poorly with the adaptive learning rates. AdamW decouples them:

```
# AdamW: apply weight decay directly to weights, not through gradient
w = w - lr * (m_hat / (sqrt(v_hat) + eps) + weight_decay * w)
```

This is the standard optimizer for transformer training. PyTorch: `torch.optim.AdamW`.

### 6. Why Adam is the Default

| Optimizer | Pros | Cons |
|---|---|---|
| SGD | Simple, good generalization | Slow, needs LR tuning |
| SGD + Momentum | Faster than SGD | Still needs LR tuning |
| Adam | Fast convergence, robust | Higher memory (2x), may overfit |
| AdamW | Adam + proper regularization | Standard for transformers |

For transformers: AdamW with linear warmup + cosine decay is the industry standard.
For CNNs: SGD with momentum sometimes generalizes better.

### 7. Optimizer Memory Cost

Adam stores TWO extra values per parameter (m and v):
```
Model parameters:  N values
Adam state:        2N values (m and v)
Total memory:      3N values (3x the model size)
```

For a 7B parameter model: ~14B extra values = ~56GB extra memory (in fp32). This is why optimizer memory matters for large models.

## Code Walkthrough

**Files:**
- `optimizers_from_scratch.py` -- Implement SGD, SGD+Momentum, Adam from scratch. Train the same network with each, compare convergence.
- `optimizer_comparison.py` -- Use PyTorch optimizers on a harder problem, visualize optimization trajectories on a 2D loss surface.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module03_training_at_scale/step02_optimizers_sgd_to_adam/
python optimizers_from_scratch.py
python optimizer_comparison.py
```

## Exercises

### Exercise 1: Momentum Values
Try beta = 0.0 (no momentum), 0.5, 0.9, 0.99. How does momentum affect convergence speed and oscillation?

### Exercise 2: Adam vs SGD on MNIST
Take the MNIST network from Module 01. Train it with SGD (lr=0.01) vs Adam (lr=0.001). Compare convergence speed and final accuracy.

### Exercise 3: Learning Rate Sensitivity
Train the same model with Adam at lr = 0.0001, 0.001, 0.01, 0.1. How sensitive is Adam to learning rate compared to SGD?

### Exercise 4: Weight Decay
Compare Adam with weight_decay=0 vs 0.01 vs 0.1. Train on MNIST. Does weight decay affect test accuracy?

### Exercise 5: Implement RMSprop
Implement RMSprop from scratch (like Adam but without momentum). Compare with Adam. Where does Adam's momentum term help?

## Key Takeaway

Optimizers determine how model parameters are updated during training. Plain SGD follows the gradient with a fixed step size; Adam adapts the step size per parameter using exponential moving averages of gradients (momentum) and squared gradients (adaptive scaling). Adam converges faster and is more robust to hyperparameter choices, which is why it (specifically AdamW) is the default for training transformers. The tradeoff is 3x memory usage -- a significant consideration for large models.
