# Step 01: Why Gradients Matter

## Prerequisites
- Basic algebra (what a function is, what "slope" means)
- Python basics (variables, loops, print)

## The Big Idea

Imagine you're blindfolded on a hilly landscape and you want to find the **lowest point**. You can't see, but you **can feel the slope** under your feet.

- Ground slopes **down to the left** → move left
- Ground slopes **down to the right** → move right
- Ground is **flat** → you might be at the bottom

That "slope" is the **gradient**. Training a neural network is exactly this process — finding the lowest point of a "loss landscape" by following gradients downhill.

## Key Concepts

### 1. Loss Function

A **loss function** measures "how wrong" your model is. Lower = better.

```
L(w) = (w - 3)²
```

This is a simple parabola. The minimum is at `w = 3` where `L = 0`.

### 2. Gradient (Derivative)

The **gradient** tells you the slope at any point. For our function:

```
dL/dw = 2(w - 3)
```

| If w is... | Gradient is... | Meaning |
|---|---|---|
| `w = 10` | `+14` (positive) | Loss increases if w increases → move w **down** |
| `w = 1` | `-4` (negative) | Loss increases if w decreases → move w **up** |
| `w = 3` | `0` | Flat → at the minimum |

### 3. Gradient Descent

The update rule is one line:

```
w = w - learning_rate * gradient
```

- **Subtract** because we move **opposite** to the gradient (downhill)
- **Learning rate** controls step size (too big = overshoot, too small = slow)

### 4. Learning Rate Intuition

| Learning Rate | Behavior |
|---|---|
| `0.01` | Very slow convergence, many steps needed |
| `0.1` | Good balance — steady convergence |
| `1.0` | **Diverges!** Steps are too big, bounces around |
| `0.5` | Oscillates between two points forever |

## Code Walkthrough

**File:** `why_gradients.py`

The code does exactly this:
1. Defines `loss(w) = (w - 3)²` and its gradient `2(w - 3)`
2. Starts at `w = 10` (far from the answer)
3. Repeats 20 times: compute gradient, update `w = w - 0.1 * gradient`
4. Watches `w` converge toward `3.0`

Key output to observe:
- **Step 0**: `w=10.0`, loss=49 — very wrong
- **Step 19**: `w=3.1`, loss=0.01 — almost perfect
- The gradient shrinks as we approach the minimum (natural deceleration)

## How to Run

```bash
cd ~/learning/ml-from-scratch/module1_foundations/step01_why_gradients
python why_gradients.py
```

## Exercises

Try these modifications to build intuition:

### Exercise 1: Learning Rate Sensitivity
Edit `why_gradients.py`, change `learning_rate = 0.1` to these values and observe:
- `learning_rate = 0.01` — What happens? How many steps to converge?
- `learning_rate = 0.5` — What happens? (Hint: watch the w values)
- `learning_rate = 1.0` — What happens? Why?

### Exercise 2: Different Starting Point
Change `w = 10.0` to `w = -5.0`. Does it still find the minimum?

### Exercise 3: Different Loss Function
Change the loss to `L(w) = (w - 7)² + 2`. What minimum does it find?
(You'll need to update the gradient too: `dL/dw = 2(w - 7)`)

### Exercise 4: Two Parameters
Add a second parameter `b`. Loss = `(w - 3)² + (b + 1)²`.
Gradient for w: `2(w-3)`. Gradient for b: `2(b+1)`.
Update both in the loop. Where do they converge?

## Key Takeaway

**Gradient descent is the entire foundation of how neural networks learn.** Everything else — backpropagation, Adam optimizer, learning rate schedules — is refinement of this one idea: measure the slope, step downhill.
