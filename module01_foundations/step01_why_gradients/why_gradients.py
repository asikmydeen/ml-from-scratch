"""
Module 1a, Lesson 1: Why Gradients Matter
==========================================

Imagine you're blindfolded on a hilly landscape and you want to find the lowest point.
You can't see, but you CAN feel the slope under your feet.

- If the ground slopes DOWN to the left → move left
- If the ground slopes DOWN to the right → move right
- If it's flat → you might be at the bottom

The "slope" is the GRADIENT. Neural networks learn by following gradients downhill.

Let's see this concretely.
"""

import numpy as np

# ----- A simple function (our "landscape") -----
# Suppose we have a model with ONE parameter: w
# And we want to minimize the loss: L(w) = (w - 3)^2
#
# The minimum is clearly at w=3 (where L=0).
# But pretend we don't know that. Can we FIND it using only gradients?

def loss(w):
    """The function we want to minimize."""
    return (w - 3) ** 2

def gradient_of_loss(w):
    """
    The derivative of L(w) = (w - 3)^2
    Using basic calculus: dL/dw = 2(w - 3)

    This tells us the SLOPE at any point w.
    - If w < 3: gradient is negative → loss decreases as w increases → move right
    - If w > 3: gradient is positive → loss decreases as w decreases → move left
    - If w = 3: gradient is 0 → we're at the minimum
    """
    return 2 * (w - 3)


# ----- Gradient Descent: follow the slope downhill -----
w = 10.0            # Start far from the answer
learning_rate = 0.1  # How big a step to take each time

print("Gradient Descent: Finding the minimum of L(w) = (w-3)^2")
print(f"{'Step':>4}  {'w':>10}  {'loss':>10}  {'gradient':>10}")
print("-" * 50)

for step in range(20):
    L = loss(w)
    grad = gradient_of_loss(w)
    print(f"{step:4d}  {w:10.4f}  {L:10.4f}  {grad:10.4f}")

    # THE KEY LINE: update w by stepping opposite to the gradient
    w = w - learning_rate * grad

print(f"\nFinal w = {w:.6f} (true minimum is at w = 3.0)")
print(f"Final loss = {loss(w):.10f}")

print("""
KEY TAKEAWAYS:
=============
1. The GRADIENT tells us which direction increases the function
2. We move in the OPPOSITE direction (that's the minus sign)
3. The LEARNING RATE controls step size
4. Repeat until convergence

This is ALL that neural network training does — just with millions of parameters
instead of one, and a more complex loss function.

QUESTION TO THINK ABOUT:
What happens if you change the learning_rate to 1.0? To 0.01? Try it!
""")
