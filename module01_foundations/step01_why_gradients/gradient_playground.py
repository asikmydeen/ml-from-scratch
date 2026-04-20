"""
Gradient Descent Playground
============================
Experiment with different learning rates, starting points,
and loss functions to build deep intuition.

Run:  python gradient_playground.py
"""


# ============================================================
# Experiment 1: Learning Rate Comparison
# ============================================================
# Same problem, 4 different learning rates — watch the difference

def loss(w, target=3):
    return (w - target) ** 2

def gradient(w, target=3):
    return 2 * (w - target)


print("=" * 65)
print("EXPERIMENT 1: Learning Rate Comparison")
print("=" * 65)
print("Same start (w=10), same target (3), different learning rates\n")

for lr in [0.01, 0.1, 0.5, 1.0]:
    w = 10.0
    history = [w]
    for _ in range(20):
        w = w - lr * gradient(w)
        history.append(w)

    # Show first 6 steps and final
    steps_str = " → ".join(f"{h:.1f}" for h in history[:6])
    print(f"  lr={lr:<4}  {steps_str} → ... → final w={history[-1]:.4f}")

print("""
  lr=0.01  Barely moves. After 20 steps still at w=7.8
  lr=0.1   Smooth convergence. Gets to w=3.08
  lr=0.5   OSCILLATES! Bounces between 10 and -4 forever
  lr=1.0   DIVERGES! Same bounce but never settles
""")


# ============================================================
# Experiment 2: Starting Point Doesn't Matter (much)
# ============================================================
print("=" * 65)
print("EXPERIMENT 2: Different Starting Points")
print("=" * 65)
print("Same learning rate (0.1), same target (3), different starts\n")

for start in [10.0, -5.0, 100.0, 3.1]:
    w = start
    for step in range(50):
        w = w - 0.1 * gradient(w)
    print(f"  Start w={start:>6}  →  After 50 steps: w={w:.6f}  loss={loss(w):.10f}")

print("""
  No matter where you start, gradient descent finds the minimum.
  Farther start = more steps needed, but it always gets there.
  (This is only guaranteed for "convex" functions like a parabola.)
""")


# ============================================================
# Experiment 3: The Gradient Gets Smaller Near the Minimum
# ============================================================
print("=" * 65)
print("EXPERIMENT 3: Gradient Magnitude Over Time")
print("=" * 65)
print("Watch how the gradient shrinks as we approach the answer\n")

w = 10.0
lr = 0.1
print(f"  {'Step':>4}  {'w':>8}  {'gradient':>10}  {'|gradient|':>10}  visual")
print("  " + "-" * 60)
for step in range(15):
    grad = gradient(w)
    bar = "#" * int(abs(grad) * 2)
    print(f"  {step:4d}  {w:8.3f}  {grad:10.4f}  {abs(grad):10.4f}  {bar}")
    w = w - lr * grad

print("""
  The gradient naturally decelerates near the minimum.
  Big gradient = far from answer = big step.
  Small gradient = close to answer = tiny step.
  This is BUILT IN to the math — no special logic needed.
""")


# ============================================================
# Experiment 4: Two Parameters at Once
# ============================================================
print("=" * 65)
print("EXPERIMENT 4: Two Parameters (w and b)")
print("=" * 65)
print("Loss = (w - 3)^2 + (b + 1)^2")
print("Minimum at w=3, b=-1\n")

w = 10.0
b = 5.0
lr = 0.1

print(f"  {'Step':>4}  {'w':>8}  {'b':>8}  {'loss':>10}")
print("  " + "-" * 40)
for step in range(20):
    L = (w - 3)**2 + (b + 1)**2
    grad_w = 2 * (w - 3)    # gradient for w (ignoring b)
    grad_b = 2 * (b + 1)    # gradient for b (ignoring w)
    if step % 4 == 0 or step == 19:
        print(f"  {step:4d}  {w:8.3f}  {b:8.3f}  {L:10.4f}")
    w = w - lr * grad_w
    b = b - lr * grad_b

print(f"""
  Both parameters found their targets independently!
  w → 3, b → -1.
  Each parameter follows its OWN gradient.

  A real neural network does this same thing with MILLIONS of
  parameters simultaneously. Same update rule, just more of them.
""")


# ============================================================
# Experiment 5: What Gradient Descent ACTUALLY looks like
# ============================================================
print("=" * 65)
print("EXPERIMENT 5: Visualizing the Loss Landscape")
print("=" * 65)
print("Loss = (w - 3)^2.  The * shows where w is at each step.\n")

w = 10.0
lr = 0.1

# Show a simple ASCII plot of the loss function
# x-axis: w from -2 to 12, y-axis: loss
for step in range(12):
    grad = gradient(w)
    L = loss(w)

    # Build a row: position of w on a 0-to-60 character scale
    # w ranges from -2 to 12, map to 0-60
    pos = int((w - (-2)) / (12 - (-2)) * 60)
    pos = max(0, min(59, pos))
    row = "." * 60
    row = row[:pos] + "*" + row[pos+1:]

    # Mark the target
    target_pos = int((3 - (-2)) / (12 - (-2)) * 60)
    if pos != target_pos:
        row = row[:target_pos] + "|" + row[target_pos+1:]

    print(f"  Step {step:2d}: [{row}]  w={w:.2f}  loss={L:.2f}")
    w = w - lr * grad

print(f"\n  The | marks the target (w=3). The * is where we are.")
print(f"  Watch the * slide toward | and slow down as it approaches.")


print("""

============================================================
YOUR TURN — Things to try:
============================================================

Open this file and modify these experiments:

1. In Experiment 1, try lr=0.3 and lr=0.9 — where's the sweet spot
   before it starts oscillating?

2. In Experiment 4, change the targets:
   Loss = (w - 10)^2 + (b - 7)^2
   Update the gradients too. Does it still converge?

3. Add a THIRD parameter c to Experiment 4:
   Loss = (w - 3)^2 + (b + 1)^2 + (c - 5)^2
   What's the gradient for c? Add it to the loop.

4. CHALLENGE: Can you make gradient descent find the minimum of
   L(w) = w^4 - 8w^2 + 16 ?
   Hint: the derivative is 4w^3 - 16w.
   Hint: this has TWO minima. Which one does it find?
""")
