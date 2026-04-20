"""
The simplest autograd demo: two knobs trying to hit a target.
No math jargon. Just knobs, predictions, and nudging.
"""
import sys
sys.path.insert(0, '.')
from autograd import Value

# === THE SETUP ===
# Two knobs. We want their product to equal 10.
target = 10.0

w1 = Value(3.0)   # knob 1, starting at 3
w2 = Value(2.0)   # knob 2, starting at 2

print("GOAL: find w1 and w2 such that w1 * w2 = 10")
print(f"Starting: w1={w1.data}, w2={w2.data}, prediction={w1.data * w2.data}")
print()

learning_rate = 0.01

for step in range(30):
    # Reset gradients from last step
    w1.grad = 0.0
    w2.grad = 0.0

    # FORWARD: make a prediction
    prediction = w1 * w2

    # How wrong are we?
    error = prediction - target
    loss = error ** 2

    # BACKWARD: the engine figures out which way to nudge each knob
    loss.backward()

    # What the engine told us:
    if step < 5 or step % 5 == 0 or step == 29:
        print(f"Step {step:2d}: w1={w1.data:6.3f}  w2={w2.data:6.3f}  "
              f"prediction={prediction.data:6.3f}  loss={loss.data:7.3f}  "
              f"nudge_w1={w1.grad:8.3f}  nudge_w2={w2.grad:8.3f}")

    # UPDATE: nudge each knob in the direction that reduces loss
    w1.data -= learning_rate * w1.grad
    w2.data -= learning_rate * w2.grad

print(f"\nFinal: w1={w1.data:.3f} * w2={w2.data:.3f} = {w1.data * w2.data:.3f}")
print(f"Target was: {target}")
print(f"\nThe autograd engine figured out HOW MUCH to nudge each knob,")
print(f"at every step, automatically. We never did any calculus.")
