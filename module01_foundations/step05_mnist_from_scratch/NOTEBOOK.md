# Step 05: MNIST from Scratch

## Prerequisites
- Completed Step 04 (tensors, NumPy, matrix neural network)
- Understanding of matrix multiply for forward pass
- Understanding of gradients and the training loop

## The Big Idea

MNIST is the "Hello World" of machine learning -- a dataset of 70,000 handwritten digit images (0-9), each 28x28 pixels in grayscale. It is the standard first benchmark: if your network can learn to classify these digits, the core machinery works.

Until now we trained on 4 toy examples. MNIST has 60,000 training images and 10,000 test images. This is where we cross from "toy demos" to "real machine learning." We need new tools: **one-hot encoding** to represent the 10 classes, **softmax** to turn raw outputs into probabilities, and **cross-entropy loss** to measure how wrong those probabilities are.

By the end of this step, you will train a 2-layer MLP that reaches ~97% accuracy on MNIST -- from scratch with NumPy. No PyTorch, no TensorFlow. Just matrix multiplies, gradients, and the training loop you already know.

## Key Concepts

### 1. The MNIST Dataset

Each image is 28x28 = 784 pixels, each pixel a value from 0 (black) to 255 (white).

```
An example "7":            Flattened:
                           [0, 0, 0, ..., 200, 255, 180, ..., 0, 0]
  ............              784 values
  .........##.
  .......###..             Label: 7
  .....###....
  ....##......
  ....##......
  ....##......
```

We flatten each image into a vector of 784 numbers and normalize to [0, 1] by dividing by 255.

| Split | Count | Purpose |
|---|---|---|
| Training | 60,000 | Learn the patterns |
| Test | 10,000 | Evaluate on unseen data |

### 2. One-Hot Encoding

The label "3" needs to be converted to a format the network can predict:

```
Label:    3
One-hot:  [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
           0  1  2  3  4  5  6  7  8  9

Label:    7
One-hot:  [0, 0, 0, 0, 0, 0, 0, 1, 0, 0]
```

The network outputs 10 numbers -- one for each digit class. The one-hot encoding gives us a target to compare against.

### 3. Softmax

The network's raw outputs (called **logits**) are arbitrary numbers. Softmax converts them into **probabilities** that sum to 1:

```
softmax(z_i) = exp(z_i) / sum(exp(z_j) for all j)
```

Example:
```
Logits:        [2.0, 1.0, 0.1]
exp(logits):   [7.39, 2.72, 1.11]
sum:           11.22
Softmax:       [0.659, 0.242, 0.099]  ← probabilities, sum = 1.0
```

The highest logit gets the highest probability. Softmax makes the difference more extreme -- it "sharpens" the distribution.

**Numerical stability trick**: Before computing softmax, subtract the max value from all logits. This prevents `exp(large_number)` from overflowing:
```python
z = z - max(z)  # Shift so max is 0
softmax(z) = exp(z) / sum(exp(z))
```

### 4. Cross-Entropy Loss

Cross-entropy measures how different the predicted probabilities are from the true labels:

```
Loss = -sum(y_true * log(y_pred))
```

Since `y_true` is one-hot (only one element is 1, rest are 0), this simplifies to:

```
Loss = -log(probability of the correct class)
```

| Predicted prob for correct class | Loss |
|---|---|
| 0.99 | 0.01 (very low -- confident and correct) |
| 0.50 | 0.69 (uncertain) |
| 0.01 | 4.61 (very high -- confident and WRONG) |

Cross-entropy penalizes confident wrong predictions much more than uncertain ones. This is a stronger training signal than MSE for classification.

### 5. Network Architecture

```
Input (784) ──→ Hidden Layer (128 neurons, ReLU) ──→ Output Layer (10 neurons, Softmax)
```

| Layer | Shape | Parameters |
|---|---|---|
| Hidden | 784 → 128 | 784 * 128 + 128 = 100,480 |
| Output | 128 → 10 | 128 * 10 + 10 = 1,290 |
| **Total** | | **101,770** |

This is a real model -- 100K parameters. Small by modern standards (GPT-2 has 117M) but powerful enough to classify digits with high accuracy.

### 6. Training Process

```
For each epoch (full pass through the data):
    For each mini-batch of ~64 images:
        1. Forward:  predictions = softmax(relu(X @ W1 + b1) @ W2 + b2)
        2. Loss:     L = cross_entropy(predictions, targets)
        3. Backward:  compute dW1, db1, dW2, db2
        4. Update:   W -= learning_rate * dW

    Evaluate accuracy on test set (not used for training)
```

Mini-batches are important: using all 60,000 examples at once is too memory-intensive, and using 1 example at a time is too noisy. Batches of 64-256 give a good balance.

### 7. Accuracy Tracking

Unlike loss, accuracy is human-interpretable:

```
accuracy = (number of correct predictions) / (total predictions)
```

We always evaluate on the TEST set (data the model never trained on). This tells us if the model **generalizes** vs just memorizing the training data.

## Code Walkthrough

**Files:**
- `load_mnist.py` -- Download MNIST, visualize digits as ASCII art, show data shapes
- `train_mnist.py` -- Full training script with forward/backward pass, accuracy tracking

### load_mnist.py

Downloads the MNIST dataset (using a lightweight approach without heavy dependencies), normalizes pixel values, creates one-hot labels, and displays several digits as ASCII art in the terminal so you can see what the data looks like.

### train_mnist.py

The main event. Builds a 784 -> 128 -> 10 network with ReLU hidden activation and softmax output. Implements cross-entropy loss and full backpropagation with NumPy matrices. Trains for 10 epochs with mini-batches and reports accuracy after each epoch. Should reach ~97% test accuracy.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module01_foundations/step05_mnist_from_scratch/
python load_mnist.py
python train_mnist.py
```

Note: First run will download the MNIST dataset (~11MB). Training takes 1-3 minutes depending on your machine.

## Exercises

### Exercise 1: Architecture Experiments
Try different hidden layer sizes and observe the effect on accuracy:
- `[784, 32, 10]` -- smaller hidden layer
- `[784, 256, 10]` -- larger hidden layer
- `[784, 128, 64, 10]` -- two hidden layers

### Exercise 2: Learning Rate Search
Try learning rates: 0.001, 0.01, 0.1, 0.5. Which gives the best accuracy? Which diverges?

### Exercise 3: Visualize Mistakes
After training, find examples the model gets wrong. Print them as ASCII art. Are they ambiguous even to humans?

### Exercise 4: Confusion Matrix
Count how often each digit is confused with each other digit. Which pairs are most confusing? (Hint: 4/9 and 3/5 are common confusions)

### Exercise 5: Early Stopping
Track test accuracy each epoch. Stop training when accuracy stops improving for 2 consecutive epochs. Does this prevent overfitting?

## Key Takeaway

MNIST proves that the simple framework we built -- matrix multiplies, activation functions, cross-entropy loss, gradient descent -- actually works on real data. A 100K-parameter model reaching 97% accuracy on handwritten digits is the foundation that scales up to modern AI: the same training loop, the same math, just bigger networks and bigger data.
