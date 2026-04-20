# Step 04: Tensors and NumPy

## Prerequisites
- Completed Steps 01-03 (gradient descent, autograd, neural network)
- Basic Python (lists, loops, functions)

## The Big Idea

So far, our neural network computed everything one number at a time -- scalar by scalar. That works, but it is **painfully slow**. Real neural networks process millions of operations per training step. Computing them one at a time in Python loops would take hours where matrix operations take seconds.

The solution is **tensors** -- multi-dimensional arrays of numbers. A scalar is a 0D tensor, a vector is 1D, a matrix is 2D, and higher dimensions go from there. NumPy gives us tensors and **vectorized operations** that run in optimized C code instead of Python loops. This single change can make code 100x faster.

This step bridges the gap between our educational scalar autograd and the matrix-based computation that real ML frameworks use. By the end, you will rewrite the MLP from Step 03 using matrix multiplies -- the same approach PyTorch and TensorFlow use internally.

## Key Concepts

### 1. What is a Tensor?

A tensor is just a multi-dimensional array of numbers. The **rank** (number of dimensions) determines the type:

```
Rank 0 — Scalar:     42
                      Just a single number.

Rank 1 — Vector:     [1, 2, 3]
                      A list of numbers. Shape: (3,)

Rank 2 — Matrix:     [[1, 2, 3],
                       [4, 5, 6]]
                      A grid of numbers. Shape: (2, 3) = 2 rows, 3 columns.

Rank 3 — 3D Tensor:  [[[1, 2], [3, 4]],
                       [[5, 6], [7, 8]]]
                      A "cube" of numbers. Shape: (2, 2, 2).
```

In ML, you see specific shapes constantly:

| Shape | What it represents |
|---|---|
| `(784,)` | A single MNIST image (28x28 flattened) |
| `(32, 784)` | A batch of 32 MNIST images |
| `(32, 128)` | Batch of 32 samples, each with 128 features |
| `(32, 10)` | Batch of 32 predictions for 10 classes |
| `(batch, seq_len, d_model)` | Transformer input: batch of sequences |

### 2. NumPy Basics

NumPy is Python's standard library for numerical computation. The core object is `np.ndarray`:

```python
import numpy as np

# Create arrays
a = np.array([1, 2, 3])              # From a list
b = np.zeros((3, 4))                  # 3x4 matrix of zeros
c = np.random.randn(3, 4)            # 3x4 matrix, random normal
d = np.arange(12).reshape(3, 4)      # 0..11 reshaped to 3x4
```

Key attributes:
- `.shape` -- dimensions, e.g. `(3, 4)`
- `.dtype` -- data type, e.g. `float64`
- `.ndim` -- number of dimensions
- `.size` -- total number of elements

### 3. Vectorized Operations vs Loops

This is the single most important concept in this step. Compare:

```python
# SLOW: Python loop (interpreted, one element at a time)
result = []
for i in range(1000000):
    result.append(a[i] * b[i] + c[i])

# FAST: Vectorized (compiled C code, operates on entire array)
result = a * b + c
```

The vectorized version is not just shorter -- it is **100-1000x faster**. NumPy delegates the loop to compiled C/Fortran code that processes data in bulk, uses CPU SIMD instructions, and avoids Python's per-element overhead.

**Rule of thumb**: If you are writing a `for` loop over array elements in NumPy, you are probably doing it wrong.

### 4. Broadcasting

Broadcasting is how NumPy handles operations between arrays of different shapes. Instead of requiring exact shape matches, it "stretches" smaller arrays to match larger ones:

```
Array A: shape (3, 4)       Array B: shape (4,)

    [[1, 2, 3, 4],              [10, 20, 30, 40]
     [5, 6, 7, 8],
     [9, 0, 1, 2]]

A + B:
    [[11, 22, 33, 44],     ← B gets "broadcast" across each row
     [15, 26, 37, 48],
     [19, 20, 31, 42]]
```

Broadcasting rules:
1. Align shapes from the right
2. Dimensions match if they are equal or one of them is 1
3. Missing dimensions are treated as 1

```
(3, 4) + (4,)    → OK:  (4,) broadcasts to (3, 4)
(3, 4) + (3, 1)  → OK:  (3, 1) broadcasts to (3, 4)
(3, 4) + (3,)    → ERROR: trailing dimensions 4 and 3 don't match
```

This matters enormously in ML -- adding a bias vector to a batch of outputs is a broadcast operation.

### 5. Matrix Multiplication (The Heart of Neural Networks)

A single neuron computes: `output = w1*x1 + w2*x2 + ... + wn*xn + b`

That is a **dot product**: `output = w . x + b`

A full layer of neurons computes ALL dot products at once using **matrix multiplication**:

```
Input x: shape (n_inputs,)          e.g. (3,)
Weights W: shape (n_outputs, n_inputs)  e.g. (4, 3)
Bias b: shape (n_outputs,)          e.g. (4,)

Layer output = W @ x + b            shape: (4,)
```

For a BATCH of inputs:

```
Input X: shape (batch, n_inputs)         e.g. (32, 3)
Weights W: shape (n_inputs, n_outputs)   e.g. (3, 4)  (transposed convention)
Bias b: shape (n_outputs,)               e.g. (4,)

Batch output = X @ W + b                 shape: (32, 4)
```

One matrix multiply replaces `batch * n_inputs * n_outputs` scalar multiplications. This is why GPUs (which excel at matrix math) are so important for ML.

### 6. Reshape and Transpose

Reshape changes the shape without changing the data:

```python
a = np.arange(12)          # [0, 1, 2, ..., 11], shape (12,)
b = a.reshape(3, 4)        # 3x4 matrix, same data
c = a.reshape(2, 2, 3)     # 2x2x3 tensor, same data
```

Transpose swaps dimensions:

```python
W = np.random.randn(4, 3)  # shape (4, 3)
W.T                         # shape (3, 4) — rows become columns
```

Both are used constantly: reshaping images from 28x28 to 784, transposing weight matrices for the backward pass, reshaping batches.

### 7. Why This Matters for ML

The entire forward pass of a neural network is a chain of matrix multiplies and element-wise operations:

```
Input X (batch, 784)
  → X @ W1 + b1          (batch, 128)    [matrix multiply + broadcast add]
  → relu(...)             (batch, 128)    [element-wise]
  → ... @ W2 + b2         (batch, 10)     [matrix multiply + broadcast add]
  → softmax(...)           (batch, 10)     [element-wise]
```

No Python loops. No scalar operations. Everything flows through optimized matrix operations. This is why NumPy (and later PyTorch/TensorFlow) can train networks on millions of data points.

## Code Walkthrough

**Files:**
- `tensors_basics.py` -- Create tensors, operations, broadcasting demos, loop vs vectorized speed comparison
- `matrix_neural_network.py` -- Rewrite the MLP from step03 using NumPy matrix operations

### tensors_basics.py

Walks through creating arrays of different ranks, shows shape/dtype, demonstrates element-wise operations, broadcasting with concrete examples, and finishes with a speed benchmark: doing 1 million multiply-and-adds with a Python loop vs a single NumPy call. Expect 100x+ speedup.

### matrix_neural_network.py

Reimplements the same 3-input, [4, 4, 1] MLP from Step 03 but using matrix multiplies instead of our `Value` class. The forward pass becomes three lines of `X @ W + b` plus activation. The backward pass manually computes gradients using matrix calculus. Training on the same 4 examples should produce similar results -- but the code is cleaner and much faster.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module01_foundations/step04_tensors_and_numpy/
python tensors_basics.py
python matrix_neural_network.py
```

## Exercises

### Exercise 1: Shape Prediction
Without running the code, predict the output shape of each operation:
```python
a = np.random.randn(5, 3)
b = np.random.randn(3, 7)
c = np.random.randn(7,)
result = a @ b + c   # Shape?
```
Then verify by running it.

### Exercise 2: Broadcasting Challenge
Create a matrix of shape (4, 3) and a vector of shape (4, 1). Add them. What shape is the result? Now try with a vector of shape (3,). What happens?

### Exercise 3: Speed Test
Increase the array size in the speed comparison to 10 million elements. Does the speedup ratio change? Try it with different operations (addition, division, np.exp).

### Exercise 4: Wider Network
Modify `matrix_neural_network.py` to use a [16, 16, 1] architecture. Does it train faster? Count the parameters.

### Exercise 5: Batch Training
Modify `matrix_neural_network.py` to pass all 4 training examples through the network in one matrix multiply (batch size 4) instead of looping over them one at a time. This is how real training works.

## Key Takeaway

Tensors and vectorized operations are the computational backbone of all machine learning. By replacing scalar loops with matrix operations, we get 100x+ speedups and code that maps directly to how GPUs process data. The forward pass of ANY neural network -- from a tiny MLP to GPT-4 -- is fundamentally a sequence of matrix multiplications and element-wise nonlinearities.
