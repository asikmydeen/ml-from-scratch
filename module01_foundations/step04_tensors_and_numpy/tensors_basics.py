"""
Module 01, Step 04: Tensors and NumPy Basics
=============================================

Tensors are multi-dimensional arrays of numbers. They're the fundamental
data structure in all of machine learning. NumPy gives us fast, vectorized
operations on tensors — replacing slow Python loops with optimized C code.

This script covers:
1. Creating tensors of different ranks (scalar, vector, matrix, 3D)
2. Basic operations (element-wise, dot product, matrix multiply)
3. Broadcasting — how NumPy handles different-shaped arrays
4. Speed comparison: Python loops vs NumPy vectorized operations
"""

import numpy as np
import time

# ===================================================================
# 1. TENSOR BASICS: What are they?
# ===================================================================

print("=" * 60)
print("TENSOR BASICS")
print("=" * 60)

# Rank 0: Scalar — just a number
scalar = np.array(42)
print(f"\nScalar: {scalar}")
print(f"  Shape: {scalar.shape}, Dimensions: {scalar.ndim}, Dtype: {scalar.dtype}")

# Rank 1: Vector — a list of numbers
vector = np.array([1.0, 2.0, 3.0, 4.0])
print(f"\nVector: {vector}")
print(f"  Shape: {vector.shape}, Dimensions: {vector.ndim}, Size: {vector.size}")

# Rank 2: Matrix — a grid of numbers (rows x columns)
matrix = np.array([
    [1, 2, 3],
    [4, 5, 6],
])
print(f"\nMatrix:\n{matrix}")
print(f"  Shape: {matrix.shape}, Dimensions: {matrix.ndim}")
# Shape (2, 3) means: 2 rows, 3 columns

# Rank 3: 3D Tensor — a "cube" of numbers
tensor_3d = np.array([
    [[1, 2], [3, 4]],
    [[5, 6], [7, 8]],
    [[9, 10], [11, 12]],
])
print(f"\n3D Tensor:\n{tensor_3d}")
print(f"  Shape: {tensor_3d.shape}, Dimensions: {tensor_3d.ndim}")
# Shape (3, 2, 2) means: 3 "slices", each with 2 rows and 2 columns

# Common creation functions
print("\n--- Common Creation Functions ---")
print(f"np.zeros((2, 3)):\n{np.zeros((2, 3))}")
print(f"\nnp.ones((3,)): {np.ones((3,))}")
print(f"\nnp.arange(0, 10, 2): {np.arange(0, 10, 2)}")
print(f"\nnp.linspace(0, 1, 5): {np.linspace(0, 1, 5)}")

# Random arrays (used constantly for weight initialization)
np.random.seed(42)
print(f"\nnp.random.randn(2, 3) — normal distribution:")
print(np.random.randn(2, 3))

print(f"\nnp.random.uniform(-1, 1, (2, 3)) — uniform between -1 and 1:")
print(np.random.uniform(-1, 1, (2, 3)))


# ===================================================================
# 2. ELEMENT-WISE OPERATIONS
# ===================================================================

print("\n" + "=" * 60)
print("ELEMENT-WISE OPERATIONS")
print("=" * 60)

a = np.array([1.0, 2.0, 3.0, 4.0])
b = np.array([10.0, 20.0, 30.0, 40.0])

# All of these operate element-by-element
print(f"\na = {a}")
print(f"b = {b}")
print(f"a + b = {a + b}")          # Addition
print(f"a * b = {a * b}")          # Multiplication (NOT matrix multiply)
print(f"a ** 2 = {a ** 2}")        # Power
print(f"np.sqrt(a) = {np.sqrt(a)}")  # Square root
print(f"np.exp(a) = {np.exp(a)}")    # Exponential (used in softmax)
print(f"np.log(a) = {np.log(a)}")    # Log (used in cross-entropy loss)

# Activation functions — element-wise
print("\n--- Activation Functions (element-wise) ---")
x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
print(f"x          = {x}")
print(f"tanh(x)    = {np.tanh(x)}")                     # Squashes to (-1, 1)
print(f"relu(x)    = {np.maximum(0, x)}")                # max(0, x)
print(f"sigmoid(x) = {1 / (1 + np.exp(-x))}")           # Squashes to (0, 1)


# ===================================================================
# 3. DOT PRODUCT AND MATRIX MULTIPLY
# ===================================================================

print("\n" + "=" * 60)
print("DOT PRODUCT AND MATRIX MULTIPLY")
print("=" * 60)

# Dot product: sum of element-wise products
# This is what a SINGLE NEURON computes: w . x
w = np.array([0.5, -0.3, 0.8])
x = np.array([1.0, 2.0, 3.0])
dot = np.dot(w, x)  # = 0.5*1.0 + (-0.3)*2.0 + 0.8*3.0 = 0.5 - 0.6 + 2.4 = 2.3
print(f"\nDot product:")
print(f"  w = {w}")
print(f"  x = {x}")
print(f"  w . x = {dot}")
print(f"  Manual: {w[0]*x[0]} + {w[1]*x[1]} + {w[2]*x[2]} = {w[0]*x[0] + w[1]*x[1] + w[2]*x[2]}")

# Matrix multiply: compute ALL neurons in a layer at once
# A layer with 4 neurons, each taking 3 inputs:
#   Weight matrix W: shape (4, 3) — 4 neurons, 3 weights each
#   Input vector x: shape (3,)
#   Output: shape (4,) — one output per neuron
print(f"\n--- Matrix Multiply (one layer, one input) ---")
W = np.array([
    [0.5, -0.3, 0.8],    # Neuron 1 weights
    [-0.1, 0.7, 0.2],    # Neuron 2 weights
    [0.3, 0.3, -0.5],    # Neuron 3 weights
    [-0.6, 0.1, 0.9],    # Neuron 4 weights
])
x = np.array([1.0, 2.0, 3.0])
b = np.array([0.1, -0.1, 0.0, 0.2])  # biases

output = W @ x + b   # @ is matrix multiply in Python 3.5+
print(f"W shape: {W.shape}")
print(f"x shape: {x.shape}")
print(f"W @ x + b = {output}")
print(f"Output shape: {output.shape}")

# Batch processing: ALL examples through ALL neurons at once
# Batch of 4 examples, each with 3 features:
print(f"\n--- Batch Matrix Multiply (one layer, many inputs) ---")
X = np.array([
    [2.0, 3.0, -1.0],   # Example 1
    [3.0, -1.0, 0.5],   # Example 2
    [0.5, 1.0, 1.0],    # Example 3
    [1.0, 1.0, -1.0],   # Example 4
])
# For batch processing, convention is X @ W.T + b
# X: (batch, n_inputs), W.T: (n_inputs, n_outputs)
output_batch = X @ W.T + b   # shape: (4, 4) — 4 examples, 4 neurons each
print(f"X shape:      {X.shape}  (batch_size=4, n_inputs=3)")
print(f"W.T shape:    {W.T.shape}  (n_inputs=3, n_neurons=4)")
print(f"Output shape: {output_batch.shape}  (batch_size=4, n_neurons=4)")
print(f"Output:\n{output_batch}")
print("Each row = one example's outputs across all 4 neurons")


# ===================================================================
# 4. BROADCASTING
# ===================================================================

print("\n" + "=" * 60)
print("BROADCASTING")
print("=" * 60)

print("""
Broadcasting lets NumPy operate on arrays of different shapes.
It "stretches" smaller arrays to match larger ones — without copying data.
""")

# Example 1: Matrix + Vector (adding bias to every row)
M = np.array([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9],
])
v = np.array([10, 20, 30])

result = M + v
print("Matrix (3, 3) + Vector (3,):")
print(f"M:\n{M}")
print(f"v: {v}")
print(f"M + v:\n{result}")
print("The vector gets added to EACH ROW — this is broadcasting.")

# Example 2: Column vector + Row vector = Matrix
print(f"\n--- Outer Product via Broadcasting ---")
col = np.array([[1], [2], [3]])    # shape (3, 1)
row = np.array([10, 20, 30, 40])   # shape (4,)
outer = col * row
print(f"Column (3, 1) * Row (4,):")
print(f"col:\n{col}")
print(f"row: {row}")
print(f"col * row:\n{outer}")
print(f"Result shape: {outer.shape}")

# Example 3: This is what adding bias does in a neural network
print(f"\n--- Neural Network Bias Addition ---")
batch_output = np.random.randn(4, 3)  # 4 examples, 3 neurons
bias = np.array([0.1, -0.5, 0.3])     # 3 biases (one per neuron)
result = batch_output + bias  # bias broadcasts across the batch dimension
print(f"Batch output shape: {batch_output.shape}")
print(f"Bias shape:         {bias.shape}")
print(f"Result shape:       {result.shape}")
print("Bias (3,) broadcasts to (4, 3) — same bias added to every example")


# ===================================================================
# 5. RESHAPE AND TRANSPOSE
# ===================================================================

print("\n" + "=" * 60)
print("RESHAPE AND TRANSPOSE")
print("=" * 60)

# Reshape: change the shape, keep the data
data = np.arange(12)
print(f"\nOriginal: {data}, shape {data.shape}")

reshaped_2d = data.reshape(3, 4)
print(f"\nReshaped to (3, 4):\n{reshaped_2d}")

reshaped_3d = data.reshape(2, 2, 3)
print(f"\nReshaped to (2, 2, 3):\n{reshaped_3d}")

# -1 means "figure it out automatically"
auto_reshaped = data.reshape(4, -1)  # 12 / 4 = 3 → shape (4, 3)
print(f"\nReshaped to (4, -1):\n{auto_reshaped}")

# Transpose: swap rows and columns
print(f"\n--- Transpose ---")
W = np.array([
    [1, 2, 3],
    [4, 5, 6],
])
print(f"W (2, 3):\n{W}")
print(f"W.T (3, 2):\n{W.T}")
print("Rows become columns and vice versa.")


# ===================================================================
# 6. SPEED COMPARISON: LOOPS vs VECTORIZED
# ===================================================================

print("\n" + "=" * 60)
print("SPEED COMPARISON: Python Loops vs NumPy Vectorized")
print("=" * 60)

N = 1_000_000
print(f"\nTask: multiply two arrays of {N:,} elements and sum the result")
print(f"(This is a dot product — what every neuron computes)\n")

# Create test data
np.random.seed(42)
a_list = list(np.random.randn(N))
b_list = list(np.random.randn(N))
a_np = np.array(a_list)
b_np = np.array(b_list)

# Method 1: Pure Python loop
start = time.time()
result_loop = 0.0
for i in range(N):
    result_loop += a_list[i] * b_list[i]
time_loop = time.time() - start
print(f"Python loop:    {time_loop:.4f}s  result = {result_loop:.6f}")

# Method 2: NumPy vectorized
start = time.time()
result_np = np.dot(a_np, b_np)
time_np = time.time() - start
print(f"NumPy np.dot:   {time_np:.6f}s  result = {result_np:.6f}")

speedup = time_loop / time_np
print(f"\nSpeedup: {speedup:.0f}x faster with NumPy!")
print(f"Results match: {abs(result_loop - result_np) < 1e-6}")

# Method 3: Element-wise multiply then sum
start = time.time()
result_np2 = np.sum(a_np * b_np)
time_np2 = time.time() - start
print(f"\nNumPy a*b+sum:  {time_np2:.6f}s  result = {result_np2:.6f}")

# Matrix multiply benchmark
print(f"\n--- Matrix Multiply Benchmark ---")
M, K, N2 = 256, 512, 128
A = np.random.randn(M, K)
B = np.random.randn(K, N2)

# Loop version (triple nested loop)
start = time.time()
C_loop = np.zeros((M, N2))
for i in range(M):
    for j in range(N2):
        for k in range(K):
            C_loop[i, j] += A[i, k] * B[k, j]
time_loop_mat = time.time() - start
print(f"Loop matmul ({M}x{K}) @ ({K}x{N2}): {time_loop_mat:.3f}s")

# NumPy version
start = time.time()
C_np = A @ B
time_np_mat = time.time() - start
print(f"NumPy matmul:                     {time_np_mat:.6f}s")

speedup_mat = time_loop_mat / time_np_mat
print(f"Speedup: {speedup_mat:.0f}x faster!")
print(f"Results match: {np.allclose(C_loop, C_np)}")

print("""
KEY TAKEAWAYS:
=============
1. TENSORS are multi-dimensional arrays — the universal data structure in ML
2. NumPy provides VECTORIZED operations that are 100-1000x faster than loops
3. BROADCASTING lets you add biases, normalize batches, etc. without loops
4. MATRIX MULTIPLY (@) computes an entire layer of neurons in one operation
5. RESHAPE and TRANSPOSE rearrange data without copying

In the next file (matrix_neural_network.py), we'll rebuild our MLP
from Step 03 using these matrix operations — the same approach
that PyTorch and TensorFlow use internally.
""")
