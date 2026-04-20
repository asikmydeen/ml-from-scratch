# Step 01: Convolutional Neural Networks from Scratch

## Prerequisites
- Understanding of neural networks, layers, and backpropagation (Module 1)
- PyTorch basics (tensors, autograd, nn.Module)
- Basic linear algebra (matrix multiplication)

## The Big Idea

Imagine trying to recognize a cat in a photo using a regular (fully connected) neural network. A tiny 32x32 color image has 32 * 32 * 3 = 3,072 pixels. If your first hidden layer has 1,000 neurons, that is 3,072,000 parameters in just the first layer. A 224x224 image would need over 150 million parameters. This is absurd -- it is slow, overfits immediately, and wastes memory on connections that make no spatial sense.

The fundamental insight behind Convolutional Neural Networks (CNNs) is that images have **local spatial structure**. A pixel is most related to its neighbors -- an edge, a texture, a corner are all local patterns. Instead of connecting every pixel to every neuron, CNNs slide a small filter (say 3x3) across the image, looking for local patterns. The same filter is used everywhere, which means (a) far fewer parameters and (b) the network can find a pattern regardless of where it appears in the image. This is called **translation invariance**.

CNNs learn features hierarchically. The first layer learns simple patterns like edges and color gradients. Deeper layers combine these into textures, then parts (ears, wheels), and finally whole objects (cats, cars). This hierarchy emerges automatically from training -- nobody programs "look for edges." The network discovers that edges are useful for predicting labels, so it learns edge detectors.

## Key Concepts

### 1. Why Fully Connected Networks Fail for Images

A fully connected (FC) layer connects every input to every output. For images, this creates three problems:

```
Problem 1: Parameter explosion
  224 x 224 x 3 = 150,528 input neurons
  First hidden layer with 1000 neurons = 150,528,000 weights
  That is just ONE layer!

Problem 2: No spatial awareness
  FC layers treat pixel (0,0) and pixel (223,223) identically
  They don't know that adjacent pixels are related

Problem 3: No translation invariance
  A cat in the top-left corner looks completely different
  to a cat in the bottom-right corner (different input neurons)
  The network must learn to recognize cats at EVERY position
```

### 2. The Convolution Operation

A convolution slides a small filter (kernel) across the image, computing a dot product at each position:

```
Input Image (5x5):          Filter (3x3):       Output (3x3):
+---+---+---+---+---+       +---+---+---+
| 1 | 0 | 1 | 0 | 1 |      | 1 | 0 | 1 |       Step: place filter at top-left,
+---+---+---+---+---+       +---+---+---+       multiply element-wise, sum
| 0 | 1 | 0 | 1 | 0 |      | 0 | 1 | 0 |
+---+---+---+---+---+       +---+---+---+       Position (0,0):
| 1 | 0 | 1 | 0 | 1 |      | 1 | 0 | 1 |       1*1 + 0*0 + 1*1 +
+---+---+---+---+---+                            0*0 + 1*1 + 0*0 +
| 0 | 1 | 0 | 1 | 0 |                            1*1 + 0*0 + 1*1 = 4
+---+---+---+---+---+
| 1 | 0 | 1 | 0 | 1 |       Slide right, then down...
+---+---+---+---+---+
```

Each filter produces one **feature map** -- a 2D output showing where in the image the pattern was detected. A convolutional layer has many filters (e.g., 32 or 64), each detecting a different pattern.

### 3. Stride and Padding

**Stride** controls how far the filter moves at each step:
- Stride 1: move one pixel at a time (default, keeps spatial resolution)
- Stride 2: move two pixels at a time (halves spatial resolution)

**Padding** adds zeros around the input border:
- "Valid" (no padding): output is smaller than input
- "Same" padding: output is same size as input

```
Output size formula:
  output_size = (input_size - filter_size + 2 * padding) / stride + 1

Example: 32x32 input, 3x3 filter, stride 1, padding 1:
  (32 - 3 + 2*1) / 1 + 1 = 32  (same size!)

Example: 32x32 input, 3x3 filter, stride 2, padding 1:
  (32 - 3 + 2*1) / 2 + 1 = 16  (half size!)
```

### 4. Pooling (Downsampling)

Pooling reduces spatial dimensions, keeping the strongest activations:

```
Max Pooling (2x2, stride 2):

Input (4x4):                Output (2x2):
+---+---+---+---+           +---+---+
| 1 | 3 | 2 | 4 |           | 3 | 4 |   (max of each 2x2 block)
+---+---+---+---+    -->    +---+---+
| 5 | 2 | 1 | 0 |           | 5 | 7 |
+---+---+---+---+           +---+---+
| 0 | 1 | 7 | 3 |
+---+---+---+---+
| 4 | 2 | 0 | 1 |
+---+---+---+---+
```

Benefits of pooling:
- Reduces computation in later layers
- Provides a small degree of translation invariance
- Prevents overfitting by reducing parameters

### 5. Typical CNN Architecture

A CNN stacks convolutional blocks and ends with fully connected layers for classification:

```
Input Image (32x32x3)
    |
[Conv 3x3, 32 filters] --> 32x32x32
    |
[ReLU activation]
    |
[Max Pool 2x2]         --> 16x16x32
    |
[Conv 3x3, 64 filters] --> 16x16x64
    |
[ReLU activation]
    |
[Max Pool 2x2]         --> 8x8x64
    |
[Flatten]              --> 4096-dim vector
    |
[FC layer, 128 units]  --> 128-dim vector
    |
[ReLU]
    |
[FC layer, 10 units]   --> 10 class scores
    |
[Softmax]              --> probabilities
```

### 6. Parameter Sharing and Translation Invariance

A single 3x3 filter has only 9 parameters (plus 1 bias = 10), regardless of image size. The same filter is applied at every spatial position. This means:

```
Parameter comparison for 32x32 input, 32 output features:

Fully connected:  32*32*3 * 32*32*32 = ~100 million parameters
Convolutional:    3*3*3 * 32 = 864 parameters (plus 32 biases)

That is ~100,000x fewer parameters!
```

Because the same filter slides everywhere, a pattern learned at one location works at all locations. An edge detector in the top-left also detects edges in the bottom-right.

### 7. Hierarchical Feature Learning

CNNs learn increasingly abstract features at each layer:

```
Layer 1: Edges, gradients, simple textures
  |-- horizontal edges, vertical edges, diagonal edges
  |-- color blobs, brightness gradients

Layer 2: Combinations of edges = corners, curves, simple shapes
  |-- circles, rectangles, T-junctions

Layer 3: Parts of objects
  |-- eyes, wheels, windows, fur textures

Layer 4+: Whole objects and scenes
  |-- faces, cars, animals, buildings
```

Nobody programs this hierarchy. It emerges because the network learns that recognizing edges helps recognize textures, which helps recognize parts, which helps recognize objects.

## Code Walkthrough

**Files:** `cnn_from_scratch.py`

The code does three things:

1. **NumPy convolution demo**: Implements 2D convolution from scratch to show exactly what the operation does. Creates a simple edge-detection kernel and applies it to a sample image.

2. **PyTorch CNN**: Builds a CNN with 2 convolutional layers (32 and 64 filters) and 2 fully connected layers. Trains on CIFAR-10 (60,000 32x32 color images in 10 classes).

3. **Filter visualization**: After training, extracts and displays the learned first-layer filters, showing that the network discovers edge detectors, color blobs, and texture patterns.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module16_computer_vision/step01_cnn_from_scratch
python cnn_from_scratch.py
```

Training takes roughly 2-5 minutes on GPU. The script will print per-epoch loss and accuracy, then show what the first-layer filters look like.

## Exercises

### Exercise 1: Add More Layers
Add a third convolutional layer with 128 filters. Does accuracy improve? How does training time change?

### Exercise 2: Remove Pooling
Replace max pooling with stride-2 convolutions. Compare accuracy and parameter count. Modern architectures often prefer this approach.

### Exercise 3: Kernel Size Experiment
Change the 3x3 kernels to 5x5. Then try 1x1. How does accuracy change? Why might 3x3 be the sweet spot? (Hint: two 3x3 convolutions have the same receptive field as one 5x5 but fewer parameters.)

### Exercise 4: Batch Normalization
Add `nn.BatchNorm2d` after each convolutional layer (before ReLU). How does it affect training speed and final accuracy?

### Exercise 5: Visualize Feature Maps
Modify the code to save the intermediate feature maps (output of each conv layer) for a single image. What patterns does each layer detect?

## Key Takeaway

CNNs exploit the spatial structure of images by using small, shared filters that slide across the input. This reduces parameters by orders of magnitude compared to fully connected networks, provides translation invariance, and naturally learns hierarchical features -- from edges to objects. Nearly all modern computer vision builds on this foundation.
