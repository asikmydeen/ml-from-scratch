"""
CNN from Scratch - Convolutional Neural Networks Explained and Implemented

This script demonstrates:
1. Manual 2D convolution with NumPy (understand the operation)
2. A CNN built in PyTorch (2 conv layers + 2 FC layers)
3. Training on CIFAR-10
4. Visualization of learned first-layer filters

Requirements: torch, torchvision, numpy
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import time

# ==============================================================================
# PART 1: Manual Convolution with NumPy
# ==============================================================================
# Let's implement convolution from scratch to understand exactly what happens.

def manual_conv2d(image, kernel, stride=1, padding=0):
    """
    Perform 2D convolution manually using NumPy.

    Args:
        image: 2D numpy array (H, W)
        kernel: 2D numpy array (kH, kW) - the filter
        stride: how many pixels to move the filter each step
        padding: how many zeros to add around the border

    Returns:
        2D numpy array - the feature map (convolution output)
    """
    # Add padding (zeros around the border)
    if padding > 0:
        image = np.pad(image, padding, mode='constant', constant_values=0)

    img_h, img_w = image.shape
    ker_h, ker_w = kernel.shape

    # Calculate output dimensions
    out_h = (img_h - ker_h) // stride + 1
    out_w = (img_w - ker_w) // stride + 1

    # Initialize output
    output = np.zeros((out_h, out_w))

    # Slide the kernel across the image
    for i in range(out_h):
        for j in range(out_w):
            # Extract the region of the image under the kernel
            region = image[
                i * stride : i * stride + ker_h,
                j * stride : j * stride + ker_w
            ]
            # Element-wise multiply and sum (dot product)
            output[i, j] = np.sum(region * kernel)

    return output


def demonstrate_convolution():
    """Show convolution step by step with a small example."""
    print("=" * 70)
    print("PART 1: Manual 2D Convolution with NumPy")
    print("=" * 70)

    # Create a simple 6x6 image with a vertical edge
    image = np.array([
        [0, 0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1, 1],
    ], dtype=np.float32)

    print("\nInput image (6x6) - vertical edge in the middle:")
    print(image)

    # Vertical edge detection kernel
    vertical_edge_kernel = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1],
    ], dtype=np.float32)

    print("\nVertical edge detection kernel (3x3):")
    print(vertical_edge_kernel)

    # Apply convolution
    output = manual_conv2d(image, vertical_edge_kernel, stride=1, padding=0)
    print(f"\nConvolution output ({output.shape[0]}x{output.shape[1]}):")
    print(output)
    print("Notice: high values where the vertical edge is detected!")

    # Horizontal edge detection
    horizontal_edge_kernel = np.array([
        [-1, -1, -1],
        [ 0,  0,  0],
        [ 1,  1,  1],
    ], dtype=np.float32)

    # Create image with horizontal edge
    image_h = np.array([
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1],
    ], dtype=np.float32)

    output_h = manual_conv2d(image_h, horizontal_edge_kernel, stride=1, padding=0)
    print(f"\nHorizontal edge image convolved with horizontal edge kernel:")
    print(output_h)
    print("High values along the horizontal edge!")

    # Show effect of stride and padding
    print("\n--- Effect of Stride ---")
    output_s2 = manual_conv2d(image, vertical_edge_kernel, stride=2, padding=0)
    print(f"Stride 1 output size: {manual_conv2d(image, vertical_edge_kernel, stride=1).shape}")
    print(f"Stride 2 output size: {output_s2.shape}")

    print("\n--- Effect of Padding ---")
    output_p1 = manual_conv2d(image, vertical_edge_kernel, stride=1, padding=1)
    print(f"No padding output size: {manual_conv2d(image, vertical_edge_kernel, stride=1).shape}")
    print(f"Padding=1 output size: {output_p1.shape}")
    print("With padding=1 and 3x3 kernel, output size = input size!")

    # Parameter comparison
    print("\n--- Parameter Comparison ---")
    img_size = 32
    channels = 3
    fc_params = img_size * img_size * channels * 1000  # FC layer with 1000 neurons
    conv_params = 3 * 3 * channels * 32 + 32  # 32 3x3 filters + biases
    print(f"Fully connected (32x32x3 -> 1000): {fc_params:,} parameters")
    print(f"Convolutional (3x3, 3->32 filters):  {conv_params:,} parameters")
    print(f"Ratio: {fc_params / conv_params:.0f}x fewer parameters with convolution!")


# ==============================================================================
# PART 2: PyTorch CNN for CIFAR-10
# ==============================================================================

class SimpleCNN(nn.Module):
    """
    A simple CNN with 2 convolutional layers and 2 fully connected layers.

    Architecture:
        Conv1 (3->32, 3x3) -> ReLU -> MaxPool(2x2)
        Conv2 (32->64, 3x3) -> ReLU -> MaxPool(2x2)
        Flatten -> FC1 (64*8*8 -> 128) -> ReLU -> FC2 (128 -> 10)

    Input: 32x32x3 (CIFAR-10 images)
    Output: 10 class scores
    """

    def __init__(self):
        super(SimpleCNN, self).__init__()

        # Convolutional layers
        # Conv1: 3 input channels (RGB), 32 output channels, 3x3 kernel, padding=1
        # After conv1: 32x32x32, after pool: 16x16x32
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)

        # Conv2: 32 input channels, 64 output channels, 3x3 kernel, padding=1
        # After conv2: 16x16x64, after pool: 8x8x64
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)

        # Pooling layer (reused, no learnable parameters)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Fully connected layers
        # Input: 32x32 -> Conv1(pad=1): 32x32 -> Pool: 16x16 -> Conv2(pad=1): 16x16 -> Pool: 8x8
        # Flatten: 8*8*64 = 4096
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, 10)

        # Activation
        self.relu = nn.ReLU()

    def forward(self, x):
        # Conv block 1: Conv -> ReLU -> Pool
        x = self.pool(self.relu(self.conv1(x)))  # 32x32x3 -> 16x16x32

        # Conv block 2: Conv -> ReLU -> Pool
        x = self.pool(self.relu(self.conv2(x)))  # 16x16x32 -> 8x8x64

        # Flatten for FC layers
        x = x.view(x.size(0), -1)  # (batch, 64*8*8) = (batch, 4096)

        # FC layers
        x = self.relu(self.fc1(x))  # (batch, 128)
        x = self.fc2(x)             # (batch, 10) - raw scores (logits)

        return x


def count_parameters(model):
    """Count total trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_cnn():
    """Train the CNN on CIFAR-10 and show results."""
    print("\n" + "=" * 70)
    print("PART 2: Training a CNN on CIFAR-10")
    print("=" * 70)

    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    # CIFAR-10 class names
    classes = ('airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck')

    # Data transforms
    # Training: augmentation + normalization
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),  # CIFAR-10 mean
                             (0.2470, 0.2435, 0.2616)),  # CIFAR-10 std
    ])

    # Test: just normalization (no augmentation!)
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    # Download CIFAR-10
    print("\nDownloading CIFAR-10 dataset...")
    data_dir = './data'
    trainset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform_train
    )
    testset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform_test
    )

    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=128, shuffle=True, num_workers=2
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=128, shuffle=False, num_workers=2
    )

    print(f"Training samples: {len(trainset):,}")
    print(f"Test samples: {len(testset):,}")
    print(f"Classes: {classes}")

    # Create model
    model = SimpleCNN().to(device)

    # Show architecture and parameter count
    print(f"\nModel Architecture:")
    print(model)
    print(f"\nTotal trainable parameters: {count_parameters(model):,}")

    # Break down parameters by layer
    print("\nParameter breakdown:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"  {name:20s} -> {param.numel():>8,} params  (shape: {list(param.shape)})")

    # Compare with fully connected equivalent
    fc_params = 32 * 32 * 3 * 128 + 128 * 10  # naive FC: input->128->10
    print(f"\nComparison: a naive FC network (input->128->10) would have "
          f"{fc_params:,} params just in first layer")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    num_epochs = 10
    print(f"\nTraining for {num_epochs} epochs...")
    print("-" * 60)

    train_losses = []
    test_accuracies = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        start_time = time.time()

        for batch_idx, (inputs, labels) in enumerate(trainloader):
            inputs, labels = inputs.to(device), labels.to(device)

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            # Backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Track statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        # Calculate epoch metrics
        epoch_loss = running_loss / len(trainloader)
        train_acc = 100.0 * correct / total
        train_losses.append(epoch_loss)

        # Evaluate on test set
        model.eval()
        test_correct = 0
        test_total = 0

        with torch.no_grad():
            for inputs, labels in testloader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                test_total += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()

        test_acc = 100.0 * test_correct / test_total
        test_accuracies.append(test_acc)
        elapsed = time.time() - start_time

        print(f"Epoch {epoch+1:2d}/{num_epochs} | "
              f"Loss: {epoch_loss:.4f} | "
              f"Train Acc: {train_acc:.1f}% | "
              f"Test Acc: {test_acc:.1f}% | "
              f"Time: {elapsed:.1f}s")

    print("-" * 60)
    print(f"Final Test Accuracy: {test_accuracies[-1]:.1f}%")

    # Per-class accuracy
    print("\nPer-class accuracy:")
    class_correct = [0] * 10
    class_total = [0] * 10

    model.eval()
    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            for i in range(labels.size(0)):
                label = labels[i].item()
                class_correct[label] += (predicted[i] == label).item()
                class_total[label] += 1

    for i in range(10):
        acc = 100 * class_correct[i] / class_total[i]
        print(f"  {classes[i]:12s}: {acc:.1f}%")

    return model, device


# ==============================================================================
# PART 3: Visualize Learned Filters
# ==============================================================================

def visualize_filters(model, device):
    """Extract and display the learned first-layer convolutional filters."""
    print("\n" + "=" * 70)
    print("PART 3: Visualizing Learned First-Layer Filters")
    print("=" * 70)

    # Get first conv layer weights
    # Shape: (out_channels, in_channels, kernel_h, kernel_w) = (32, 3, 3, 3)
    filters = model.conv1.weight.data.cpu().numpy()

    print(f"\nFirst layer filter shape: {filters.shape}")
    print(f"  {filters.shape[0]} filters, each {filters.shape[2]}x{filters.shape[3]}, "
          f"{filters.shape[1]} channels (RGB)")

    # Normalize filters to [0, 1] for display
    f_min = filters.min()
    f_max = filters.max()
    filters_norm = (filters - f_min) / (f_max - f_min + 1e-8)

    # Display as ASCII art (since we might not have a display)
    print("\nFirst 8 filters (showing average across RGB channels):")
    print("Each filter is 3x3. Values shown as characters: ' .:-=+*#@'")
    print("(Low activation = space, High activation = @)")

    chars = " .:-=+*#@"

    for f_idx in range(min(8, filters.shape[0])):
        # Average across RGB channels for visualization
        f = filters_norm[f_idx].mean(axis=0)  # (3, 3)

        print(f"\n  Filter {f_idx}:")
        for row in range(3):
            line = "    "
            for col in range(3):
                char_idx = int(f[row, col] * (len(chars) - 1))
                char_idx = min(char_idx, len(chars) - 1)
                line += chars[char_idx] + " "
            print(line)

    # Show raw filter values for first 4 filters
    print("\nRaw values for first 4 filters (averaged across RGB):")
    for f_idx in range(min(4, filters.shape[0])):
        f = filters[f_idx].mean(axis=0)  # Average RGB
        print(f"\n  Filter {f_idx}:")
        for row in range(3):
            vals = "    "
            for col in range(3):
                vals += f"{f[row, col]:+.3f} "
            print(vals)

    # Analyze what types of filters were learned
    print("\n" + "-" * 40)
    print("Filter Analysis:")
    print("-" * 40)

    for f_idx in range(min(8, filters.shape[0])):
        f = filters[f_idx].mean(axis=0)  # Average RGB channels

        # Check for edge detectors
        h_grad = f[2, :].mean() - f[0, :].mean()  # vertical gradient
        v_grad = f[:, 2].mean() - f[:, 0].mean()  # horizontal gradient
        center_surround = f[1, 1] - (f.sum() - f[1, 1]) / 8  # center vs surround

        description = f"  Filter {f_idx}: "
        if abs(h_grad) > 0.1:
            description += f"horizontal edge detector (gradient: {h_grad:+.3f})"
        elif abs(v_grad) > 0.1:
            description += f"vertical edge detector (gradient: {v_grad:+.3f})"
        elif abs(center_surround) > 0.1:
            description += f"center-surround (blob detector: {center_surround:+.3f})"
        else:
            description += f"texture/pattern detector"

        print(description)

    # Show feature map for a sample image
    print("\n" + "-" * 40)
    print("Feature Maps for a Sample Image:")
    print("-" * 40)

    # Load a test image
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=False, transform=transform
    )

    classes = ('airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck')

    # Get first image
    img, label = testset[0]
    img_batch = img.unsqueeze(0).to(device)

    print(f"\nSample image class: {classes[label]}")

    # Get first conv layer output
    model.eval()
    with torch.no_grad():
        # Get intermediate output after first conv + ReLU
        conv1_out = model.relu(model.conv1(img_batch))

    conv1_out = conv1_out.cpu().numpy()[0]  # (32, 32, 32)
    print(f"Feature map shape after conv1: {conv1_out.shape}")
    print(f"  {conv1_out.shape[0]} feature maps, each {conv1_out.shape[1]}x{conv1_out.shape[2]}")

    # Show activation statistics for first 8 feature maps
    print("\nActivation statistics (first 8 feature maps):")
    for i in range(min(8, conv1_out.shape[0])):
        fm = conv1_out[i]
        active_pct = (fm > 0).mean() * 100  # % of non-zero activations (after ReLU)
        print(f"  Map {i}: min={fm.min():.3f}, max={fm.max():.3f}, "
              f"mean={fm.mean():.3f}, active={active_pct:.0f}%")


# ==============================================================================
# PART 4: Understanding the Size Math
# ==============================================================================

def size_calculations():
    """Walk through how feature map sizes change through the network."""
    print("\n" + "=" * 70)
    print("PART 4: Feature Map Size Calculations")
    print("=" * 70)

    print("""
    Formula: output_size = (input_size - kernel_size + 2 * padding) / stride + 1

    Our CNN architecture (CIFAR-10 input: 32x32x3):

    Layer              | Input Size     | Operation           | Output Size
    -------------------|----------------|---------------------|----------------
    Input              |                |                     | 32 x 32 x 3
    Conv1 (3x3, p=1)  | 32 x 32 x 3   | (32-3+2*1)/1 + 1=32| 32 x 32 x 32
    ReLU               | 32 x 32 x 32  | element-wise        | 32 x 32 x 32
    MaxPool (2x2)      | 32 x 32 x 32  | 32/2 = 16          | 16 x 16 x 32
    Conv2 (3x3, p=1)   | 16 x 16 x 32  | (16-3+2*1)/1 + 1=16| 16 x 16 x 64
    ReLU               | 16 x 16 x 64  | element-wise        | 16 x 16 x 64
    MaxPool (2x2)      | 16 x 16 x 64  | 16/2 = 8           | 8 x 8 x 64
    Flatten            | 8 x 8 x 64    | reshape             | 4096
    FC1                | 4096           | linear              | 128
    ReLU               | 128            | element-wise        | 128
    FC2                | 128            | linear              | 10

    Total feature maps through the network:
    3 --> 32 --> 32 --> 64 --> 64 --> 4096 --> 128 --> 10

    Spatial dimensions:
    32x32 --> 32x32 --> 16x16 --> 16x16 --> 8x8 --> (flat) --> (flat) --> (flat)
    """)

    # Verify with PyTorch
    print("Verifying with PyTorch:")
    model = SimpleCNN()
    x = torch.randn(1, 3, 32, 32)

    # Step through each layer
    out = model.conv1(x)
    print(f"  After conv1:    {list(out.shape)}")
    out = model.relu(out)
    out = model.pool(out)
    print(f"  After pool1:    {list(out.shape)}")
    out = model.conv2(out)
    print(f"  After conv2:    {list(out.shape)}")
    out = model.relu(out)
    out = model.pool(out)
    print(f"  After pool2:    {list(out.shape)}")
    out = out.view(out.size(0), -1)
    print(f"  After flatten:  {list(out.shape)}")
    out = model.fc1(out)
    print(f"  After fc1:      {list(out.shape)}")
    out = model.relu(out)
    out = model.fc2(out)
    print(f"  After fc2:      {list(out.shape)}")


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    print("CNN FROM SCRATCH")
    print("=" * 70)
    print("This script demonstrates convolutional neural networks step by step.")
    print()

    # Part 1: Manual convolution
    demonstrate_convolution()

    # Part 4: Size calculations (before training, for understanding)
    size_calculations()

    # Part 2: Train the CNN
    model, device = train_cnn()

    # Part 3: Visualize what was learned
    visualize_filters(model, device)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
    Key takeaways:

    1. Convolution = sliding a small filter across the image, computing
       dot products at each position. This preserves spatial structure.

    2. CNNs have VASTLY fewer parameters than FC networks for image tasks
       because the same filter is shared across all spatial positions.

    3. Pooling reduces spatial dimensions, providing some translation
       invariance and reducing computation.

    4. The first layer learns simple features (edges, color blobs).
       Deeper layers learn more complex patterns (textures, parts, objects).

    5. A simple 2-layer CNN can reach ~70-75% accuracy on CIFAR-10.
       Deeper architectures (ResNet, EfficientNet) reach 95%+.
    """)
