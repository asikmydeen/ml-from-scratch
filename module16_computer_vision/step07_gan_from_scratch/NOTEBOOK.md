# Step 07: Generative Adversarial Network (GAN) from Scratch

## Prerequisites
- Module 01 (neural networks, PyTorch)
- Module 16, Steps 01-06 (CNNs, image generation basics, VAE)

## The Big Idea

A GAN pits two neural networks against each other:

- **Generator** (counterfeiter): takes random noise, tries to produce realistic images
- **Discriminator** (detective): tries to tell real images from fake ones

They compete — the generator gets better at faking, the discriminator gets better at detecting. This adversarial competition drives both to improve until the generator produces images so realistic the discriminator can't tell the difference.

```
Random noise z ──→ [Generator] ──→ Fake image ──→ [Discriminator] ──→ Real or Fake?
                                                         ↑
                              Real image ────────────────┘
```

## Key Concepts

### 1. The Adversarial Game

```
Generator's goal:  Fool the discriminator (make fakes look real)
Discriminator's goal: Catch the fakes (distinguish real from generated)

Round 1: Generator produces garbage → Discriminator easily catches it
Round 2: Generator improves slightly → Discriminator adapts
...
Round N: Generator produces realistic images → Discriminator is confused
```

### 2. GAN Architecture

```
Generator:
  Random noise z (size 100) → Linear → Reshape → ConvTranspose2d → ... → Image (28x28)
  Takes noise IN, produces images OUT

Discriminator:
  Image (28x28) → Conv2d → LeakyReLU → ... → Linear → Sigmoid → P(real)
  Takes images IN, produces probability OUT (0 = fake, 1 = real)
```

### 3. The Minimax Loss

```
min_G max_D [ E[log D(x)] + E[log(1 - D(G(z)))] ]

In English:
- Discriminator wants to maximize: log(D(real)) + log(1 - D(fake))
  = high confidence on reals + high confidence fakes are fake

- Generator wants to minimize: log(1 - D(G(z)))
  = make D think fakes are real
  (In practice, maximize log(D(G(z))) instead — better gradients)
```

### 4. Training Procedure

Each training step:
```
Step 1: Train Discriminator
  - Show it REAL images, label = 1 (or 0.9 for smoothing)
  - Show it FAKE images (from generator), label = 0
  - Update discriminator weights only

Step 2: Train Generator
  - Generate fake images
  - Pass through discriminator
  - Loss = how much discriminator thinks they're REAL
  - Update generator weights only (discriminator frozen)
```

### 5. Mode Collapse

The most common GAN failure:

```
Problem: Generator finds ONE image that fools the discriminator
         and produces ONLY that image forever.

Example: Generator only produces digit "1" because it learned
         that shape fools the discriminator well.

Fixes:
  - Minibatch discrimination
  - Feature matching
  - Wasserstein loss (WGAN)
  - Spectral normalization
```

### 6. Training Instability

GANs are notoriously hard to train:

| Problem | Solution |
|---|---|
| Mode collapse | WGAN, minibatch discrimination |
| Vanishing gradients | Use log(D(G(z))) instead of log(1-D(G(z))) |
| Discriminator too strong | Reduce D learning rate, fewer D steps |
| Generator too strong | More D steps per G step |
| Oscillation | Label smoothing (real=0.9), noise in labels |

Tips that help:
- Use **LeakyReLU** in discriminator (not ReLU)
- Use **BatchNorm** in generator
- Use **Adam** with lr=0.0002, betas=(0.5, 0.999)
- **Tanh** output in generator (range [-1, 1])

### 7. GAN Variants

| Variant | Key Innovation |
|---|---|
| **DCGAN** | Convolutional layers (the standard architecture) |
| **WGAN** | Wasserstein distance instead of BCE (more stable) |
| **WGAN-GP** | Gradient penalty for Lipschitz constraint |
| **StyleGAN** | Style mixing, progressive growing (photorealistic faces) |
| **CycleGAN** | Unpaired image-to-image translation (horse↔zebra) |
| **Pix2Pix** | Paired image translation (sketch→photo) |
| **ProGAN** | Progressive growing from low to high resolution |
| **BigGAN** | Scaled up with large batches and class conditioning |

### 8. Generative Models Compared

| | GAN | VAE | Diffusion |
|---|---|---|---|
| **Quality** | Sharp, realistic | Slightly blurry | Very sharp |
| **Diversity** | Mode collapse risk | Good coverage | Excellent |
| **Training** | Unstable | Stable | Stable but slow |
| **Speed** | Fast generation | Fast | Slow (many steps) |
| **Theory** | Game theory | Probabilistic | Score matching |
| **Best for** | Faces (StyleGAN) | Latent spaces | General generation |

## Code Walkthrough

**File:** `gan_from_scratch.py`

1. **1D GAN Demo**: Generator learns a Gaussian distribution (simplest possible GAN)
2. **DCGAN Architecture**: Convolutional generator + discriminator for MNIST
3. **Training Loop**: Alternating D and G updates with loss tracking
4. **MNIST Training**: Generate handwritten digits with ASCII visualization
5. **Mode Collapse Demo**: Intentionally trigger and observe mode collapse
6. **Latent Interpolation**: Smooth transitions between generated images

## How to Run

```bash
cd ~/learning/ml-from-scratch/module16_computer_vision/step07_gan_from_scratch
python gan_from_scratch.py
```

Requires: `pip install torch torchvision`

## Exercises

### Exercise 1: WGAN
Replace BCE loss with Wasserstein loss: D_loss = D(fake) - D(real), G_loss = -D(fake). Remove sigmoid from discriminator. Add gradient penalty. Does training stabilize?

### Exercise 2: Conditional GAN
Add class labels: Generator takes (z, label), Discriminator takes (image, label). Now you can say "generate a 7." Concatenate one-hot label to inputs.

### Exercise 3: Training Balance
Try different ratios of D:G training steps (1:1, 3:1, 5:1). What happens when D is too strong? Too weak?

### Exercise 4: Latent Space Size
Try z dimensions: 2, 10, 100, 500. How does output quality change? Is bigger always better?

### Exercise 5: Label Smoothing
Try real labels of 1.0 vs 0.9 vs 0.8. How does smoothing affect training stability and output quality?

## Key Takeaway

GANs generate sharp, realistic images through adversarial competition between a generator and discriminator. They're powerful but notoriously hard to train — mode collapse, vanishing gradients, and training instability are constant challenges. Modern variants (WGAN, StyleGAN) address many of these issues. GANs dominated image generation until diffusion models arrived, and they remain important for specific applications like face generation and image translation.
