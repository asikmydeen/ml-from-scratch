# Step 04: Image Generation Basics

## Prerequisites
- Neural network fundamentals (loss functions, backpropagation)
- Understanding of CNNs (Step 01)
- Basic probability (distributions, sampling)

## The Big Idea

So far we have used neural networks to **analyze** images -- classify them, detect objects. But can a neural network **create** images? This is the domain of generative models, and the answer is a resounding yes. Two foundational approaches emerged: **GANs** (Generative Adversarial Networks) and **VAEs** (Variational Autoencoders). Both learn to generate new images that look like the training data, but they work in fundamentally different ways.

A VAE learns a compressed representation (latent space) of the data. It encodes images into a small vector, then decodes that vector back into an image. The key trick is making the latent space smooth and continuous -- nearby points produce similar images. This means you can sample random points in latent space and decode them into new, plausible images. You can also interpolate between two images by moving smoothly through latent space.

A GAN takes a completely different approach: two networks compete against each other. The Generator creates fake images from random noise. The Discriminator tries to distinguish real images from fakes. Through this adversarial game, the Generator gets better at fooling the Discriminator, and the Discriminator gets better at catching fakes. When training succeeds, the Generator produces images so realistic that the Discriminator cannot tell them apart from real ones. GANs produce sharper images than VAEs but are notoriously difficult to train. Both approaches laid the groundwork for diffusion models (Module 17), which combine the best of both worlds.

## Key Concepts

### 1. The Latent Space

The core concept shared by all generative models: a compressed, continuous space where images are represented as vectors.

```
Image Space (high-dimensional):        Latent Space (low-dimensional):
  28x28 = 784 dimensions (MNIST)         Typically 2-512 dimensions

  Each pixel is a dimension.             Each dimension captures a
  Most of this space is NOT               meaningful feature:
  valid images (random noise).            - dim 1: digit identity
                                          - dim 2: rotation angle
                                          - dim 3: thickness
                                          - dim 4: slant
                                          - ...

  [Encoder]                              Smooth and continuous:
  Image -----> z (latent vector)          nearby points = similar images
  
  [Decoder]
  z -----> Reconstructed Image
```

### 2. Variational Autoencoder (VAE)

A VAE consists of an encoder that maps images to a distribution in latent space, and a decoder that maps latent vectors back to images:

```
                Encoder                    Decoder
Input x ----> [Neural Net] ----> mu, sigma ----> z ~ N(mu, sigma) ----> [Neural Net] ----> x_hat
  |                                                                                          |
  |                          Reparameterization trick:                                       |
  |                          z = mu + sigma * epsilon                                        |
  |                          epsilon ~ N(0, 1)                                               |
  |                                                                                          |
  +--- Reconstruction Loss: ||x - x_hat||^2 (make output look like input) ------------------+
       + KL Divergence Loss: KL(N(mu, sigma) || N(0, 1)) (keep latent space organized)

Loss = Reconstruction Loss + beta * KL Loss
```

Why the KL divergence term?
- Forces the latent space to be organized (close to standard normal)
- Ensures smooth interpolation (no "holes" in latent space)
- Enables sampling: just draw z ~ N(0, 1) and decode

The **reparameterization trick** makes the random sampling differentiable: instead of sampling z directly (which blocks gradients), compute z = mu + sigma * epsilon where epsilon is sampled from N(0,1). Gradients flow through mu and sigma.

### 3. Generative Adversarial Network (GAN)

Two networks in a minimax game:

```
Random Noise z -----> [Generator G] -----> Fake Image
                                              |
                                              v
                                      [Discriminator D] ----> Real or Fake?
                                              ^
                                              |
Real Images from dataset -----> Real Image ---+

Generator's goal:   Fool D (make D output "Real" for fake images)
Discriminator's goal: Correctly classify Real vs Fake

Loss:
  D wants to maximize: E[log D(real)] + E[log(1 - D(G(z)))]
  G wants to minimize: E[log(1 - D(G(z)))]
  (or equivalently, G maximizes E[log D(G(z))])

Training alternates:
  Step 1: Train D on batch of real + fake images
  Step 2: Train G to fool D
  Repeat...
```

### 4. GAN Training Challenges

GANs are notoriously unstable to train:

```
Mode Collapse:
  Generator finds ONE image that fools D and produces
  only that image (or minor variations).
  
  Example: Trained on digits 0-9, but G only produces "1"s
  because that is the easiest to get right.

  Solutions: Minibatch discrimination, spectral normalization,
             progressive growing, Wasserstein loss

Training Instability:
  If D becomes too strong: G gets no useful gradient signal
  If G becomes too strong: D cannot learn
  
  The balance is delicate -- like a seesaw.

  Solutions: Learning rate tuning, label smoothing,
             two-timescale update rule (TTUR)

Vanishing Gradients:
  When D is confident, log(1 - D(G(z))) saturates
  G receives near-zero gradients

  Solutions: Use -log(D(G(z))) instead (non-saturating loss)
             Wasserstein distance (WGAN)
```

### 5. Progressive Growing and StyleGAN

Key innovations that made GANs produce photorealistic images:

```
Progressive Growing (ProGAN, 2018):
  Start training at 4x4 resolution
  Gradually add layers for 8x8, 16x16, ..., 1024x1024
  Each resolution trains on the previous resolution's output
  
  4x4 --> 8x8 --> 16x16 --> 32x32 --> ... --> 1024x1024
  (stabilizes training by learning coarse-to-fine)

StyleGAN (2019):
  Instead of feeding noise directly to G:
  
  Noise z --> [Mapping Network] --> w (style vector)
                                     |
                    +----------------+
                    |     |     |    |
                    v     v     v    v
              [Layer 1] [Layer 2] ... [Layer N]   (AdaIN at each layer)
  
  Each layer receives the style vector via Adaptive Instance Normalization
  Early layers: coarse features (face shape, pose)
  Later layers: fine details (hair texture, eye color)
  
  Result: unprecedented control over generated faces
```

### 6. VAE vs GAN Comparison

| Aspect | VAE | GAN |
|--------|-----|-----|
| Training | Stable, straightforward | Unstable, requires careful tuning |
| Image quality | Blurry (MSE loss averages) | Sharp, realistic |
| Latent space | Smooth, well-organized | Not guaranteed to be smooth |
| Diversity | Good (no mode collapse) | Risk of mode collapse |
| Likelihood | Can compute (approximately) | Cannot compute |
| Interpolation | Smooth and meaningful | May have gaps |
| Use case | Latent space exploration, editing | High-quality generation |

### 7. From GANs/VAEs to Diffusion Models

Both approaches have limitations that diffusion models address:

```
VAEs:  Blurry outputs (averaging effect of MSE loss)
GANs:  Unstable training, mode collapse, no likelihood

Diffusion Models (Module 17):
  + Stable training (simple MSE loss on noise prediction)
  + High-quality outputs (iterative refinement)
  + Good diversity (no mode collapse)
  + Likelihood can be computed
  - Slow sampling (many denoising steps)
  
The progression: VAE (stable but blurry) --> GAN (sharp but unstable)
                 --> Diffusion (sharp AND stable, but slow)
```

## Code Walkthrough

**Files:** `image_generation.py`

The code builds and trains both a VAE and a simple GAN on MNIST:

1. **VAE**: Encoder (Conv layers -> mu, sigma), Decoder (FC -> ConvTranspose layers). Trains with reconstruction + KL loss. After training, samples random latent vectors and decodes them into digit images. Shows interpolation between two digits in latent space.

2. **GAN**: Generator (noise -> ConvTranspose layers -> image), Discriminator (image -> Conv layers -> real/fake). Trains with alternating optimization. Shows generated digits improving over training.

3. **Latent space visualization**: For the VAE, encodes the test set and plots the 2D latent space colored by digit class, showing how the space is organized.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module16_computer_vision/step04_image_generation_basics
python image_generation.py
```

Training takes roughly 5-10 minutes on GPU (20 epochs for VAE, 20 for GAN). The script saves generated images and latent space visualizations.

## Exercises

### Exercise 1: Latent Dimension Size
Change the VAE latent dimension from 20 to 2, then to 128. How does this affect reconstruction quality and generation diversity? Why is 2D useful for visualization?

### Exercise 2: Beta-VAE
Multiply the KL loss by a factor beta > 1 (try beta = 4, 10). This creates a "beta-VAE" that trades reconstruction quality for a more disentangled latent space. How do the generated images change?

### Exercise 3: GAN Training Monitoring
Track and plot the Generator and Discriminator losses over training. What does a healthy training curve look like? What does mode collapse look like?

### Exercise 4: Conditional Generation
Modify the VAE to also take a class label as input (concatenate one-hot label to latent vector before decoding). Now you can generate specific digits on demand.

### Exercise 5: Latent Space Arithmetic
With the trained VAE, encode several examples of "7" and "1", average their latent vectors, and decode. Does (average "7") - (average "1") + (average "0") produce something like "6"? This is latent space arithmetic.

## Key Takeaway

Generative models learn to create new images by capturing the underlying distribution of training data. VAEs provide a smooth, interpretable latent space that enables interpolation and controlled generation, but produce blurry images. GANs produce sharp images through adversarial training, but suffer from instability and mode collapse. Both approaches introduced the concept of latent space -- a compressed representation where meaningful operations (interpolation, arithmetic) are possible -- which remains central to modern generative AI including diffusion models and beyond.
