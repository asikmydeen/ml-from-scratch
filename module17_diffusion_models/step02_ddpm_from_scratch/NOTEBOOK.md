# Step 02: DDPM from Scratch

## Prerequisites
- Forward diffusion process and noise schedules (Step 01)
- Understanding of CNNs (Module 16, Step 01)
- PyTorch training loops (loss, optimizer, backpropagation)

## The Big Idea

DDPM (Denoising Diffusion Probabilistic Models) is the foundational paper that made diffusion models practical. The core idea is beautifully simple: train a neural network to predict the noise that was added to an image at any given timestep. During training, you take a clean image, add noise at a random timestep, and the network tries to predict what noise was added. The loss is just mean squared error between the predicted noise and the actual noise. That is it -- the entire training procedure.

The neural network architecture used is a **U-Net**: an encoder-decoder with skip connections. The encoder compresses the image into a small representation, the decoder expands it back to full resolution, and skip connections pass details from encoder to decoder at each resolution level. The U-Net also receives the timestep as input (via sinusoidal embeddings), so it knows how much noise to expect. This is crucial -- the denoising strategy at t=50 (light noise) is very different from t=950 (heavy noise).

**Sampling** (generating new images) is the reverse process: start from pure Gaussian noise and iteratively denoise for T steps. At each step, the network predicts the noise, you subtract it (scaled appropriately), and add a small amount of fresh noise (for stochasticity). After all T steps, you have a clean image that looks like it came from the training data. The process is slow (T=1000 steps) but produces high-quality results with stable training.

## Key Concepts

### 1. The U-Net Architecture

The workhorse of diffusion models -- an encoder-decoder with skip connections:

```
Input (noisy image x_t + timestep t)
  |
  [Conv 3x3] -------- skip connection -------> [Conv + Concat + Conv]
  |                                                    |
  [Downsample]                                    [Upsample]
  |                                                    |
  [Conv 3x3] -------- skip connection -------> [Conv + Concat + Conv]
  |                                                    |
  [Downsample]                                    [Upsample]
  |                                                    |
  [Conv 3x3] -------- skip connection -------> [Conv + Concat + Conv]
  |                                                    |
  [Downsample]                                    [Upsample]
  |                                                    |
  +----------> [Bottleneck (attention)] <--------------+
                         |
                  Predicted noise

Skip connections preserve fine spatial details that the
decoder needs to reconstruct the denoised image.
```

### 2. Timestep Conditioning

The network must know WHICH timestep to denoise (how much noise to expect):

```
Sinusoidal Timestep Embedding (same idea as positional encoding):

  t (integer) -> sin/cos embedding -> MLP -> timestep_emb (vector)

  This vector is added to intermediate features at each layer:
    hidden = hidden + timestep_emb

  Why sinusoidal? Smoothly represents the continuous nature of time.
  Nearby timesteps get similar embeddings.
```

### 3. Training Algorithm (Simplified DDPM)

```
For each training step:
  1. Sample a batch of clean images x_0 from the dataset
  2. Sample random timesteps t ~ Uniform(1, T)
  3. Sample noise epsilon ~ N(0, I)
  4. Compute noisy images: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1-alpha_bar_t) * epsilon
  5. Predict the noise: epsilon_hat = model(x_t, t)
  6. Loss = MSE(epsilon_hat, epsilon)
  7. Backpropagate and update weights

That is literally it. No adversarial training, no complex losses.
Just predict the noise with MSE loss.
```

### 4. Sampling Algorithm (Generating Images)

```
Start: x_T ~ N(0, I)  (pure random noise)

For t = T, T-1, ..., 1:
  1. Predict noise: epsilon_hat = model(x_t, t)
  2. Compute mean of x_{t-1}:
     mu = (1/sqrt(alpha_t)) * (x_t - (beta_t/sqrt(1-alpha_bar_t)) * epsilon_hat)
  3. If t > 1: add small noise z ~ N(0, I)
     x_{t-1} = mu + sigma_t * z
     (sigma_t = sqrt(beta_t))
  4. If t = 1: x_0 = mu  (no noise added at final step)

After T steps: x_0 is your generated image!
```

### 5. The Simplified Loss

The DDPM paper shows that the simplified loss is sufficient:

```
L_simple = E_{t, x_0, epsilon}[ ||epsilon - epsilon_theta(x_t, t)||^2 ]

In words: mean squared error between actual noise and predicted noise.

This is equivalent to (a weighted version of) the variational lower bound
on the data log-likelihood, but much simpler to implement.

Why it works:
- At each timestep, the network learns what noise "looks like"
  relative to the underlying image
- Different timesteps train different "difficulty levels"
- Low t: easy (little noise, mostly signal to work with)
- High t: hard (mostly noise, must hallucinate the image)
```

### 6. Classifier-Free Guidance

A technique to trade diversity for quality during sampling:

```
During training:
  - Randomly drop the conditioning (text/class) with probability p (e.g., 10%)
  - Network learns both conditional and unconditional generation

During sampling:
  noise_pred = (1 + w) * model(x_t, t, condition) - w * model(x_t, t, null)

  w = guidance scale:
    w = 0: no guidance (pure model output)
    w = 1: standard guidance
    w = 7-10: strong guidance (higher quality, less diversity)
    w = 20+: too much (artifacts, oversaturation)
```

### 7. DDPM vs Later Improvements

```
DDPM (2020):       T=1000 steps, slow but foundational
DDIM (2021):       Deterministic sampling, skip steps (50-100 steps)
Improved DDPM:     Cosine schedule, learned variance
Latent Diffusion:  Work in compressed latent space (64x cheaper)
Consistency Models: Single-step generation (distilled from diffusion)

Speed comparison for 512x512 image:
  DDPM:               1000 steps, ~60 seconds
  DDIM:               50 steps, ~3 seconds
  Latent Diffusion:   50 steps in latent space, ~5 seconds
  Consistency Model:  1-2 steps, ~0.2 seconds
```

## Code Walkthrough

**Files:** `ddpm_from_scratch.py`

The code implements a complete DDPM pipeline:

1. **Simple U-Net**: encoder-decoder with skip connections and timestep conditioning. Kept small to train on MNIST in reasonable time.

2. **Forward diffusion**: adds noise at random timesteps using the cosine schedule.

3. **Training loop**: sample images, add noise, predict noise, MSE loss. Runs for configurable number of epochs on MNIST.

4. **Sampling loop**: starts from pure noise, iteratively denoises for T steps, producing generated digit images.

5. **Visualization**: shows the denoising process step by step (from noise to clean image).

## How to Run

```bash
cd ~/learning/ml-from-scratch/module17_diffusion_models/step02_ddpm_from_scratch
python ddpm_from_scratch.py
```

Training takes roughly 10-20 minutes on GPU (MNIST, small U-Net). The script shows generated digits and the step-by-step denoising process.

## Exercises

### Exercise 1: Vary the Number of Timesteps
Train with T=100, T=500, and T=1000. How does generation quality change? How does training time change? What about sampling speed?

### Exercise 2: Skip Steps During Sampling
Instead of denoising for all T steps, skip every other step (or every 10th). How does generation quality degrade? This is the idea behind DDIM.

### Exercise 3: Conditional Generation
Modify the U-Net to also take a class label as input (embed the class, add to timestep embedding). Train on MNIST with class conditioning. Can you generate specific digits?

### Exercise 4: Track Training Progress
Save generated samples every 5 epochs. Create a progression showing how generation quality improves over training.

### Exercise 5: Loss Analysis
Plot the training loss over time. Also plot the loss separately for low timesteps (t < 200), medium (200-800), and high (t > 800). Which timesteps are hardest to learn?

## Key Takeaway

DDPM reduces image generation to a simple noise prediction task. The training loop is remarkably straightforward: add noise at a random timestep, predict the noise with a U-Net, minimize MSE loss. The sampling loop reverses this process step by step, going from pure noise to a clean image. While DDPM itself is slow (1000 steps), the framework is the foundation for all modern diffusion models including Stable Diffusion, DALL-E, and Flux.
