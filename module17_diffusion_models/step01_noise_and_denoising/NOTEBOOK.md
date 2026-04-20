# Step 01: Noise and Denoising

## Prerequisites
- Understanding of neural networks and loss functions
- Basic probability (Gaussian/normal distributions)
- Image generation concepts from Module 16, Step 04 (GANs, VAEs)

## The Big Idea

Diffusion models work by learning to reverse a noise-adding process. Imagine taking a beautiful photograph and gradually adding static noise to it -- like turning up the static on an old TV. After enough steps, the image becomes pure random noise, indistinguishable from TV static. Now imagine training a neural network to do the reverse: given a noisy image at any step, predict what the image looked like one step earlier (slightly less noisy). If you can do that reliably, you can start from pure random noise and iteratively denoise it, step by step, until a clean image emerges from nothing.

This is the core insight of diffusion models: break the hard problem of "generate a realistic image from scratch" into many small, easy problems of "remove a tiny bit of noise." Each individual denoising step is a manageable task for a neural network. The forward process (adding noise) is trivial -- just add Gaussian noise according to a schedule. The reverse process (removing noise) is what the network learns. At generation time, you sample pure noise and run the learned reverse process for many steps.

The mathematical foundation is clean and elegant. The forward process is defined as a Markov chain: at each timestep t, add a small amount of Gaussian noise. The noise schedule controls how much noise is added at each step. A nice property: you can jump directly to any timestep t without computing all intermediate steps, thanks to a closed-form formula. This makes training efficient -- pick a random timestep, add noise to that level, and train the network to predict the noise that was added.

## Key Concepts

### 1. The Forward Diffusion Process

Starting from a clean image x_0, gradually add Gaussian noise over T timesteps:

```
x_0 (clean) -> x_1 (tiny noise) -> x_2 (more noise) -> ... -> x_T (pure noise)

At each step:
  x_t = sqrt(alpha_t) * x_{t-1} + sqrt(1 - alpha_t) * epsilon
  where epsilon ~ N(0, I) is random Gaussian noise

  alpha_t is close to 1 (e.g., 0.9999 to 0.98)
  so each step adds only a tiny bit of noise

Visualization (1D signal for clarity):

  t=0:   ####....####....####    (clean signal: square wave)
  t=100: ###.....###.....####    (slight noise)
  t=300: ##.#..#.###...#.####    (moderate noise)
  t=600: .#.#.##..#.#.#..#.##    (heavy noise)
  t=999: .##.#..#..##.##.#..#.   (nearly pure noise)
```

### 2. The Noise Schedule

The noise schedule determines how quickly the signal is destroyed:

```
Linear Schedule:
  beta_t increases linearly from beta_1 = 0.0001 to beta_T = 0.02
  alpha_t = 1 - beta_t
  alpha_bar_t = product of alpha_1 * alpha_2 * ... * alpha_t

  alpha_bar vs timestep:
  1.0 |****
      |    ****
      |        ****
      |            ****
      |                ****
  0.0 |____________________****
      0                      T

Cosine Schedule (improved, from Nichol & Dhariwal):
  More gradual destruction of signal, especially in early steps
  Produces higher quality images than linear schedule

  alpha_bar vs timestep:
  1.0 |*******
      |       *****
      |            ****
      |                ***
      |                   ***
  0.0 |______________________**
      0                       T
```

### 3. The Key Shortcut: Jump to Any Timestep

A crucial mathematical property: you can go directly from x_0 to x_t in one step:

```
x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon

where alpha_bar_t = alpha_1 * alpha_2 * ... * alpha_t (cumulative product)
and epsilon ~ N(0, I)

This means:
- No need to compute x_1, x_2, ..., x_{t-1}
- Training: pick random t, jump directly to x_t, predict noise
- Much more efficient than sequential noise addition
```

### 4. Gaussian Noise Basics

All the noise in diffusion models is Gaussian (normal distribution):

```
Gaussian noise N(0, I):
- Mean = 0 (centered at zero)
- Variance = 1 (unit variance, each pixel independent)
- Bell curve: most values near 0, rare values far from 0

Properties that make it ideal:
1. Sum of Gaussians is Gaussian (composition is clean)
2. Known in closed form (can compute exact distributions)
3. Maximum entropy for given mean/variance (least assumptions)
4. Central limit theorem: any sum of random variables -> Gaussian

Pixel noise values:
  [-3.0 to -2.0]: very rare (dark)
  [-2.0 to -1.0]: uncommon
  [-1.0 to  0.0]: common
  [ 0.0 to  1.0]: common
  [ 1.0 to  2.0]: uncommon
  [ 2.0 to  3.0]: very rare (bright)
```

### 5. The Reverse Process (Denoising)

The neural network learns to reverse one step of noise addition:

```
Forward (known, easy):
  q(x_t | x_{t-1}) = N(x_t; sqrt(alpha_t) * x_{t-1}, (1-alpha_t) * I)

Reverse (learned, the hard part):
  p_theta(x_{t-1} | x_t) = N(x_{t-1}; mu_theta(x_t, t), sigma_t * I)

The network predicts mu_theta -- the mean of the reverse step.
Equivalently, it predicts the NOISE epsilon_theta that was added.

Simplified: given noisy image x_t and timestep t,
  the network predicts: epsilon_theta(x_t, t) ≈ epsilon (the actual noise)
  then: x_{t-1} = (1/sqrt(alpha_t)) * (x_t - (beta_t/sqrt(1-alpha_bar_t)) * epsilon_theta) + sigma_t * z
```

### 6. Why Diffusion Works Better Than GANs/VAEs

```
vs GANs:
  + Stable training (simple MSE loss, no adversarial dynamics)
  + No mode collapse (naturally covers full data distribution)
  + Can compute log-likelihood
  - Slower generation (many denoising steps vs one forward pass)

vs VAEs:
  + Higher quality (iterative refinement beats one-shot decoding)
  + No blurry outputs (each step is a small correction)
  + Better mode coverage
  - Slower generation
  - More complex sampling procedure

The key advantage: breaking generation into MANY SMALL STEPS
makes each step easy to learn and produces high-quality results.
```

### 7. Signal-to-Noise Ratio

At each timestep, the image is a weighted mix of signal and noise:

```
x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
      ^^^^^^^^^^^^^^^^^^^^^^^^   ^^^^^^^^^^^^^^^^^^^^^^^^^^^
           SIGNAL component          NOISE component

SNR(t) = alpha_bar_t / (1 - alpha_bar_t)

  t=0:   SNR = very high  (almost all signal, no noise)
  t=T/4: SNR = moderate   (signal + noise balanced)
  t=T/2: SNR = ~1         (equal signal and noise)
  t=3T/4:SNR = low        (mostly noise)
  t=T:   SNR = ~0         (pure noise, no signal left)
```

## Code Walkthrough

**Files:** `noise_and_denoise.py`

The code provides a hands-on exploration of the forward diffusion process:

1. Creates a simple test image (or loads one from CIFAR-10)
2. Implements the noise schedule (both linear and cosine)
3. Adds noise at 10 different timesteps, showing the progression from clean to noisy
4. Visualizes the signal-to-noise ratio at each step
5. Demonstrates the "jump to any timestep" shortcut
6. Shows that the process is information-destructive but statistically reversible

## How to Run

```bash
cd ~/learning/ml-from-scratch/module17_diffusion_models/step01_noise_and_denoising
python noise_and_denoise.py
```

Runs in seconds (no training). Shows the noise progression with statistics.

## Exercises

### Exercise 1: Compare Noise Schedules
Implement both linear and cosine schedules. Add noise at 10 equally-spaced timesteps with each. Which schedule preserves image details longer? Plot alpha_bar_t for both.

### Exercise 2: Different Noise Levels
Take the same image and add noise at t=100, t=500, and t=900 (out of T=1000). Compute the pixel-level MSE between the noisy image and the original. How does MSE relate to alpha_bar_t?

### Exercise 3: Reversibility Check
Add noise to an image to get x_t. Since you know the exact noise epsilon you added, reverse the formula to recover x_0 perfectly: x_0 = (x_t - sqrt(1-alpha_bar_t) * epsilon) / sqrt(alpha_bar_t). Verify you get the original image back exactly.

### Exercise 4: Noise Distribution
Sample 10,000 noise values from N(0, 1). Plot a histogram. Verify the mean is near 0 and standard deviation near 1. What percentage of values are between -2 and 2?

### Exercise 5: Multi-Channel Noise
Add noise to an RGB image. Is the noise correlated across channels? (Hint: compute correlation between R, G, B noise channels.) Why is independent noise important?

## Key Takeaway

Diffusion models work by learning to reverse a gradual noise-adding process. The forward process is simple and deterministic (add Gaussian noise according to a schedule), while the reverse process is learned by a neural network. The mathematical trick of jumping directly to any timestep makes training efficient: pick a random timestep t, add noise to that level, and train the network to predict the noise. This converts the hard problem of image generation into many small, manageable denoising problems.
