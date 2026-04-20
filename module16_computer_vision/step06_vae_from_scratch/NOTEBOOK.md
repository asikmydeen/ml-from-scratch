# Step 06: Variational Autoencoder (VAE) from Scratch

## Prerequisites
- Module 01 (neural networks, PyTorch fundamentals)
- Module 16, Steps 01-04 (CNNs, image classification, image generation basics)
- Basic probability (what a Gaussian/normal distribution is)

## The Big Idea

A regular **autoencoder** compresses data: encoder squishes an image into a small vector, decoder reconstructs it. But the compressed space (latent space) is messy — you can't sample from it to generate *new* images.

A **Variational Autoencoder** fixes this by forcing the latent space to follow a nice, smooth Gaussian distribution. Now you can:
1. **Sample** a random point from the Gaussian
2. **Decode** it into a brand-new image that never existed

This is the bridge from "compress data" to "generate data."

```
Regular Autoencoder:
  Image → Encoder → [messy latent vector] → Decoder → Reconstruction
  Problem: random points in latent space decode to garbage

VAE:
  Image → Encoder → [μ, σ] → Sample z ~ N(μ,σ) → Decoder → Reconstruction
  Benefit: latent space is smooth, random points decode to valid images
```

## Key Concepts

### 1. Regular Autoencoders

```
Encoder: Image (28x28) → smaller → smaller → latent vector (size 2-20)
Decoder: latent vector → bigger → bigger → reconstructed image (28x28)

Training: minimize reconstruction error (input vs output)
```

The bottleneck forces the network to learn a compressed representation.

### 2. The Problem: Messy Latent Space

A regular autoencoder can put digit "3" at position [100, -50] and digit "7" at [0.01, 999]. The space between them decodes to nonsense. You can't smoothly interpolate or sample.

### 3. VAE's Solution: Structured Latent Space

Instead of encoding to a single point, encode to a **distribution** (mean μ and standard deviation σ). Then **sample** from that distribution:

```
Encoder outputs: μ (mean) and σ (standard deviation)
Sample: z = μ + σ * ε,  where ε ~ N(0,1)  (random noise)
Decoder input: z
```

The KL divergence loss pushes these distributions toward N(0,1), keeping the latent space organized.

### 4. The Reparameterization Trick

**Problem**: you can't backpropagate through random sampling. If z is random, gradients can't flow back through it.

**Solution**: instead of sampling z directly from N(μ,σ), compute:
```
ε ~ N(0,1)          ← random, but NOT part of the computation graph
z = μ + σ * ε       ← deterministic function of μ, σ, and fixed ε
```

Now gradients can flow through μ and σ normally. The randomness is "external."

### 5. The VAE Loss Function

```
Total Loss = Reconstruction Loss + KL Divergence

Reconstruction Loss: How well does the decoder reconstruct the input?
  = BCE(input, output) or MSE(input, output)

KL Divergence: How far is the encoder's distribution from N(0,1)?
  = -0.5 * Σ(1 + log(σ²) - μ² - σ²)
```

**Reconstruction loss** makes the output look like the input.
**KL divergence** keeps the latent space organized and smooth.

### 6. KL Divergence — Simple Explanation

KL divergence measures "how different are two probability distributions?"

```
KL(encoder distribution || standard normal) = 0  →  perfectly matching N(0,1)
KL > 0  →  encoder distribution is different from N(0,1)
```

If μ=0 and σ=1 exactly, KL=0. As μ drifts from 0 or σ drifts from 1, KL grows.

### 7. Latent Space Interpolation

Because the latent space is smooth, you can walk between two encoded images:

```
z1 = encode(digit_3)   → [0.5, -0.2]
z2 = encode(digit_7)   → [-0.3, 0.8]

For t in [0.0, 0.25, 0.5, 0.75, 1.0]:
  z = (1-t)*z1 + t*z2
  decode(z) → smooth transition from 3 to 7
```

### 8. VAE vs GAN

| | VAE | GAN |
|---|---|---|
| Training | Stable, single loss | Unstable, adversarial |
| Output quality | Slightly blurry | Sharp, realistic |
| Diversity | Good coverage | Can have mode collapse |
| Latent space | Smooth, interpretable | Less structured |
| Theory | Solid probabilistic foundation | Game theory |
| Speed | Fast | Moderate |

## Code Walkthrough

**File:** `vae_from_scratch.py`

1. **Regular Autoencoder**: build and train on MNIST, show reconstruction
2. **VAE Architecture**: encoder → (μ, σ) → reparameterize → decoder
3. **VAE Loss**: reconstruction + KL divergence
4. **Training**: watch both loss components decrease
5. **Generation**: sample from N(0,1), decode to new images
6. **Latent Space**: encode digits, visualize clustering, interpolate

## How to Run

```bash
cd ~/learning/ml-from-scratch/module16_computer_vision/step06_vae_from_scratch
python vae_from_scratch.py
```

Requires: `pip install torch torchvision`

## Exercises

### Exercise 1: Latent Dimension
Change `latent_dim` from 2 to 10 to 50. How does reconstruction quality change? How does generation quality change? Why is there a tradeoff?

### Exercise 2: β-VAE
Multiply the KL loss by a factor β. Try β=0.1, 1.0, 5.0, 10.0. Low β = better reconstruction but messier latent space. High β = organized latent space but blurrier output.

### Exercise 3: Convolutional VAE
Replace the Linear layers with Conv2d (encoder) and ConvTranspose2d (decoder). Does image quality improve?

### Exercise 4: Conditional VAE
Add a class label as input to both encoder and decoder. Now you can say "generate a 7" instead of generating a random digit. Concatenate a one-hot class vector to the input.

### Exercise 5: Latent Space Arithmetic
Encode several examples of each digit. Average the latent vectors per digit. Try: latent("3") + latent("5") - latent("0") = ? Does it produce "8"?

## Key Takeaway

VAEs transform autoencoders from compression tools into **generative models** by forcing the latent space to be a smooth Gaussian. The reparameterization trick makes this trainable. The KL divergence loss keeps the latent space organized. This same idea — encoding to a latent space, then decoding — is the foundation of Stable Diffusion's architecture.

## Connection to Diffusion Models

Stable Diffusion uses a VAE! It encodes images to a smaller latent space, does the diffusion process there (much cheaper than pixel space), then decodes back. Understanding VAEs is essential for understanding modern image generation.

```
Stable Diffusion pipeline:
  Image → VAE Encoder → Latent → Diffusion Process → Denoised Latent → VAE Decoder → Image
```
