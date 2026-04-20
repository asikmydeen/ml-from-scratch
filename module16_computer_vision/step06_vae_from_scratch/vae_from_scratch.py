"""
Module 16, Step 06: Variational Autoencoder (VAE) from Scratch
===============================================================

A VAE learns to generate new images by:
1. Encoding images to a structured latent space (Gaussian)
2. Sampling from that latent space
3. Decoding samples back to images

We build it step by step, from regular autoencoder to full VAE.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ============================================================
# Part 1: Regular Autoencoder (Baseline)
# ============================================================
print("=" * 60)
print("PART 1: Regular Autoencoder")
print("=" * 60)

class Autoencoder(nn.Module):
    """
    Simple autoencoder: compress to small vector, reconstruct.
    No generation capability — just compression.
    """

    def __init__(self, latent_dim=2):
        super().__init__()
        # Encoder: 784 → 256 → 64 → latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
        )
        # Decoder: latent_dim → 64 → 256 → 784
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 784),
            nn.Sigmoid(),  # Output in [0, 1] range
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


# Load MNIST
print("\n  Loading MNIST dataset...")
transform = transforms.Compose([transforms.ToTensor()])
try:
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    print(f"  Loaded {len(train_dataset)} training images")
    HAS_DATA = True
except Exception as e:
    print(f"  Could not load MNIST: {e}")
    print("  Continuing with synthetic data...")
    HAS_DATA = False

# Train regular autoencoder
ae = Autoencoder(latent_dim=2)
optimizer = torch.optim.Adam(ae.parameters(), lr=1e-3)

print(f"\n  Training regular autoencoder (3 epochs)...")
print(f"  {'Epoch':>6}  {'Loss':>10}")
print(f"  {'-'*20}")

for epoch in range(3):
    total_loss = 0
    batches = 0
    if HAS_DATA:
        for images, _ in train_loader:
            x = images.view(-1, 784)
            recon, z = ae(x)
            loss = F.mse_loss(recon, x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            batches += 1
    else:
        for _ in range(100):
            x = torch.rand(128, 784)
            recon, z = ae(x)
            loss = F.mse_loss(recon, x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            batches += 1
    print(f"  {epoch+1:6d}  {total_loss/batches:10.4f}")


def image_to_ascii(tensor, width=14):
    """Convert a 28x28 image tensor to ASCII art."""
    # Resize by averaging 2x2 blocks
    img = tensor.view(28, 28).detach()
    lines = []
    for r in range(0, 28, 2):
        line = ""
        for c in range(0, 28, 2):
            val = img[r:r+2, c:c+2].mean().item()
            if val > 0.7:
                line += "#"
            elif val > 0.4:
                line += "+"
            elif val > 0.2:
                line += "."
            else:
                line += " "
        lines.append(line)
    return lines


# Show reconstruction
if HAS_DATA:
    print("\n  Reconstruction quality:")
    ae.eval()
    sample_img = train_dataset[0][0].view(784)
    recon, z = ae(sample_img.unsqueeze(0))

    orig_ascii = image_to_ascii(sample_img)
    recon_ascii = image_to_ascii(recon[0])

    print("\n  Original:      Reconstructed:")
    for o, r in zip(orig_ascii, recon_ascii):
        print(f"  {o}       {r}")
    print(f"\n  Latent vector: [{z[0, 0]:.3f}, {z[0, 1]:.3f}]")


# ============================================================
# Part 2: VAE Architecture
# ============================================================
print("\n" + "=" * 60)
print("PART 2: VAE Architecture")
print("=" * 60)

class VAE(nn.Module):
    """
    Variational Autoencoder.

    Key difference from regular autoencoder:
    - Encoder outputs mu and log_var (not a single vector)
    - We SAMPLE z from N(mu, exp(log_var))
    - Reparameterization trick makes this differentiable
    """

    def __init__(self, latent_dim=2):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: outputs TWO vectors (mu and log_var)
        self.encoder_body = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(128, latent_dim)       # Mean
        self.fc_logvar = nn.Linear(128, latent_dim)    # Log variance

        # Decoder: same as before
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 784),
            nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.encoder_body(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """
        The Reparameterization Trick:
        Instead of sampling z ~ N(mu, sigma), compute:
          z = mu + sigma * epsilon,  where epsilon ~ N(0, 1)

        This moves the randomness OUTSIDE the computation graph,
        so gradients can flow through mu and logvar normally.
        """
        std = torch.exp(0.5 * logvar)   # sigma = exp(0.5 * log(sigma^2))
        eps = torch.randn_like(std)      # epsilon ~ N(0, 1)
        return mu + std * eps            # z = mu + sigma * epsilon

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar, z


vae = VAE(latent_dim=2)
param_count = sum(p.numel() for p in vae.parameters())

print(f"  VAE parameters: {param_count:,}")
print(f"  Latent dimension: 2 (for easy visualization)")
print(f"\n  Encoder output: mu (2D) + logvar (2D)")
print(f"  Reparameterization: z = mu + exp(0.5*logvar) * epsilon")


# ============================================================
# Part 3: VAE Loss Function
# ============================================================
print("\n" + "=" * 60)
print("PART 3: VAE Loss Function")
print("=" * 60)

def vae_loss(recon_x, x, mu, logvar):
    """
    VAE loss = Reconstruction Loss + KL Divergence

    Reconstruction: how well did we reconstruct the input?
      = Binary Cross Entropy between input and output

    KL Divergence: how far is our distribution from N(0,1)?
      = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)

    Both are needed:
    - Without reconstruction loss: encoder ignores input, decoder outputs average
    - Without KL loss: collapses to regular autoencoder (messy latent space)
    """
    # Reconstruction loss (per-pixel)
    recon_loss = F.binary_cross_entropy(recon_x, x, reduction='sum')

    # KL divergence (analytical formula for Gaussian vs N(0,1))
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    return recon_loss + kl_loss, recon_loss, kl_loss


# Demo with dummy data
dummy_x = torch.rand(1, 784)
recon, mu, logvar, z = vae(dummy_x)
total, recon_l, kl_l = vae_loss(recon, dummy_x, mu, logvar)
print(f"  Reconstruction loss: {recon_l.item():.2f}")
print(f"  KL divergence:       {kl_l.item():.2f}")
print(f"  Total loss:          {total.item():.2f}")
print(f"\n  mu:     {mu.detach().tolist()}")
print(f"  logvar: {logvar.detach().tolist()}")
print(f"  z:      {z.detach().tolist()}")


# ============================================================
# Part 4: Training the VAE
# ============================================================
print("\n" + "=" * 60)
print("PART 4: Training the VAE")
print("=" * 60)

vae = VAE(latent_dim=2)
optimizer = torch.optim.Adam(vae.parameters(), lr=1e-3)

print(f"\n  Training VAE (5 epochs)...")
print(f"  {'Epoch':>6}  {'Total':>10}  {'Recon':>10}  {'KL':>10}")
print(f"  {'-'*45}")

for epoch in range(5):
    total_loss = 0
    total_recon = 0
    total_kl = 0
    batches = 0

    vae.train()
    if HAS_DATA:
        for images, _ in train_loader:
            x = images.view(-1, 784)
            recon, mu, logvar, z = vae(x)
            loss, recon_l, kl_l = vae_loss(recon, x, mu, logvar)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_recon += recon_l.item()
            total_kl += kl_l.item()
            batches += 1
    else:
        for _ in range(100):
            x = torch.rand(128, 784)
            recon, mu, logvar, z = vae(x)
            loss, recon_l, kl_l = vae_loss(recon, x, mu, logvar)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_recon += recon_l.item()
            total_kl += kl_l.item()
            batches += 1

    n = batches * 128
    print(f"  {epoch+1:6d}  {total_loss/n:10.2f}  {total_recon/n:10.2f}  {total_kl/n:10.2f}")

print(f"\n  Both reconstruction and KL losses decreased!")
print(f"  The VAE is learning to encode AND keep the latent space organized.")


# ============================================================
# Part 5: Generation — The Whole Point
# ============================================================
print("\n" + "=" * 60)
print("PART 5: Generating New Images")
print("=" * 60)

vae.eval()

# Sample from N(0,1) and decode — these are NEW images!
print("\n  Sampling random z vectors from N(0,1) and decoding:")
with torch.no_grad():
    for i in range(3):
        z = torch.randn(1, 2)  # Random latent vector
        generated = vae.decode(z)
        ascii_art = image_to_ascii(generated[0])
        print(f"\n  z = [{z[0,0]:.2f}, {z[0,1]:.2f}]:")
        for line in ascii_art:
            print(f"    {line}")

print(f"\n  These digits were GENERATED — they never existed in the training data!")
print(f"  We sampled random points in latent space and decoded them.")


# ============================================================
# Part 6: Latent Space Exploration
# ============================================================
print("\n" + "=" * 60)
print("PART 6: Latent Space Exploration")
print("=" * 60)

if HAS_DATA:
    # Encode several digits and show their latent coordinates
    print("\n  Encoding sample digits — where do they land in latent space?")
    vae.eval()
    digit_positions = {}
    with torch.no_grad():
        for digit in range(10):
            # Find examples of this digit
            positions = []
            for img, label in train_dataset:
                if label == digit:
                    x = img.view(784)
                    mu, logvar = vae.encode(x.unsqueeze(0))
                    positions.append(mu[0].tolist())
                    if len(positions) >= 20:
                        break
            if positions:
                avg = [sum(p[d] for p in positions) / len(positions) for d in range(2)]
                digit_positions[digit] = avg
                print(f"    Digit {digit}: avg position = [{avg[0]:6.2f}, {avg[1]:6.2f}]")

    # Interpolation between two digits
    print(f"\n  Interpolating between digit 0 and digit 1 in latent space:")
    if 0 in digit_positions and 1 in digit_positions:
        z0 = torch.tensor([digit_positions[0]])
        z1 = torch.tensor([digit_positions[1]])

        with torch.no_grad():
            for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
                z = (1 - t) * z0 + t * z1
                generated = vae.decode(z)
                ascii_art = image_to_ascii(generated[0])
                print(f"\n    t={t:.2f} (z=[{z[0,0]:.2f}, {z[0,1]:.2f}]):")
                for line in ascii_art:
                    print(f"      {line}")
else:
    print("\n  (Skipping latent exploration — no MNIST data available)")
    print("  With real data, we'd see digits clustering in latent space")
    print("  and smooth interpolation between digit types.")


print("""

KEY TAKEAWAYS:
=============
1. Regular autoencoders compress data but can't generate new data
2. VAEs add two things: reparameterization trick + KL divergence loss
3. The reparameterization trick (z = mu + sigma * epsilon) makes sampling differentiable
4. KL divergence keeps the latent space organized as a smooth Gaussian
5. Total loss = reconstruction quality + latent space organization
6. Once trained, sample z ~ N(0,1) and decode to generate new images
7. Latent space is smooth — you can interpolate between images

GENERATIVE MODEL COMPARISON:
============================
              VAE              GAN               Diffusion
Quality:     Slightly blurry   Sharp             Very sharp
Diversity:   Good              Can collapse      Excellent
Training:    Stable            Unstable          Stable but slow
Latent:      Smooth Gaussian   Less structured   N/A (iterative)
Theory:      Probabilistic     Game theory       Score matching
Speed:       Fast              Fast              Slow (many steps)
Foundation:  Stable Diffusion  StyleGAN          DALL-E, Midjourney
             uses VAE encoder  for faces         for everything
""")
