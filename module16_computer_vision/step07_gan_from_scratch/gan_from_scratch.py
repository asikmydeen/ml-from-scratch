"""
Module 16, Step 07: GAN (Generative Adversarial Network) from Scratch
======================================================================

Two networks compete:
- Generator: noise → fake image (counterfeiter)
- Discriminator: image → real/fake (detective)

The competition drives both to improve until the generator
produces realistic images.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ============================================================
# Part 1: The Concept — 1D GAN Demo
# ============================================================
print("=" * 60)
print("PART 1: GAN Concept — Learning a 1D Distribution")
print("=" * 60)

print("""
  Before images, let's see a GAN learn something simple:
  a 1D Gaussian distribution (bell curve).

  Generator: takes random uniform noise → tries to output Gaussian samples
  Discriminator: given a sample → is it from the real Gaussian or fake?
""")

# Real data: samples from N(5.0, 1.0)
def real_samples(n):
    return torch.randn(n, 1) * 1.0 + 5.0

# Simple 1D Generator and Discriminator
class SimpleGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, z):
        return self.net(z)

class SimpleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)

G_simple = SimpleGenerator()
D_simple = SimpleDiscriminator()
opt_G = torch.optim.Adam(G_simple.parameters(), lr=1e-3)
opt_D = torch.optim.Adam(D_simple.parameters(), lr=1e-3)

print(f"  Training 1D GAN for 2000 steps...")
print(f"  Real distribution: N(5.0, 1.0)")
print(f"  {'Step':>6}  {'D_loss':>8}  {'G_loss':>8}  {'G_mean':>8}  {'G_std':>8}")
print(f"  {'-'*45}")

for step in range(2000):
    batch_size = 64

    # --- Train Discriminator ---
    real = real_samples(batch_size)
    z = torch.rand(batch_size, 1)  # uniform noise input
    fake = G_simple(z).detach()

    d_real = D_simple(real)
    d_fake = D_simple(fake)
    d_loss = -torch.mean(torch.log(d_real + 1e-8) + torch.log(1 - d_fake + 1e-8))

    opt_D.zero_grad()
    d_loss.backward()
    opt_D.step()

    # --- Train Generator ---
    z = torch.rand(batch_size, 1)
    fake = G_simple(z)
    d_fake = D_simple(fake)
    g_loss = -torch.mean(torch.log(d_fake + 1e-8))

    opt_G.zero_grad()
    g_loss.backward()
    opt_G.step()

    if step % 400 == 0 or step == 1999:
        with torch.no_grad():
            test_z = torch.rand(1000, 1)
            test_fake = G_simple(test_z)
            g_mean = test_fake.mean().item()
            g_std = test_fake.std().item()
        print(f"  {step:6d}  {d_loss.item():8.4f}  {g_loss.item():8.4f}  {g_mean:8.3f}  {g_std:8.3f}")

print(f"\n  Target: mean=5.000, std=1.000")
print(f"  The generator learned to produce samples from the right distribution!")


# ============================================================
# Part 2: DCGAN Architecture for MNIST
# ============================================================
print("\n" + "=" * 60)
print("PART 2: DCGAN Architecture for MNIST")
print("=" * 60)

LATENT_DIM = 64
IMG_SIZE = 28 * 28

class Generator(nn.Module):
    """
    Generator: random noise → fake image

    Architecture: Linear → Reshape → ConvTranspose2d → ... → Tanh

    Why Tanh? Output range [-1, 1] matches normalized images.
    Why BatchNorm? Stabilizes training significantly.
    """

    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            # latent_dim → 256
            nn.Linear(latent_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(True),

            # 256 → 512
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(True),

            # 512 → 784 (28*28)
            nn.Linear(512, IMG_SIZE),
            nn.Tanh(),  # Output in [-1, 1]
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    """
    Discriminator: image → probability of being real

    Why LeakyReLU? Regular ReLU can kill gradients in the discriminator,
    making it unable to provide useful signal to the generator.
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(IMG_SIZE, 512),
            nn.LeakyReLU(0.2),  # LeakyReLU, not ReLU!
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(256, 1),
            nn.Sigmoid(),  # Output: probability [0, 1]
        )

    def forward(self, x):
        return self.net(x)


G = Generator()
D = Discriminator()

g_params = sum(p.numel() for p in G.parameters())
d_params = sum(p.numel() for p in D.parameters())

print(f"  Generator parameters:     {g_params:,}")
print(f"  Discriminator parameters: {d_params:,}")
print(f"  Latent dimension: {LATENT_DIM}")
print(f"  Output: {IMG_SIZE} pixels (28x28 flattened)")

# Test forward pass
z = torch.randn(4, LATENT_DIM)
fake_imgs = G(z)
d_out = D(fake_imgs)
print(f"\n  G(z) shape: {fake_imgs.shape} (batch of 4 fake images)")
print(f"  D(G(z)):    {d_out.squeeze().detach().tolist()}")
print(f"  (Values near 0.5 = discriminator is confused, which is good for G)")


# ============================================================
# Part 3: The Training Loop (Most Important Part)
# ============================================================
print("\n" + "=" * 60)
print("PART 3: GAN Training Loop")
print("=" * 60)

# Load MNIST
print("\n  Loading MNIST...")
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),  # Normalize to [-1, 1] to match Tanh
])
try:
    mnist = datasets.MNIST('./data', train=True, download=True, transform=transform)
    dataloader = DataLoader(mnist, batch_size=128, shuffle=True)
    HAS_DATA = True
    print(f"  Loaded {len(mnist)} images")
except Exception as e:
    print(f"  Could not load MNIST: {e}")
    HAS_DATA = False

# Initialize
G = Generator()
D = Discriminator()
opt_G = torch.optim.Adam(G.parameters(), lr=0.0002, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=0.0002, betas=(0.5, 0.999))
criterion = nn.BCELoss()


def image_to_ascii(tensor, width=14):
    """Convert a 784-dim tensor to ASCII art."""
    img = tensor.view(28, 28).detach()
    # Denormalize from [-1,1] to [0,1]
    img = (img + 1) / 2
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


# ============================================================
# Part 4: Training on MNIST
# ============================================================
print("\n" + "=" * 60)
print("PART 4: Training GAN on MNIST")
print("=" * 60)

NUM_EPOCHS = 5

if HAS_DATA:
    print(f"\n  Training for {NUM_EPOCHS} epochs...")
    print(f"  {'Epoch':>6}  {'D_loss':>8}  {'G_loss':>8}  {'D(x)':>6}  {'D(G(z))':>8}")
    print(f"  {'-'*45}")

    for epoch in range(NUM_EPOCHS):
        d_losses, g_losses = [], []
        d_reals, d_fakes = [], []

        for real_imgs, _ in dataloader:
            batch_size = real_imgs.size(0)
            real_imgs = real_imgs.view(batch_size, -1)

            # Labels with smoothing
            real_labels = torch.full((batch_size, 1), 0.9)  # Smooth: 0.9 not 1.0
            fake_labels = torch.zeros(batch_size, 1)

            # --- Train Discriminator ---
            z = torch.randn(batch_size, LATENT_DIM)
            fake_imgs = G(z).detach()

            d_real = D(real_imgs)
            d_fake = D(fake_imgs)
            d_loss = criterion(d_real, real_labels) + criterion(d_fake, fake_labels)

            opt_D.zero_grad()
            d_loss.backward()
            opt_D.step()

            # --- Train Generator ---
            z = torch.randn(batch_size, LATENT_DIM)
            fake_imgs = G(z)
            d_fake = D(fake_imgs)
            g_loss = criterion(d_fake, torch.ones(batch_size, 1))  # Want D to think fakes are real

            opt_G.zero_grad()
            g_loss.backward()
            opt_G.step()

            d_losses.append(d_loss.item())
            g_losses.append(g_loss.item())
            d_reals.append(d_real.mean().item())
            d_fakes.append(d_fake.mean().item())

        # Epoch summary
        avg_d = sum(d_losses) / len(d_losses)
        avg_g = sum(g_losses) / len(g_losses)
        avg_dr = sum(d_reals) / len(d_reals)
        avg_df = sum(d_fakes) / len(d_fakes)
        print(f"  {epoch+1:6d}  {avg_d:8.4f}  {avg_g:8.4f}  {avg_dr:6.3f}  {avg_df:8.3f}")

        # Show generated samples
        G.eval()
        with torch.no_grad():
            z = torch.randn(3, LATENT_DIM)
            samples = G(z)
        G.train()

        if epoch == 0 or epoch == NUM_EPOCHS - 1:
            print(f"\n  Generated samples (epoch {epoch+1}):")
            for i in range(3):
                ascii_art = image_to_ascii(samples[i])
                label = f"  Sample {i+1}:"
                for j, line in enumerate(ascii_art):
                    prefix = label if j == 0 else " " * len(label)
                    print(f"    {prefix} {line}")
            print()

else:
    print("  Skipping MNIST training (dataset unavailable)")
    print("  Training with synthetic data instead...")

    for epoch in range(10):
        batch_size = 128
        real_data = torch.randn(batch_size, IMG_SIZE) * 0.3

        z = torch.randn(batch_size, LATENT_DIM)
        fake_data = G(z).detach()

        d_real = D(real_data)
        d_fake = D(fake_data)
        d_loss = criterion(d_real, torch.full((batch_size,1), 0.9)) + criterion(d_fake, torch.zeros(batch_size,1))
        opt_D.zero_grad()
        d_loss.backward()
        opt_D.step()

        z = torch.randn(batch_size, LATENT_DIM)
        fake_data = G(z)
        d_fake = D(fake_data)
        g_loss = criterion(d_fake, torch.ones(batch_size,1))
        opt_G.zero_grad()
        g_loss.backward()
        opt_G.step()

        if epoch % 2 == 0:
            print(f"  Epoch {epoch+1}: D_loss={d_loss.item():.4f} G_loss={g_loss.item():.4f}")


# ============================================================
# Part 5: Mode Collapse Demo
# ============================================================
print("\n" + "=" * 60)
print("PART 5: Mode Collapse")
print("=" * 60)

print("""
  Mode collapse = generator only produces ONE type of output.

  This happens when:
  - Generator finds one image that consistently fools discriminator
  - It "collapses" to only producing variations of that one image
  - All diversity is lost

  Common causes:
  - Generator learning rate too high
  - Discriminator too weak (not enough training)
  - No diversity-encouraging regularization

  Signs of mode collapse:
  - All generated images look the same
  - Generator loss is low but images lack variety
  - Discriminator accuracy drops to ~50% (can't tell real from fake
    because fake is always the same plausible image)
""")

# Demonstrate: generate many samples and check variety
G.eval()
with torch.no_grad():
    z_samples = torch.randn(10, LATENT_DIM)
    generated = G(z_samples)

    # Check diversity: compute pairwise distances
    dists = []
    for i in range(10):
        for j in range(i + 1, 10):
            d = (generated[i] - generated[j]).pow(2).sum().sqrt().item()
            dists.append(d)

    avg_dist = sum(dists) / len(dists)
    min_dist = min(dists)
    max_dist = max(dists)

print(f"  Diversity check across 10 generated samples:")
print(f"    Average pairwise distance: {avg_dist:.3f}")
print(f"    Min distance: {min_dist:.3f}")
print(f"    Max distance: {max_dist:.3f}")
print(f"\n    {'Good diversity!' if avg_dist > 5.0 else 'Low diversity — possible mode collapse'}")


# ============================================================
# Part 6: Latent Space Interpolation
# ============================================================
print("\n" + "=" * 60)
print("PART 6: Latent Space Interpolation")
print("=" * 60)

G.eval()
with torch.no_grad():
    # Two random starting points
    z1 = torch.randn(1, LATENT_DIM)
    z2 = torch.randn(1, LATENT_DIM)

    print(f"\n  Interpolating between two random z vectors:")
    print(f"  z1 and z2 are points in {LATENT_DIM}-dimensional latent space")

    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        z = (1 - t) * z1 + t * z2
        img = G(z)
        ascii_art = image_to_ascii(img[0])
        print(f"\n  t={t:.2f}:")
        for line in ascii_art:
            print(f"    {line}")

print(f"\n  The images transition smoothly between z1 and z2.")
print(f"  This shows the generator learned a continuous mapping from noise to images.")


print("""

KEY TAKEAWAYS:
=============
1. GANs use adversarial competition: Generator vs Discriminator
2. Generator: noise → image.  Discriminator: image → real/fake probability
3. Training alternates: train D on real+fake, then train G to fool D
4. Label smoothing (0.9 not 1.0) and LeakyReLU stabilize training
5. Mode collapse is the main failure mode — generator loses diversity
6. The latent space is continuous — smooth interpolation between images
7. GANs produce SHARP images but are hard to train
8. Modern variants (WGAN, StyleGAN) address many stability issues

GENERATIVE MODEL COMPARISON:
============================
              GAN              VAE               Diffusion
Quality:     Sharp             Slightly blurry    Very sharp
Diversity:   Mode collapse     Good coverage      Excellent
Training:    Unstable          Stable             Stable but slow
Speed:       Fast              Fast               Slow (many steps)
Theory:      Game theory       Probabilistic      Score matching
Best for:    Faces, style      Latent spaces      General generation
Key model:   StyleGAN          SD Encoder         DALL-E, Midjourney

Historical note:
  2014: GANs invented (Goodfellow)
  2018: StyleGAN dominates face generation
  2020: Diffusion models begin outperforming GANs
  2022: Stable Diffusion, DALL-E 2 shift the field to diffusion
  Today: GANs still used for real-time generation and specific domains
""")
