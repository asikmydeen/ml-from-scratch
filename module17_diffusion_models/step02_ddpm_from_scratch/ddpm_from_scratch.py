"""
DDPM from Scratch - Denoising Diffusion Probabilistic Models

This script implements a complete DDPM pipeline:
1. Simple U-Net with timestep conditioning
2. Forward diffusion (noise addition)
3. Training loop (predict noise, MSE loss)
4. Sampling loop (iterative denoising)
5. Visualization of the generation process

Trains on MNIST for quick demonstration.

Requirements: torch, torchvision, numpy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import math
import time


# ==============================================================================
# Noise Schedule
# ==============================================================================

class DiffusionSchedule:
    """Manages the noise schedule and forward diffusion utilities."""

    def __init__(self, T=1000, schedule_type='cosine'):
        self.T = T
        if schedule_type == 'linear':
            self.betas = torch.linspace(1e-4, 0.02, T)
        elif schedule_type == 'cosine':
            steps = torch.arange(T + 1, dtype=torch.float64) / T
            alphas_bar = torch.cos((steps + 0.008) / 1.008 * math.pi / 2) ** 2
            alphas_bar = alphas_bar / alphas_bar[0]
            betas = 1 - (alphas_bar[1:] / alphas_bar[:-1])
            self.betas = torch.clip(betas, 0.0001, 0.999).float()

        self.alphas = 1.0 - self.betas
        self.alphas_bar = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_bar = torch.sqrt(self.alphas_bar)
        self.sqrt_one_minus_alphas_bar = torch.sqrt(1.0 - self.alphas_bar)
        self.sqrt_alphas = torch.sqrt(self.alphas)

    def add_noise(self, x_0, t, noise=None):
        """Forward diffusion: x_t = sqrt(ab)*x_0 + sqrt(1-ab)*noise."""
        if noise is None:
            noise = torch.randn_like(x_0)
        sqrt_ab = self.sqrt_alphas_bar[t].view(-1, 1, 1, 1).to(x_0.device)
        sqrt_1_ab = self.sqrt_one_minus_alphas_bar[t].view(-1, 1, 1, 1).to(x_0.device)
        return sqrt_ab * x_0 + sqrt_1_ab * noise, noise

    def to(self, device):
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alphas_bar = self.alphas_bar.to(device)
        self.sqrt_alphas_bar = self.sqrt_alphas_bar.to(device)
        self.sqrt_one_minus_alphas_bar = self.sqrt_one_minus_alphas_bar.to(device)
        self.sqrt_alphas = self.sqrt_alphas.to(device)
        return self


# ==============================================================================
# Timestep Embedding
# ==============================================================================

class SinusoidalTimestepEmbedding(nn.Module):
    """Maps integer timestep to continuous vector via sinusoidal encoding."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb_scale = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb_scale)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)


# ==============================================================================
# U-Net Architecture
# ==============================================================================

class ResBlock(nn.Module):
    """Residual block with timestep conditioning."""

    def __init__(self, in_ch, out_ch, time_emb_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        self.residual = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        res = self.residual(x)
        x = self.bn1(F.relu(self.conv1(x)))
        t = self.time_mlp(F.relu(t_emb))
        x = x + t.unsqueeze(-1).unsqueeze(-1)
        x = self.bn2(F.relu(self.conv2(x)))
        return x + res


class SimpleUNet(nn.Module):
    """
    Simplified U-Net for diffusion models on MNIST.
    Encoder (2 down) -> Bottleneck -> Decoder (2 up) with skip connections.
    """

    def __init__(self, in_channels=1, base_ch=64, time_emb_dim=128):
        super().__init__()

        self.time_embed = nn.Sequential(
            SinusoidalTimestepEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU(),
        )

        # Encoder
        self.enc1 = ResBlock(in_channels, base_ch, time_emb_dim)
        self.down1 = nn.Conv2d(base_ch, base_ch, 4, 2, 1)

        self.enc2 = ResBlock(base_ch, base_ch * 2, time_emb_dim)
        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 2, 4, 2, 1)

        # Bottleneck
        self.bottleneck = ResBlock(base_ch * 2, base_ch * 2, time_emb_dim)

        # Decoder
        self.up2 = nn.ConvTranspose2d(base_ch * 2, base_ch * 2, 4, 2, 1)
        self.dec2 = ResBlock(base_ch * 4, base_ch, time_emb_dim)

        self.up1 = nn.ConvTranspose2d(base_ch, base_ch, 4, 2, 1)
        self.dec1 = ResBlock(base_ch * 2, base_ch, time_emb_dim)

        self.out = nn.Conv2d(base_ch, in_channels, 1)

    def forward(self, x, t):
        t_emb = self.time_embed(t)

        e1 = self.enc1(x, t_emb)
        d1 = self.down1(e1)
        e2 = self.enc2(d1, t_emb)
        d2 = self.down2(e2)

        b = self.bottleneck(d2, t_emb)

        u2 = self.up2(b)
        u2 = torch.cat([u2, e2], dim=1)
        u2 = self.dec2(u2, t_emb)

        u1 = self.up1(u2)
        u1 = torch.cat([u1, e1], dim=1)
        u1 = self.dec1(u1, t_emb)

        return self.out(u1)


# ==============================================================================
# Training
# ==============================================================================

def train_ddpm(device, num_epochs=30, T=500, batch_size=128):
    """Train the DDPM on MNIST."""
    print("=" * 70)
    print("PART 1: Training DDPM on MNIST")
    print("=" * 70)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    trainset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True
    )

    model = SimpleUNet(in_channels=1, base_ch=64, time_emb_dim=128).to(device)
    schedule = DiffusionSchedule(T=T, schedule_type='cosine').to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: Simple U-Net ({total_params:,} parameters)")
    print(f"Timesteps: T = {T}, Schedule: cosine")
    print(f"Dataset: MNIST ({len(trainset):,} images)")
    print(f"\nTraining: add noise at random t, predict noise, MSE loss")

    optimizer = optim.Adam(model.parameters(), lr=2e-4)

    print(f"\nTraining for {num_epochs} epochs...")
    print("-" * 60)

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        num_batches = 0
        start_time = time.time()

        for images, _ in trainloader:
            images = images.to(device)
            bs = images.size(0)
            t = torch.randint(0, T, (bs,), device=device)

            x_t, noise = schedule.add_noise(images, t)
            noise_pred = model(x_t, t)
            loss = F.mse_loss(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches
        elapsed = time.time() - start_time

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{num_epochs} | "
                  f"Loss: {avg_loss:.6f} | Time: {elapsed:.1f}s")

    print("-" * 60)
    print("Training complete!")
    return model, schedule


# ==============================================================================
# Sampling (Image Generation)
# ==============================================================================

@torch.no_grad()
def sample_ddpm(model, schedule, num_samples, device, image_size=(1, 28, 28)):
    """Generate images via iterative denoising from pure noise."""
    print("\n" + "=" * 70)
    print("PART 2: Sampling (Generating New Images)")
    print("=" * 70)

    model.eval()
    T = schedule.T
    print(f"\nGenerating {num_samples} images ({T} denoising steps)...")

    x = torch.randn(num_samples, *image_size, device=device)
    intermediates = []
    save_steps = [T-1, int(T*0.75), int(T*0.5), int(T*0.25), int(T*0.1), 0]

    start_time = time.time()

    for t_idx in reversed(range(T)):
        t = torch.full((num_samples,), t_idx, device=device, dtype=torch.long)
        noise_pred = model(x, t)

        alpha = schedule.alphas[t_idx]
        alpha_bar = schedule.alphas_bar[t_idx]
        beta = schedule.betas[t_idx]

        coeff1 = 1.0 / torch.sqrt(alpha)
        coeff2 = beta / torch.sqrt(1.0 - alpha_bar)
        mu = coeff1 * (x - coeff2 * noise_pred)

        if t_idx > 0:
            sigma = torch.sqrt(beta)
            x = mu + sigma * torch.randn_like(x)
        else:
            x = mu

        if t_idx in save_steps:
            intermediates.append((t_idx, x.clone()))

    elapsed = time.time() - start_time
    print(f"Done in {elapsed:.1f}s ({elapsed/num_samples:.2f}s per image)")

    return torch.clamp(x, -1, 1), intermediates


# ==============================================================================
# Analysis and Visualization
# ==============================================================================

def analyze_results(generated, intermediates):
    """Analyze generated images and show denoising progression."""
    print("\n" + "=" * 70)
    print("PART 3: Analysis of Generated Images")
    print("=" * 70)

    images = (generated.cpu().numpy() + 1) / 2

    print(f"\nGenerated {len(images)} images")
    print(f"Pixel range: [{images.min():.3f}, {images.max():.3f}]")
    print(f"Mean: {images.mean():.3f}, Std: {images.std():.3f}")

    print("\nPer-image statistics:")
    for i in range(min(10, len(images))):
        img = images[i, 0]
        active = (img > 0.3).mean() * 100
        print(f"  Image {i}: mean={img.mean():.3f}, active_pixels={active:.1f}%")

    print("\nDenoising Progression (first image):")
    print("-" * 50)
    for t_idx, snapshot in intermediates:
        img = (snapshot[0, 0].cpu().numpy() + 1) / 2
        print(f"  t={t_idx:4d}: mean={img.mean():.3f}, std={img.std():.3f}, "
              f"active={(img > 0.3).mean()*100:.1f}%")

    # ASCII visualization
    print("\nASCII Denoising Visualization (first image):")
    chars = " .:-=+*#@"
    for t_idx, snapshot in intermediates:
        img = (snapshot[0, 0].cpu().numpy() + 1) / 2
        img = np.clip(img, 0, 1)
        h, w = img.shape
        small = img.reshape(h//2, 2, w//2, 2).mean(axis=(1, 3))

        print(f"\n  t = {t_idx}:")
        for row in small:
            line = "    "
            for val in row:
                idx = int(val * (len(chars) - 1))
                idx = max(0, min(idx, len(chars) - 1))
                line += chars[idx] * 2
            print(line)


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    print("DDPM FROM SCRATCH")
    print("=" * 70)
    print("Building a Denoising Diffusion Probabilistic Model on MNIST")
    print()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    T = 500
    num_epochs = 30

    model, schedule = train_ddpm(device, num_epochs=num_epochs, T=T)
    generated, intermediates = sample_ddpm(model, schedule, num_samples=16, device=device)
    analyze_results(generated, intermediates)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"""
    What we built:

    1. U-NET: encoder-decoder with skip connections + timestep embedding.
    2. TRAINING: add random noise, predict it, minimize MSE loss.
    3. SAMPLING: start from noise, denoise for {T} steps to generate images.

    This is the SAME fundamental approach used by Stable Diffusion,
    DALL-E, Midjourney, and all modern image generation systems.
    They add: larger U-Net, latent space, text conditioning, guidance.
    """)
