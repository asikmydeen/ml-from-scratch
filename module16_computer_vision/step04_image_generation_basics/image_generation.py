"""
Image Generation Basics: VAE and GAN on MNIST

This script demonstrates:
1. Building and training a Variational Autoencoder (VAE) on MNIST
2. Sampling from the VAE latent space to generate new digits
3. Interpolating between digits in latent space
4. Building and training a simple GAN on MNIST
5. Visualizing the latent space structure

Requirements: torch, torchvision, numpy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import time


# ==============================================================================
# PART 1: Variational Autoencoder (VAE)
# ==============================================================================

class VAEEncoder(nn.Module):
    """Encoder: Image -> (mu, log_var) in latent space."""

    def __init__(self, latent_dim=20):
        super().__init__()
        self.fc1 = nn.Linear(784, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        mu = self.fc_mu(x)
        log_var = self.fc_logvar(x)
        return mu, log_var


class VAEDecoder(nn.Module):
    """Decoder: Latent vector -> Reconstructed image."""

    def __init__(self, latent_dim=20):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, 256)
        self.fc2 = nn.Linear(256, 512)
        self.fc3 = nn.Linear(512, 784)

    def forward(self, z):
        x = F.relu(self.fc1(z))
        x = F.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        x = x.view(x.size(0), 1, 28, 28)
        return x


class VAE(nn.Module):
    """
    Full VAE: Encoder + Reparameterization + Decoder.

    The reparameterization trick: instead of sampling z ~ N(mu, sigma),
    compute z = mu + sigma * epsilon, where epsilon ~ N(0, 1).
    This keeps the sampling step differentiable.
    """

    def __init__(self, latent_dim=20):
        super().__init__()
        self.encoder = VAEEncoder(latent_dim)
        self.decoder = VAEDecoder(latent_dim)
        self.latent_dim = latent_dim

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        epsilon = torch.randn_like(std)
        return mu + std * epsilon

    def forward(self, x):
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        reconstruction = self.decoder(z)
        return reconstruction, mu, log_var

    def generate(self, num_samples, device):
        """Generate new images by sampling from the prior N(0, 1)."""
        z = torch.randn(num_samples, self.latent_dim).to(device)
        with torch.no_grad():
            return self.decoder(z)


def vae_loss_function(reconstruction, original, mu, log_var):
    """
    VAE Loss = Reconstruction Loss + KL Divergence.

    Reconstruction: how well the decoder reconstructs the input (BCE).
    KL Divergence: how close the learned distribution is to N(0, 1).
    """
    recon_loss = F.binary_cross_entropy(
        reconstruction.view(-1, 784), original.view(-1, 784), reduction='sum'
    )
    kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    return recon_loss + kl_loss, recon_loss, kl_loss


def train_vae(device, num_epochs=20, latent_dim=20):
    """Train the VAE on MNIST."""
    print("=" * 70)
    print("PART 1: Training Variational Autoencoder (VAE)")
    print("=" * 70)

    transform = transforms.Compose([transforms.ToTensor()])
    trainset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=128, shuffle=True, num_workers=2
    )

    print(f"\nDataset: MNIST ({len(trainset):,} training images, 28x28 grayscale)")
    print(f"Latent dimension: {latent_dim}")
    print(f"Epochs: {num_epochs}")

    vae = VAE(latent_dim=latent_dim).to(device)
    optimizer = optim.Adam(vae.parameters(), lr=1e-3)

    total_params = sum(p.numel() for p in vae.parameters())
    print(f"Total parameters: {total_params:,}")
    print(f"\nVAE Architecture:")
    print(f"  Encoder: 784 -> 512 -> 256 -> (mu: {latent_dim}, logvar: {latent_dim})")
    print(f"  Decoder: {latent_dim} -> 256 -> 512 -> 784")
    print(f"  Loss = Reconstruction (BCE) + KL Divergence")

    print(f"\nTraining...")
    print("-" * 60)

    for epoch in range(num_epochs):
        vae.train()
        total_loss = 0
        total_recon = 0
        total_kl = 0
        start_time = time.time()

        for images, _ in trainloader:
            images = images.to(device)
            reconstruction, mu, log_var = vae(images)
            loss, recon_loss, kl_loss = vae_loss_function(reconstruction, images, mu, log_var)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()

        avg_loss = total_loss / len(trainset)
        avg_recon = total_recon / len(trainset)
        avg_kl = total_kl / len(trainset)
        elapsed = time.time() - start_time

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{num_epochs} | "
                  f"Loss: {avg_loss:.2f} | Recon: {avg_recon:.2f} | "
                  f"KL: {avg_kl:.2f} | Time: {elapsed:.1f}s")

    print("-" * 60)
    print("VAE training complete!")
    return vae


def demonstrate_vae(vae, device):
    """Show what the VAE learned."""
    print("\n" + "=" * 70)
    print("PART 2: VAE Results - Generation and Interpolation")
    print("=" * 70)

    vae.eval()

    # Generate new digits
    print("\n--- Generating New Digits from Random Latent Vectors ---")
    generated = vae.generate(10, device).cpu().numpy()
    print("Generated 10 digit images from random samples of N(0, 1)")
    print("Pixel intensity (avg per image):")
    for i in range(10):
        intensity = generated[i].mean()
        active_pixels = (generated[i] > 0.3).mean() * 100
        print(f"  Image {i}: avg intensity = {intensity:.3f}, active pixels = {active_pixels:.1f}%")

    # Reconstruct test images
    print("\n--- Reconstruction Quality ---")
    testset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transforms.ToTensor()
    )
    digit_examples = {}
    for img, label in testset:
        if label not in digit_examples:
            digit_examples[label] = img
        if len(digit_examples) == 10:
            break

    print("Reconstruction error per digit (MSE):")
    for digit in range(10):
        img = digit_examples[digit].unsqueeze(0).to(device)
        with torch.no_grad():
            recon, _, _ = vae(img)
        mse = F.mse_loss(recon, img).item()
        print(f"  Digit {digit}: MSE = {mse:.4f}")

    # Interpolation in latent space
    print("\n--- Latent Space Interpolation ---")
    print("Interpolating between digit 0 and digit 1:")
    img_0 = digit_examples[0].unsqueeze(0).to(device)
    img_1 = digit_examples[1].unsqueeze(0).to(device)

    with torch.no_grad():
        mu_0, _ = vae.encoder(img_0)
        mu_1, _ = vae.encoder(img_1)

    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        z_interp = (1 - alpha) * mu_0 + alpha * mu_1
        with torch.no_grad():
            interp_img = vae.decoder(z_interp)
        intensity = interp_img.mean().item()
        print(f"  alpha={alpha:.2f}: avg pixel intensity = {intensity:.3f}")

    # Latent space analysis
    print("\n--- Latent Space Analysis ---")
    all_mus = []
    all_labels = []
    testloader = torch.utils.data.DataLoader(testset, batch_size=256, shuffle=False)

    with torch.no_grad():
        for images, labels in testloader:
            mu, _ = vae.encoder(images.to(device))
            all_mus.append(mu.cpu().numpy())
            all_labels.append(labels.numpy())

    all_mus = np.concatenate(all_mus, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    print(f"  Encoded {len(all_mus)} test images to {vae.latent_dim}-dim latent space")
    print("\n  Distance between digit classes in latent space:")
    class_means = {}
    for digit in range(10):
        class_means[digit] = all_mus[all_labels == digit].mean(axis=0)

    pairs = [(0, 1), (0, 8), (3, 8), (4, 9), (1, 7)]
    for d1, d2 in pairs:
        dist = np.linalg.norm(class_means[d1] - class_means[d2])
        print(f"    Distance({d1}, {d2}) = {dist:.2f}")

    print("\n  Similar-looking digits tend to be closer in latent space.")


# ==============================================================================
# PART 3: Simple GAN
# ==============================================================================

class Generator(nn.Module):
    """Generator: Random noise -> Fake image."""

    def __init__(self, latent_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(256),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(512),
            nn.Linear(512, 784),
            nn.Tanh()
        )
        self.latent_dim = latent_dim

    def forward(self, z):
        return self.net(z).view(-1, 1, 28, 28)


class Discriminator(nn.Module):
    """Discriminator: Image -> Real or Fake probability."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, img):
        return self.net(img.view(img.size(0), -1))


def train_gan(device, num_epochs=20, latent_dim=64):
    """Train the GAN on MNIST."""
    print("\n" + "=" * 70)
    print("PART 3: Training Generative Adversarial Network (GAN)")
    print("=" * 70)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])  # Scale to [-1, 1]
    ])
    trainset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=128, shuffle=True, num_workers=2
    )

    generator = Generator(latent_dim).to(device)
    discriminator = Discriminator().to(device)

    print(f"\nGenerator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
    print(f"\n  Generator:     noise({latent_dim}) -> 256 -> 512 -> 784")
    print(f"  Discriminator: 784 -> 512 -> 256 -> 1 (real/fake)")

    opt_g = optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    print(f"\nTraining for {num_epochs} epochs...")
    print("-" * 60)

    for epoch in range(num_epochs):
        g_losses = []
        d_losses = []
        d_real_accs = []
        d_fake_accs = []
        start_time = time.time()

        for real_images, _ in trainloader:
            batch_size = real_images.size(0)
            real_images = real_images.to(device)
            real_labels = torch.ones(batch_size, 1).to(device)
            fake_labels = torch.zeros(batch_size, 1).to(device)

            # Train Discriminator
            d_real_output = discriminator(real_images)
            d_real_loss = criterion(d_real_output, real_labels)

            noise = torch.randn(batch_size, latent_dim).to(device)
            fake_images = generator(noise)
            d_fake_output = discriminator(fake_images.detach())
            d_fake_loss = criterion(d_fake_output, fake_labels)

            d_loss = d_real_loss + d_fake_loss
            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            # Train Generator
            noise = torch.randn(batch_size, latent_dim).to(device)
            fake_images = generator(noise)
            g_output = discriminator(fake_images)
            g_loss = criterion(g_output, real_labels)

            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()

            g_losses.append(g_loss.item())
            d_losses.append(d_loss.item())
            d_real_accs.append((d_real_output > 0.5).float().mean().item())
            d_fake_accs.append((d_fake_output < 0.5).float().mean().item())

        elapsed = time.time() - start_time

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{num_epochs} | "
                  f"G Loss: {np.mean(g_losses):.4f} | "
                  f"D Loss: {np.mean(d_losses):.4f} | "
                  f"D(real): {np.mean(d_real_accs):.2f} | "
                  f"D(fake): {np.mean(d_fake_accs):.2f} | "
                  f"Time: {elapsed:.1f}s")

    print("-" * 60)
    print("GAN training complete!")
    return generator, discriminator


def demonstrate_gan(generator, device, latent_dim=64):
    """Show what the GAN learned."""
    print("\n" + "=" * 70)
    print("PART 4: GAN Results")
    print("=" * 70)

    generator.eval()

    print("\n--- Generated Samples ---")
    noise = torch.randn(10, latent_dim).to(device)
    with torch.no_grad():
        generated = generator(noise)
    generated = (generated.cpu().numpy() + 1) / 2  # [-1,1] -> [0,1]

    print("Generated 10 digit images from random noise vectors:")
    for i in range(10):
        intensity = generated[i].mean()
        print(f"  Image {i}: avg intensity = {intensity:.3f}, "
              f"range = [{generated[i].min():.3f}, {generated[i].max():.3f}]")

    print("\n--- GAN Latent Space Interpolation ---")
    z1 = torch.randn(1, latent_dim).to(device)
    z2 = torch.randn(1, latent_dim).to(device)

    print("Interpolating between two random noise vectors:")
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        z_interp = (1 - alpha) * z1 + alpha * z2
        with torch.no_grad():
            interp_img = generator(z_interp)
        intensity = (interp_img.cpu().numpy() + 1).mean() / 2
        print(f"  alpha={alpha:.2f}: avg intensity = {intensity:.3f}")


# ==============================================================================
# PART 5: Comparison
# ==============================================================================

def compare_vae_gan(vae, generator, device):
    """Compare VAE and GAN outputs."""
    print("\n" + "=" * 70)
    print("PART 5: VAE vs GAN Comparison")
    print("=" * 70)

    vae.eval()
    generator.eval()

    vae_samples = vae.generate(100, device).cpu().numpy()

    noise = torch.randn(100, generator.latent_dim).to(device)
    with torch.no_grad():
        gan_samples = generator(noise).cpu().numpy()
    gan_samples = (gan_samples + 1) / 2

    print("\nSample Statistics (100 generated images each):")
    print(f"  {'Metric':<25s} | {'VAE':>10s} | {'GAN':>10s}")
    print("  " + "-" * 50)

    metrics = [
        ("Mean pixel intensity", vae_samples.mean(), gan_samples.mean()),
        ("Pixel std (sharpness)", vae_samples.std(), gan_samples.std()),
        ("Max pixel value", vae_samples.max(), gan_samples.max()),
    ]
    for name, v, g in metrics:
        print(f"  {name:<25s} | {v:10.4f} | {g:10.4f}")

    vae_active = (vae_samples > 0.3).mean() * 100
    gan_active = (gan_samples > 0.3).mean() * 100
    print(f"  {'Active pixels (>0.3) %':<25s} | {vae_active:9.1f}% | {gan_active:9.1f}%")

    print("""
    Observations:
    - VAE: BLURRIER images (lower std) because reconstruction loss averages.
    - GAN: SHARPER images (higher std) because adversarial loss rewards realism.
    - VAE: smoother latent space (KL regularization -> easier interpolation).
    - GAN: no explicit latent space regularization (interpolation less reliable).
    - Both paved the way for DIFFUSION MODELS (Module 17).
    """)


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    print("IMAGE GENERATION: VAE AND GAN")
    print("=" * 70)
    print("Building generative models that create new images from scratch")
    print()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Train and demonstrate VAE
    vae = train_vae(device, num_epochs=20, latent_dim=20)
    demonstrate_vae(vae, device)

    # Train and demonstrate GAN
    generator, discriminator = train_gan(device, num_epochs=20, latent_dim=64)
    demonstrate_gan(generator, device, latent_dim=64)

    # Compare
    compare_vae_gan(vae, generator, device)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
    Key takeaways:

    1. VAE learns a smooth latent space via encoder -> distribution -> decoder.
       Good for interpolation, but outputs are blurry.

    2. GAN uses adversarial training (Generator vs Discriminator).
       Sharp outputs, but unstable training and mode collapse risk.

    3. LATENT SPACE: compressed representation where sampling and
       interpolation produce valid images. Central to all generative AI.

    4. REPARAMETERIZATION TRICK: z = mu + sigma * epsilon makes
       VAE sampling differentiable for backpropagation.

    5. Both approaches are stepping stones to DIFFUSION MODELS,
       which combine stable training with high-quality generation.
    """)
