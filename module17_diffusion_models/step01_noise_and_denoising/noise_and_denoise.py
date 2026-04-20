"""
Noise and Denoising - The Foundation of Diffusion Models

This script demonstrates:
1. The forward diffusion process (adding noise step by step)
2. Linear and cosine noise schedules
3. The "jump to any timestep" shortcut
4. Signal-to-noise ratio at each timestep
5. Reversibility of the noise process when noise is known

Requirements: torch, torchvision, numpy
"""

import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
import math


# ==============================================================================
# PART 1: Noise Schedules
# ==============================================================================

def linear_beta_schedule(T, beta_start=1e-4, beta_end=0.02):
    """
    Linear noise schedule: beta increases linearly from beta_start to beta_end.
    This is the original DDPM schedule.
    """
    return torch.linspace(beta_start, beta_end, T)


def cosine_beta_schedule(T, s=0.008):
    """
    Cosine noise schedule (from 'Improved DDPM' paper).
    More gradual noise addition, especially in early steps.
    Produces better results than linear schedule.
    """
    steps = torch.arange(T + 1, dtype=torch.float64) / T
    alphas_bar = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    alphas_bar = alphas_bar / alphas_bar[0]
    betas = 1 - (alphas_bar[1:] / alphas_bar[:-1])
    return torch.clip(betas, 0.0001, 0.999).float()


def compute_schedule_params(betas):
    """Compute all derived quantities from the beta schedule."""
    alphas = 1.0 - betas
    alphas_bar = torch.cumprod(alphas, dim=0)  # Cumulative product

    # sqrt versions (used in the formulas)
    sqrt_alphas_bar = torch.sqrt(alphas_bar)
    sqrt_one_minus_alphas_bar = torch.sqrt(1.0 - alphas_bar)

    return {
        'betas': betas,
        'alphas': alphas,
        'alphas_bar': alphas_bar,
        'sqrt_alphas_bar': sqrt_alphas_bar,
        'sqrt_one_minus_alphas_bar': sqrt_one_minus_alphas_bar,
    }


def demonstrate_schedules():
    """Compare linear and cosine noise schedules."""
    print("=" * 70)
    print("PART 1: Noise Schedules")
    print("=" * 70)

    T = 1000

    # Linear schedule
    linear_betas = linear_beta_schedule(T)
    linear_params = compute_schedule_params(linear_betas)

    # Cosine schedule
    cosine_betas = cosine_beta_schedule(T)
    cosine_params = compute_schedule_params(cosine_betas)

    print(f"\nTotal timesteps: T = {T}")
    print(f"\n{'Timestep':>10s} | {'Linear alpha_bar':>16s} | {'Cosine alpha_bar':>16s} | {'Linear SNR':>10s} | {'Cosine SNR':>10s}")
    print("-" * 70)

    for t in [0, 50, 100, 200, 300, 500, 700, 900, 999]:
        l_ab = linear_params['alphas_bar'][t].item()
        c_ab = cosine_params['alphas_bar'][t].item()

        # Signal-to-noise ratio
        l_snr = l_ab / (1 - l_ab) if l_ab < 0.9999 else float('inf')
        c_snr = c_ab / (1 - c_ab) if c_ab < 0.9999 else float('inf')

        l_snr_str = f"{l_snr:.2f}" if l_snr < 1000 else ">>>"
        c_snr_str = f"{c_snr:.2f}" if c_snr < 1000 else ">>>"

        print(f"  t={t:4d}    | {l_ab:16.6f} | {c_ab:16.6f} | {l_snr_str:>10s} | {c_snr_str:>10s}")

    print("""
    Observations:
    - Linear schedule: alpha_bar drops quickly, signal destroyed fast
    - Cosine schedule: more gradual, preserves signal longer
    - At t=999: both approach 0 (pure noise)
    - SNR decreases monotonically (more noise, less signal)

    The cosine schedule is generally preferred because:
    1. It preserves fine details longer (gentler early steps)
    2. The image is not "mostly noise" until later timesteps
    3. This gives the network more useful signal to learn from
    """)

    return linear_params, cosine_params


# ==============================================================================
# PART 2: Forward Diffusion Process
# ==============================================================================

def add_noise(x_0, t, schedule_params):
    """
    Add noise to image x_0 at timestep t using the "jump to any timestep" formula:
      x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon

    Args:
        x_0: clean image tensor (C, H, W) or (B, C, H, W)
        t: timestep (int)
        schedule_params: dict from compute_schedule_params

    Returns:
        x_t: noisy image
        epsilon: the noise that was added (useful for training)
    """
    sqrt_ab = schedule_params['sqrt_alphas_bar'][t]
    sqrt_one_minus_ab = schedule_params['sqrt_one_minus_alphas_bar'][t]

    # Sample random Gaussian noise
    epsilon = torch.randn_like(x_0)

    # Apply the forward diffusion formula
    x_t = sqrt_ab * x_0 + sqrt_one_minus_ab * epsilon

    return x_t, epsilon


def demonstrate_forward_diffusion():
    """Show the forward diffusion process on a real image."""
    print("\n" + "=" * 70)
    print("PART 2: Forward Diffusion Process")
    print("=" * 70)

    # Load a CIFAR-10 image
    transform = transforms.ToTensor()
    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform
    )

    classes = ('airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck')

    # Get a sample image
    image, label = testset[0]
    print(f"\nOriginal image: {classes[label]} ({image.shape})")
    print(f"Pixel range: [{image.min():.3f}, {image.max():.3f}]")
    print(f"Mean pixel value: {image.mean():.3f}")

    # Set up noise schedule
    T = 1000
    betas = cosine_beta_schedule(T)
    params = compute_schedule_params(betas)

    # Add noise at different timesteps
    timesteps = [0, 50, 100, 200, 300, 500, 700, 900, 999]

    print(f"\nNoising progression (T={T}, cosine schedule):")
    print(f"{'t':>5s} | {'alpha_bar':>10s} | {'signal %':>8s} | {'noise %':>8s} | {'MSE':>8s} | {'pixel range':>20s}")
    print("-" * 70)

    for t in timesteps:
        if t == 0:
            x_t = image
            mse = 0.0
        else:
            x_t, epsilon = add_noise(image, t, params)
            mse = ((x_t - image) ** 2).mean().item()

        ab = params['alphas_bar'][t].item()
        signal_pct = ab * 100
        noise_pct = (1 - ab) * 100
        pix_min = x_t.min().item()
        pix_max = x_t.max().item()

        print(f"  {t:4d} | {ab:10.6f} | {signal_pct:7.2f}% | {noise_pct:7.2f}% | "
              f"{mse:8.4f} | [{pix_min:.3f}, {pix_max:.3f}]")

    print("""
    Key observations:
    - At t=0: pure signal, no noise (original image)
    - As t increases: signal decreases, noise increases
    - At t=999: nearly pure noise (alpha_bar near 0)
    - MSE (distance from original) increases monotonically
    - Pixel range expands beyond [0,1] due to added Gaussian noise
    """)

    return image, params


# ==============================================================================
# PART 3: Visualizing Noise at Different Levels
# ==============================================================================

def visualize_noise_levels(image, params):
    """Show detailed statistics of noise at different levels."""
    print("\n" + "=" * 70)
    print("PART 3: Noise Level Analysis")
    print("=" * 70)

    T = len(params['betas'])
    timesteps = [0, 100, 300, 500, 700, 900, 999]

    print("\nDetailed pixel statistics at each noise level:")
    print("-" * 60)

    for t in timesteps:
        if t == 0:
            x_t = image
            noise_energy = 0.0
        else:
            x_t, epsilon = add_noise(image, t, params)
            noise_energy = epsilon.pow(2).mean().item()

        # Compute statistics
        mean = x_t.mean().item()
        std = x_t.std().item()
        pix_min = x_t.min().item()
        pix_max = x_t.max().item()

        # How many pixels are in "normal" range [0, 1]?
        in_range = ((x_t >= 0) & (x_t <= 1)).float().mean().item() * 100

        ab = params['alphas_bar'][t].item()

        print(f"\n  t = {t:4d} (alpha_bar = {ab:.4f}):")
        print(f"    Mean: {mean:.4f}, Std: {std:.4f}")
        print(f"    Range: [{pix_min:.3f}, {pix_max:.3f}]")
        print(f"    Pixels in [0,1]: {in_range:.1f}%")
        if t > 0:
            print(f"    Noise energy: {noise_energy:.4f}")

        # ASCII visualization of pixel distribution
        pixel_vals = x_t.flatten().numpy()
        bins = np.linspace(-2, 2, 21)
        hist, _ = np.histogram(pixel_vals, bins=bins)
        max_count = hist.max()

        if t in [0, 500, 999]:
            print(f"    Pixel distribution:")
            for i in range(len(hist)):
                bar_len = int(hist[i] / max_count * 30) if max_count > 0 else 0
                bar = "#" * bar_len
                print(f"      [{bins[i]:+.1f},{bins[i+1]:+.1f}): {bar}")


# ==============================================================================
# PART 4: Reversibility Demonstration
# ==============================================================================

def demonstrate_reversibility(image, params):
    """Show that the process is reversible when noise is known."""
    print("\n" + "=" * 70)
    print("PART 4: Reversibility (When Noise is Known)")
    print("=" * 70)

    print("""
    If we KNOW the exact noise epsilon that was added, we can perfectly
    recover the original image:

    Forward:  x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1-alpha_bar_t) * epsilon
    Reverse:  x_0 = (x_t - sqrt(1-alpha_bar_t) * epsilon) / sqrt(alpha_bar_t)
    """)

    timesteps = [100, 500, 999]

    for t in timesteps:
        # Add noise
        x_t, epsilon = add_noise(image, t, params)

        # Recover original using known noise
        sqrt_ab = params['sqrt_alphas_bar'][t]
        sqrt_one_minus_ab = params['sqrt_one_minus_alphas_bar'][t]

        x_0_recovered = (x_t - sqrt_one_minus_ab * epsilon) / sqrt_ab

        # Check recovery quality
        mse = ((x_0_recovered - image) ** 2).mean().item()
        max_error = (x_0_recovered - image).abs().max().item()

        print(f"  t = {t:4d}: Recovery MSE = {mse:.2e}, Max pixel error = {max_error:.2e}")
        if mse < 1e-10:
            print(f"           PERFECT recovery (floating point precision)")

    print("""
    The recovery is numerically perfect (within floating-point precision).
    This proves that no information is truly destroyed -- it is just
    scrambled by the noise. The neural network's job in a diffusion model
    is to ESTIMATE the noise epsilon (since it does not know the true noise
    at generation time).
    """)


# ==============================================================================
# PART 5: Signal and Noise Components
# ==============================================================================

def decompose_signal_noise(image, params):
    """Show the signal and noise components separately."""
    print("\n" + "=" * 70)
    print("PART 5: Signal and Noise Decomposition")
    print("=" * 70)

    print("""
    x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
          ^^^^^^^^^^^^^^^^^^^^^^^^   ^^^^^^^^^^^^^^^^^^^^^^^^^^^
            SIGNAL component             NOISE component
    """)

    timesteps = [100, 300, 500, 700, 999]

    print(f"{'t':>5s} | {'signal_weight':>13s} | {'noise_weight':>12s} | {'signal_energy':>13s} | {'noise_energy':>12s} | {'SNR':>8s}")
    print("-" * 75)

    for t in timesteps:
        sqrt_ab = params['sqrt_alphas_bar'][t].item()
        sqrt_one_minus_ab = params['sqrt_one_minus_alphas_bar'][t].item()

        # The weights
        signal_weight = sqrt_ab
        noise_weight = sqrt_one_minus_ab

        # Actual energy contributions
        signal_energy = (signal_weight ** 2) * (image ** 2).mean().item()
        noise_energy = noise_weight ** 2  # E[epsilon^2] = 1

        # Signal-to-noise ratio in dB
        snr = signal_energy / noise_energy if noise_energy > 0 else float('inf')
        snr_db = 10 * math.log10(snr) if snr > 0 and snr < float('inf') else float('inf')

        print(f"  {t:4d} | {signal_weight:13.4f} | {noise_weight:12.4f} | "
              f"{signal_energy:13.4f} | {noise_energy:12.4f} | {snr_db:7.1f} dB")

    print("""
    As timestep increases:
    - Signal weight decreases -> original image fades
    - Noise weight increases -> random noise dominates
    - SNR (signal-to-noise ratio) decreases
    - At high t, the network must reconstruct the image
      from almost pure noise (the hardest timesteps)
    """)


# ==============================================================================
# PART 6: Multiple Images Same Noise Level
# ==============================================================================

def same_noise_different_images(params):
    """Show that different images at the same noise level look similar."""
    print("\n" + "=" * 70)
    print("PART 6: Different Images, Same Noise Level")
    print("=" * 70)

    transform = transforms.ToTensor()
    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=False, transform=transform
    )
    classes = ('airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck')

    # Get 5 different images
    images_and_labels = []
    seen_labels = set()
    for img, label in testset:
        if label not in seen_labels:
            images_and_labels.append((img, label))
            seen_labels.add(label)
        if len(images_and_labels) == 5:
            break

    print("\nAt high noise levels, all images converge to the same distribution:")
    print("(showing mean pixel correlation between pairs of noised images)")

    for t in [0, 100, 500, 900, 999]:
        noised_images = []
        for img, _ in images_and_labels:
            if t == 0:
                noised_images.append(img.flatten().numpy())
            else:
                x_t, _ = add_noise(img, t, params)
                noised_images.append(x_t.flatten().numpy())

        # Compute average pairwise correlation
        correlations = []
        for i in range(len(noised_images)):
            for j in range(i + 1, len(noised_images)):
                corr = np.corrcoef(noised_images[i], noised_images[j])[0, 1]
                correlations.append(corr)

        avg_corr = np.mean(correlations)
        img_names = ", ".join(classes[l] for _, l in images_and_labels)

        print(f"  t={t:4d}: avg correlation = {avg_corr:.4f}")

    print("""
    At t=0, images are uncorrelated (different content).
    At high t, images become MORE correlated because they are mostly noise.
    At t=999, all images are nearly indistinguishable from pure noise.

    This is why diffusion generation works: at t=T, it does not matter
    what image you started from. You can start from ANY noise sample
    and denoise it into a valid image.
    """)


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    print("NOISE AND DENOISING: Foundation of Diffusion Models")
    print("=" * 70)
    print("Understanding the forward diffusion process step by step")
    print()

    # Part 1: Compare noise schedules
    linear_params, cosine_params = demonstrate_schedules()

    # Part 2: Forward diffusion on a real image
    image, params = demonstrate_forward_diffusion()

    # Part 3: Detailed noise level analysis
    visualize_noise_levels(image, params)

    # Part 4: Reversibility
    demonstrate_reversibility(image, params)

    # Part 5: Signal-noise decomposition
    decompose_signal_noise(image, params)

    # Part 6: Convergence of different images under noise
    same_noise_different_images(params)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
    Key takeaways:

    1. FORWARD PROCESS: gradually add Gaussian noise over T timesteps,
       destroying the image until it becomes pure noise.

    2. NOISE SCHEDULE: controls the speed of destruction. Cosine schedule
       is gentler and produces better results than linear.

    3. JUMP SHORTCUT: x_t = sqrt(alpha_bar_t)*x_0 + sqrt(1-alpha_bar_t)*noise
       Go directly to any timestep without computing intermediates.

    4. REVERSIBILITY: if you know the noise, you can perfectly recover
       the original. The neural network's job is to ESTIMATE the noise.

    5. AT HIGH NOISE: all images converge to the same distribution (N(0,I)),
       which is why generation can start from any random noise sample.

    Next step (Step 02): Build a neural network (U-Net) that learns to
    predict the noise, enabling the reverse denoising process.
    """)
