//! Learning rate scheduling — cosine annealing with linear warmup.
//!
//! # Why schedule the learning rate?
//!
//! A constant learning rate is suboptimal for training transformers:
//! - **Too high early on**: Random weights mean huge gradients — large LR causes instability
//! - **Too high late**: When we're near a good minimum, large steps overshoot
//!
//! The standard approach (used in GPT-2, GPT-3, LLaMA, etc.) is:
//! 1. **Linear warmup**: Gradually increase LR from near-zero to the peak LR over
//!    the first few hundred/thousand steps. This prevents early instability.
//! 2. **Cosine decay**: Smoothly decrease LR following a cosine curve down to a
//!    minimum LR. The cosine shape gives a "slow start, fast middle, slow end"
//!    decay that works well in practice.
//!
//! ```text
//! LR
//! ^
//! |     /‾‾‾‾\
//! |    /       \
//! |   /         ‾‾‾\_____
//! |  /                    ‾‾‾--___
//! | /                              min_lr
//! +--+----------+--------------------> step
//!    warmup     peak          total_steps
//! ```

use std::f64::consts::PI;

/// Cosine learning rate schedule with linear warmup.
///
/// This is the standard LR schedule for transformer pretraining.
/// GPT-3 used warmup over 375M tokens with cosine decay to 10% of peak LR.
pub struct CosineSchedule {
    /// Number of steps for the linear warmup phase.
    warmup_steps: usize,
    /// Total number of training steps (warmup + cosine decay).
    total_steps: usize,
    /// Peak learning rate (reached at the end of warmup).
    max_lr: f64,
    /// Minimum learning rate (floor during and after cosine decay).
    min_lr: f64,
}

impl CosineSchedule {
    /// Create a new cosine schedule with linear warmup.
    ///
    /// # Arguments
    /// - `warmup_steps`: Number of steps to linearly increase LR from min_lr to max_lr
    /// - `total_steps`: Total training steps (must be > warmup_steps)
    /// - `max_lr`: Peak learning rate (e.g., 6e-4 for small GPT, 3e-4 for larger)
    /// - `min_lr`: Floor learning rate (typically max_lr / 10)
    ///
    /// # Panics
    /// Panics if `warmup_steps >= total_steps` or if `max_lr <= min_lr`.
    pub fn new(warmup_steps: usize, total_steps: usize, max_lr: f64, min_lr: f64) -> Self {
        assert!(
            warmup_steps < total_steps,
            "warmup_steps ({warmup_steps}) must be less than total_steps ({total_steps})"
        );
        assert!(
            max_lr > min_lr,
            "max_lr ({max_lr}) must be greater than min_lr ({min_lr})"
        );
        Self {
            warmup_steps,
            total_steps,
            max_lr,
            min_lr,
        }
    }

    /// Get the learning rate for a given training step.
    ///
    /// # Schedule phases
    ///
    /// 1. **Warmup** (step < warmup_steps):
    ///    LR increases linearly from min_lr to max_lr.
    ///    `lr = min_lr + (max_lr - min_lr) * (step / warmup_steps)`
    ///
    /// 2. **Cosine decay** (warmup_steps <= step < total_steps):
    ///    LR follows a half-cosine curve from max_lr down to min_lr.
    ///    `lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(π * progress))`
    ///    where progress = (step - warmup) / (total - warmup), going from 0 to 1.
    ///
    /// 3. **Post-training** (step >= total_steps):
    ///    Returns min_lr (flat floor).
    pub fn get_lr(&self, step: usize) -> f64 {
        if step < self.warmup_steps {
            // Phase 1: Linear warmup
            // Linearly interpolate between min_lr and max_lr.
            // At step 0 we get min_lr, at step warmup_steps-1 we approach max_lr.
            let warmup_ratio = step as f64 / self.warmup_steps as f64;
            self.min_lr + (self.max_lr - self.min_lr) * warmup_ratio
        } else if step < self.total_steps {
            // Phase 2: Cosine decay
            // Map the current position in the decay phase to [0, 1].
            let decay_steps = self.total_steps - self.warmup_steps;
            let decay_progress = (step - self.warmup_steps) as f64 / decay_steps as f64;

            // Cosine annealing formula:
            // cos(0) = 1 (start at max_lr), cos(π) = -1 (end at min_lr)
            // The (1 + cos) / 2 maps this to [1, 0], giving smooth decay.
            let cosine_factor = 0.5 * (1.0 + f64::cos(PI * decay_progress));
            self.min_lr + (self.max_lr - self.min_lr) * cosine_factor
        } else {
            // Phase 3: After training, hold at minimum LR.
            self.min_lr
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warmup_starts_at_min_lr() {
        let schedule = CosineSchedule::new(100, 1000, 6e-4, 6e-5);
        let lr = schedule.get_lr(0);
        assert!(
            (lr - 6e-5).abs() < 1e-10,
            "LR at step 0 should be min_lr, got {lr}"
        );
    }

    #[test]
    fn warmup_reaches_max_lr() {
        let schedule = CosineSchedule::new(100, 1000, 6e-4, 6e-5);
        // At exactly warmup_steps, we should be at max_lr (start of cosine phase)
        let lr = schedule.get_lr(100);
        assert!(
            (lr - 6e-4).abs() < 1e-10,
            "LR at warmup_steps should be max_lr, got {lr}"
        );
    }

    #[test]
    fn cosine_decays_to_min_lr() {
        let schedule = CosineSchedule::new(100, 1000, 6e-4, 6e-5);
        // At total_steps - 1, should be very close to min_lr
        let lr = schedule.get_lr(999);
        assert!(
            lr < 1e-4,
            "LR near total_steps should be close to min_lr, got {lr}"
        );
    }

    #[test]
    fn past_total_steps_returns_min_lr() {
        let schedule = CosineSchedule::new(100, 1000, 6e-4, 6e-5);
        let lr = schedule.get_lr(2000);
        assert!(
            (lr - 6e-5).abs() < 1e-10,
            "LR past total_steps should be min_lr, got {lr}"
        );
    }

    #[test]
    fn warmup_is_monotonically_increasing() {
        let schedule = CosineSchedule::new(100, 1000, 6e-4, 6e-5);
        let mut prev = 0.0;
        for step in 0..100 {
            let lr = schedule.get_lr(step);
            assert!(lr >= prev, "Warmup should be monotonically increasing");
            prev = lr;
        }
    }

    #[test]
    fn cosine_phase_is_monotonically_decreasing() {
        let schedule = CosineSchedule::new(100, 1000, 6e-4, 6e-5);
        let mut prev = f64::MAX;
        for step in 100..1000 {
            let lr = schedule.get_lr(step);
            assert!(
                lr <= prev + 1e-15, // tiny epsilon for floating point
                "Cosine phase should be monotonically decreasing at step {step}"
            );
            prev = lr;
        }
    }

    #[test]
    #[should_panic(expected = "warmup_steps")]
    fn panics_on_bad_warmup() {
        CosineSchedule::new(1000, 100, 6e-4, 6e-5);
    }

    #[test]
    #[should_panic(expected = "max_lr")]
    fn panics_on_bad_lr_range() {
        CosineSchedule::new(100, 1000, 1e-5, 1e-4);
    }
}
