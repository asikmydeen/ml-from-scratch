//! AdamW optimizer — the standard optimizer for training transformers.
//!
//! # What is AdamW?
//!
//! AdamW is Adam with *decoupled* weight decay. In the original Adam paper, weight
//! decay was mixed into the gradient update (L2 regularization). Loshchilov & Hutter
//! (2019) showed that separating weight decay from the adaptive learning rate update
//! ("decoupled weight decay") leads to better generalization.
//!
//! We wrap candle_nn's built-in AdamW implementation rather than reimplementing it,
//! since candle already handles the tricky parts (moment tracking, bias correction,
//! decoupled weight decay). This wrapper provides a simpler API tailored to our
//! training loop.

use candle_core::Var;
use candle_nn::optim::{Optimizer, ParamsAdamW};

/// Wrapper around candle_nn's AdamW optimizer with a simplified interface.
///
/// # AdamW Algorithm (for reference)
///
/// For each parameter θ with gradient g at step t:
///   1. m_t = β₁ · m_{t-1} + (1 - β₁) · g          (update biased first moment)
///   2. v_t = β₂ · v_{t-1} + (1 - β₂) · g²          (update biased second moment)
///   3. m̂_t = m_t / (1 - β₁^t)                       (bias-corrected first moment)
///   4. v̂_t = v_t / (1 - β₂^t)                       (bias-corrected second moment)
///   5. θ_t = θ_{t-1} - lr · m̂_t / (√v̂_t + ε)       (adaptive gradient step)
///   6. θ_t = θ_t - lr · λ · θ_{t-1}                 (decoupled weight decay)
///
/// The key difference from Adam: step 6 applies weight decay *directly* to the
/// parameters, not through the gradient. This prevents the adaptive learning rate
/// from scaling the regularization, which improves training stability.
pub struct AdamW {
    /// The underlying candle_nn AdamW optimizer that does the heavy lifting.
    inner: candle_nn::optim::AdamW,
}

impl AdamW {
    /// Create a new AdamW optimizer.
    ///
    /// # Arguments
    /// - `params`: The trainable parameters (Vars) from the model
    /// - `lr`: Learning rate (typically 3e-4 to 6e-4 for GPT pretraining)
    /// - `weight_decay`: L2 penalty coefficient (typically 0.1 for GPT)
    ///
    /// Uses standard defaults: β₁=0.9, β₂=0.999, ε=1e-8.
    /// For GPT training, β₂=0.95 is sometimes used (GPT-3 paper), but 0.999
    /// works well for most cases.
    pub fn new(params: Vec<Var>, lr: f64, weight_decay: f64) -> candle_core::Result<Self> {
        let adam_params = ParamsAdamW {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
        };
        let inner = candle_nn::optim::AdamW::new(params, adam_params)?;
        Ok(Self { inner })
    }

    /// Create a new AdamW optimizer with full control over all hyperparameters.
    ///
    /// # Arguments
    /// - `params`: The trainable parameters
    /// - `lr`: Learning rate
    /// - `beta1`: Exponential decay rate for the first moment (mean of gradients)
    /// - `beta2`: Exponential decay rate for the second moment (variance of gradients)
    /// - `eps`: Small constant for numerical stability in the denominator
    /// - `weight_decay`: Decoupled weight decay coefficient
    pub fn new_with_params(
        params: Vec<Var>,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
    ) -> candle_core::Result<Self> {
        let adam_params = ParamsAdamW {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
        };
        let inner = candle_nn::optim::AdamW::new(params, adam_params)?;
        Ok(Self { inner })
    }

    /// Perform a single optimization step.
    ///
    /// This computes gradients from the loss via backpropagation, then updates
    /// all parameters using the AdamW algorithm. Internally calls candle's
    /// `backward_step` which does both `loss.backward()` and the parameter update.
    pub fn backward_step(&mut self, loss: &candle_core::Tensor) -> candle_core::Result<()> {
        self.inner.backward_step(loss)
    }

    /// Update the learning rate (used by the LR scheduler).
    ///
    /// This is called every training step to implement learning rate schedules
    /// like cosine annealing with warmup.
    pub fn set_lr(&mut self, lr: f64) {
        self.inner.set_learning_rate(lr);
    }

    /// Get the current learning rate.
    pub fn learning_rate(&self) -> f64 {
        self.inner.learning_rate()
    }
}
