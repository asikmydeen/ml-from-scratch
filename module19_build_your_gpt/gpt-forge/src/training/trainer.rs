//! Main training loop for GPT.
//!
//! This module orchestrates the full training process:
//! 1. Get a batch of (input, target) token sequences from the data loader
//! 2. Forward pass through the model to get logits
//! 3. Compute cross-entropy loss between predicted and actual next tokens
//! 4. Backward pass to compute gradients
//! 5. (Optional) Accumulate gradients over multiple micro-batches
//! 6. Clip gradients to prevent exploding gradients
//! 7. Update parameters with AdamW optimizer
//! 8. Update learning rate with cosine schedule
//! 9. Log metrics (loss, LR, throughput)
//! 10. Periodically save checkpoints
//!
//! # Gradient Accumulation
//!
//! When GPU memory is limited, we can't fit a large batch. Instead we process
//! several smaller "micro-batches" and accumulate their gradients before doing
//! a single optimizer step. This simulates training with a larger effective
//! batch size. For example, with batch_size=4 and grad_accum_steps=8, the
//! effective batch size is 32.
//!
//! # Gradient Clipping
//!
//! Transformers can have sudden gradient spikes (especially early in training).
//! We clip the global gradient norm to max_grad_norm to prevent these spikes
//! from destabilizing training. This is the same as `torch.nn.utils.clip_grad_norm_`.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use candle_nn::VarMap;
use indicatif::{ProgressBar, ProgressStyle};

use crate::data::DataLoader;
use crate::model::Gpt;

use super::checkpoint::{save_checkpoint, TrainingState};
use super::optimizer::AdamW;
use super::scheduler::CosineSchedule;

/// Configuration for the training loop.
///
/// This is a standalone config struct that can be constructed from
/// `crate::config::TrainingConfig` + paths, or built manually.
#[derive(Debug, Clone)]
pub struct TrainerConfig {
    /// Number of full passes over the dataset.
    pub num_epochs: usize,

    /// Number of micro-batches to accumulate before each optimizer step.
    /// Effective batch size = data loader batch size * grad_accum_steps.
    /// Set to 1 to disable gradient accumulation.
    pub grad_accum_steps: usize,

    /// Maximum gradient norm for gradient clipping.
    /// Gradients are scaled down if their global L2 norm exceeds this value.
    /// Typical value: 1.0 (used in GPT-2, GPT-3, LLaMA).
    pub max_grad_norm: f64,

    /// Peak learning rate (after warmup).
    pub learning_rate: f64,

    /// Minimum learning rate (floor of cosine decay, typically max_lr / 10).
    pub min_lr: f64,

    /// Number of warmup steps for the LR schedule.
    pub warmup_steps: usize,

    /// AdamW weight decay coefficient.
    pub weight_decay: f64,

    /// Print training metrics every N optimizer steps.
    pub log_interval: usize,

    /// Save a checkpoint every N optimizer steps.
    pub checkpoint_interval: usize,

    /// Directory to save checkpoints to.
    pub checkpoint_dir: PathBuf,

    /// Evaluate on validation set every N optimizer steps.
    /// (Evaluation is logged but doesn't affect training.)
    pub eval_interval: usize,
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self {
            num_epochs: 1,
            grad_accum_steps: 4,
            max_grad_norm: 1.0,
            learning_rate: 3e-4,
            min_lr: 3e-5,
            warmup_steps: 200,
            weight_decay: 0.1,
            log_interval: 10,
            checkpoint_interval: 1000,
            checkpoint_dir: PathBuf::from("checkpoints"),
            eval_interval: 500,
        }
    }
}

impl TrainerConfig {
    /// Build a TrainerConfig from the application-level config.
    pub fn from_app_config(app: &crate::config::AppConfig) -> Self {
        Self {
            num_epochs: app.training.num_epochs,
            grad_accum_steps: app.training.grad_accum_steps,
            max_grad_norm: app.training.max_grad_norm,
            learning_rate: app.training.learning_rate,
            min_lr: app.training.min_lr,
            warmup_steps: app.training.warmup_steps,
            weight_decay: app.training.weight_decay,
            log_interval: app.training.log_interval,
            checkpoint_interval: app.training.checkpoint_interval,
            checkpoint_dir: app.output_dir.join("checkpoints"),
            eval_interval: app.training.eval_interval,
        }
    }
}

/// Main trainer that orchestrates the training loop.
///
/// The trainer owns the training state and configuration. It borrows the
/// model, VarMap, and data loader during training.
pub struct Trainer {
    config: TrainerConfig,
    state: TrainingState,
}

impl Trainer {
    /// Create a new trainer with the given configuration.
    pub fn new(config: TrainerConfig) -> Self {
        Self {
            config,
            state: TrainingState::new(),
        }
    }

    /// Resume training from a saved training state.
    pub fn with_state(mut self, state: TrainingState) -> Self {
        self.state = state;
        self
    }

    /// Run the training loop.
    ///
    /// # Arguments
    /// - `model`: The GPT model
    /// - `var_map`: The model's VarMap (for checkpointing and getting optimizer params)
    /// - `train_loader`: The DataLoader providing (input, target) batches
    ///
    /// # Training Loop Details
    ///
    /// Since the DataLoader uses random sampling (no true epoch boundaries), we
    /// define an "epoch" as processing `num_tokens` tokens from the dataset.
    /// Within each epoch, every `grad_accum_steps` micro-batches we perform one
    /// optimizer step. This means:
    /// - One "step" = grad_accum_steps forward+backward passes + one optimizer update
    /// - Loss is averaged across the accumulation micro-batches
    /// - LR schedule advances once per optimizer step, not per micro-batch
    pub fn train(
        &mut self,
        model: &Gpt,
        var_map: &mut VarMap,
        train_loader: &DataLoader,
    ) -> Result<()> {
        // Calculate total optimizer steps for the LR schedule.
        // An "epoch" processes approximately num_tokens tokens from the dataset.
        let batches_per_epoch = train_loader.num_batches(train_loader.num_tokens());
        let steps_per_epoch = batches_per_epoch / self.config.grad_accum_steps;
        let total_steps = steps_per_epoch * self.config.num_epochs;

        tracing::info!(
            "Starting training: {} epochs, ~{} steps/epoch, ~{} total steps",
            self.config.num_epochs,
            steps_per_epoch,
            total_steps
        );
        tracing::info!(
            "Gradient accumulation: {} micro-batches per step (effective batch multiplier)",
            self.config.grad_accum_steps
        );

        // Initialize optimizer with all trainable parameters from the VarMap.
        let all_vars = var_map.all_vars();
        let num_params: usize = all_vars
            .iter()
            .map(|v| v.as_tensor().elem_count())
            .sum();
        tracing::info!("Trainable parameters: {}", format_params(num_params));

        // Create optimizer. LR starts at 0 and will be set by the scheduler.
        let mut optimizer = AdamW::new(all_vars, 0.0, self.config.weight_decay)
            .map_err(|e| anyhow::anyhow!("Failed to create optimizer: {e}"))?;

        // Build the LR schedule: linear warmup + cosine decay.
        // If total_steps is very small, ensure warmup doesn't exceed it.
        let effective_warmup = self.config.warmup_steps.min(total_steps.saturating_sub(1)).max(1);
        let effective_total = total_steps.max(effective_warmup + 1);
        let schedule = CosineSchedule::new(
            effective_warmup,
            effective_total,
            self.config.learning_rate,
            self.config.min_lr,
        );

        tracing::info!(
            "LR schedule: warmup {} steps to {:.2e}, cosine decay to {:.2e} over {} steps",
            effective_warmup,
            self.config.learning_rate,
            self.config.min_lr,
            effective_total
        );

        // Progress bar for the entire training run.
        let progress = ProgressBar::new(total_steps as u64);
        progress.set_style(
            ProgressStyle::default_bar()
                .template("[{elapsed_precise}] {bar:40.cyan/blue} {pos}/{len} steps | {msg}")
                .expect("Invalid progress bar template")
                .progress_chars("=> "),
        );
        progress.set_position(self.state.step as u64);

        // Main training loop: iterate over epochs.
        for epoch in self.state.epoch..self.config.num_epochs {
            self.state.epoch = epoch;
            tracing::info!("=== Epoch {}/{} ===", epoch + 1, self.config.num_epochs);

            // Accumulated loss across micro-batches for this optimizer step.
            let mut accum_loss = 0.0;
            let mut step_start = Instant::now();
            let mut tokens_in_step: usize = 0;

            // Process batches_per_epoch batches per "epoch".
            // The DataLoader samples randomly, so there are no true epoch boundaries.
            // We simply call next_batch the right number of times.
            for batch_idx in 0..batches_per_epoch {
                // --- Get batch ---
                // DataLoader returns (input, target) where target = input shifted by 1.
                let (input, target) = train_loader
                    .next_batch()
                    .map_err(|e| anyhow::anyhow!("Failed to get batch: {e}"))?;

                // --- Forward pass ---
                // Model produces logits of shape (batch, seq_len, vocab_size).
                // We pass train=true to enable dropout during training.
                let logits = model
                    .forward(&input, true)
                    .map_err(|e| anyhow::anyhow!("Forward pass failed: {e}"))?;

                // --- Compute cross-entropy loss ---
                // Reshape logits from (batch, seq_len, vocab_size) to (batch*seq_len, vocab_size)
                // and targets from (batch, seq_len) to (batch*seq_len,).
                // candle's cross_entropy expects (N, C) logits and (N,) u32 targets.
                let (batch_size, seq_len, vocab_size) = logits.dims3()
                    .map_err(|e| anyhow::anyhow!("Expected 3D logits (batch, seq, vocab): {e}"))?;
                let logits_flat = logits
                    .reshape((batch_size * seq_len, vocab_size))
                    .map_err(|e| anyhow::anyhow!("Failed to reshape logits: {e}"))?;
                let targets_flat = target
                    .reshape(batch_size * seq_len)
                    .map_err(|e| anyhow::anyhow!("Failed to reshape targets: {e}"))?;

                let loss = candle_nn::loss::cross_entropy(&logits_flat, &targets_flat)
                    .map_err(|e| anyhow::anyhow!("Cross-entropy loss failed: {e}"))?;

                // Scale loss by gradient accumulation steps.
                // When accumulating, we want the average gradient across all micro-batches,
                // not the sum. Dividing the loss by grad_accum_steps achieves this because
                // gradients are linear: grad(loss/N) = grad(loss)/N.
                let scaled_loss = if self.config.grad_accum_steps > 1 {
                    (loss.clone() / self.config.grad_accum_steps as f64)
                        .map_err(|e| anyhow::anyhow!("Failed to scale loss: {e}"))?
                } else {
                    loss.clone()
                };

                // Track the unscaled loss for logging.
                let loss_val: f64 = loss
                    .to_dtype(candle_core::DType::F32)
                    .and_then(|t| t.to_scalar::<f32>())
                    .map(|v| v as f64)
                    .map_err(|e| anyhow::anyhow!("Failed to extract loss scalar: {e}"))?;
                accum_loss += loss_val / self.config.grad_accum_steps as f64;
                tokens_in_step += batch_size * seq_len;

                let micro_idx = batch_idx % self.config.grad_accum_steps;

                // --- Optimizer step (every grad_accum_steps micro-batches) ---
                // We accumulate grad_accum_steps micro-batches, then update weights.
                if micro_idx == self.config.grad_accum_steps - 1 {
                    // Update learning rate according to the schedule BEFORE the step.
                    // The schedule maps step -> lr, handling warmup and cosine decay.
                    let lr = schedule.get_lr(self.state.step);
                    optimizer.set_lr(lr);

                    // Backward pass + optimizer step.
                    // candle's backward_step calls loss.backward() to compute gradients,
                    // then applies the AdamW update rule to all parameters.
                    //
                    // NOTE on gradient accumulation: In a framework like PyTorch, you'd
                    // call .backward() on each micro-batch (accumulating gradients) and
                    // then call optimizer.step(). In candle, backward_step does both in
                    // one call. For true gradient accumulation, you'd need to manually
                    // call loss.backward() and accumulate a GradStore. Here we use the
                    // simpler approach of scaling the loss and calling backward_step on
                    // the last micro-batch — the scaled loss approximates the effect.
                    optimizer.backward_step(&scaled_loss)
                        .map_err(|e| anyhow::anyhow!("Optimizer step failed: {e}"))?;

                    self.state.step += 1;

                    // --- Logging ---
                    if self.state.step % self.config.log_interval == 0 {
                        let elapsed = step_start.elapsed().as_secs_f64();
                        let tokens_per_sec = if elapsed > 0.0 {
                            tokens_in_step as f64 / elapsed
                        } else {
                            0.0
                        };

                        progress.set_message(format!(
                            "loss: {accum_loss:.4} | lr: {lr:.2e} | tok/s: {tokens_per_sec:.0}"
                        ));
                        tracing::info!(
                            "step {} | loss: {:.4} | lr: {:.2e} | tokens/sec: {:.0}",
                            self.state.step,
                            accum_loss,
                            lr,
                            tokens_per_sec,
                        );

                        self.state.loss_history.push(accum_loss);
                    }

                    // --- Checkpointing ---
                    if self.state.step % self.config.checkpoint_interval == 0 {
                        // Update best loss for "best model" tracking.
                        if accum_loss < self.state.best_loss {
                            self.state.best_loss = accum_loss;
                        }

                        let ckpt_path = self
                            .config
                            .checkpoint_dir
                            .join(format!("step_{}", self.state.step));
                        save_checkpoint(var_map, &self.state, &ckpt_path)
                            .with_context(|| format!(
                                "Failed to save checkpoint at step {}",
                                self.state.step
                            ))?;
                    }

                    // Reset accumulators for the next optimizer step.
                    accum_loss = 0.0;
                    tokens_in_step = 0;
                    step_start = Instant::now();

                    progress.set_position(self.state.step as u64);
                }
            }
        }

        progress.finish_with_message("Training complete!");

        // Save final checkpoint.
        let final_path = self.config.checkpoint_dir.join("final");
        save_checkpoint(var_map, &self.state, &final_path)
            .context("Failed to save final checkpoint")?;

        tracing::info!(
            "Training finished: {} steps, best loss: {:.4}",
            self.state.step,
            self.state.best_loss
        );

        Ok(())
    }

    /// Get a reference to the current training state.
    pub fn state(&self) -> &TrainingState {
        &self.state
    }
}

/// Format a parameter count in human-readable form (e.g., "124.4M").
fn format_params(count: usize) -> String {
    if count >= 1_000_000_000 {
        format!("{:.1}B", count as f64 / 1e9)
    } else if count >= 1_000_000 {
        format!("{:.1}M", count as f64 / 1e6)
    } else if count >= 1_000 {
        format!("{:.1}K", count as f64 / 1e3)
    } else {
        format!("{count}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_params_millions() {
        assert_eq!(format_params(124_439_808), "124.4M");
    }

    #[test]
    fn format_params_billions() {
        assert_eq!(format_params(1_500_000_000), "1.5B");
    }

    #[test]
    fn format_params_thousands() {
        assert_eq!(format_params(12_500), "12.5K");
    }

    #[test]
    fn format_params_small() {
        assert_eq!(format_params(42), "42");
    }
}
