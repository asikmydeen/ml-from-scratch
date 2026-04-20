//! Checkpoint system — save and resume training.
//!
//! Training a GPT model can take hours or days. Checkpointing lets us:
//! 1. **Resume after crashes** without restarting from scratch
//! 2. **Save the best model** when validation loss improves
//! 3. **Inspect training progress** by looking at loss history
//!
//! We save two things:
//! - **Model weights**: Stored as safetensors (candle's native format, also used
//!   by HuggingFace). The VarMap handles serialization of all named parameters.
//!   Safetensors is a safe, efficient binary format — no arbitrary code execution
//!   risks unlike some other serialization approaches.
//! - **Training state**: Stored as JSON — step count, epoch, best loss, and loss
//!   history. This lets us resume the LR schedule and optimizer from the right point.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Training state that gets saved alongside model weights.
///
/// This captures everything needed to resume training from a checkpoint,
/// beyond just the model parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingState {
    /// Current global training step (across all epochs).
    pub step: usize,
    /// Current epoch number.
    pub epoch: usize,
    /// Best (lowest) validation/training loss seen so far.
    /// Used to decide when to save "best model" checkpoints.
    pub best_loss: f64,
    /// History of loss values for tracking training progress.
    /// Typically one entry per logging interval, not every step.
    pub loss_history: Vec<f64>,
}

impl TrainingState {
    /// Create a new training state at the beginning of training.
    pub fn new() -> Self {
        Self {
            step: 0,
            epoch: 0,
            best_loss: f64::MAX,
            loss_history: Vec::new(),
        }
    }
}

impl Default for TrainingState {
    fn default() -> Self {
        Self::new()
    }
}

/// Save a training checkpoint to disk.
///
/// Creates two files at the given path:
/// - `<path>.safetensors`: Model weights in safetensors format
/// - `<path>.state.json`: Training state (step, epoch, loss history)
///
/// # Arguments
/// - `var_map`: The model's VarMap containing all named parameters
/// - `state`: Current training state to persist
/// - `path`: Base path for the checkpoint files (without extension)
///
/// # Example paths
/// Given `path = "checkpoints/step_1000"`, this creates:
/// - `checkpoints/step_1000.safetensors`
/// - `checkpoints/step_1000.state.json`
pub fn save_checkpoint(
    var_map: &candle_nn::VarMap,
    state: &TrainingState,
    path: &Path,
) -> Result<()> {
    // Ensure the parent directory exists
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create checkpoint directory: {}", parent.display()))?;
    }

    // Save model weights using the safetensors format via candle's VarMap.
    // Safetensors is a safe binary tensor format designed by HuggingFace.
    // It supports memory mapping and has no code execution risks.
    let weights_path = path.with_extension("safetensors");
    var_map
        .save(&weights_path)
        .map_err(|e| anyhow::anyhow!("Failed to save model weights: {e}"))?;

    // Save training state as JSON for human readability and easy parsing.
    let state_path = path.with_extension("state.json");
    let state_json = serde_json::to_string_pretty(state)
        .context("Failed to serialize training state to JSON")?;
    std::fs::write(&state_path, state_json)
        .with_context(|| format!("Failed to write training state to {}", state_path.display()))?;

    tracing::info!(
        "Checkpoint saved: {} (step {}, loss {:.4})",
        path.display(),
        state.step,
        state.best_loss
    );

    Ok(())
}

/// Load a training checkpoint from disk.
///
/// Restores model weights into the provided VarMap and returns the saved
/// training state. The VarMap must already contain the same parameter names
/// as when the checkpoint was saved (i.e., the model must be constructed first).
///
/// # Arguments
/// - `var_map`: The model's VarMap to load weights into (must have matching names)
/// - `path`: Base path for the checkpoint files (without extension)
///
/// # Returns
/// The saved TrainingState, which includes the step, epoch, and loss history
/// needed to resume training.
pub fn load_checkpoint(var_map: &mut candle_nn::VarMap, path: &Path) -> Result<TrainingState> {
    // Load model weights from safetensors.
    // VarMap::load reads the safetensors file and updates any matching named
    // variables in the map. Variables not in the file keep their current values.
    let weights_path = path.with_extension("safetensors");
    var_map
        .load(&weights_path)
        .map_err(|e| anyhow::anyhow!("Failed to load model weights from {}: {e}", weights_path.display()))?;

    // Load training state from JSON.
    let state_path = path.with_extension("state.json");
    let state_json = std::fs::read_to_string(&state_path)
        .with_context(|| format!("Failed to read training state from {}", state_path.display()))?;
    let state: TrainingState = serde_json::from_str(&state_json)
        .context("Failed to parse training state JSON")?;

    tracing::info!(
        "Checkpoint loaded: {} (step {}, epoch {})",
        path.display(),
        state.step,
        state.epoch
    );

    Ok(state)
}
