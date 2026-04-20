//! Training infrastructure for GPT.
//!
//! This module provides everything needed to train a GPT model:
//! - **optimizer**: AdamW optimizer wrapper around candle_nn's implementation
//! - **scheduler**: Cosine annealing learning rate schedule with linear warmup
//! - **checkpoint**: Save/load model weights and training state
//! - **trainer**: Main training loop with gradient accumulation, clipping, and logging

pub mod checkpoint;
pub mod optimizer;
pub mod scheduler;
pub mod trainer;

pub use checkpoint::{load_checkpoint, save_checkpoint, TrainingState};
pub use optimizer::AdamW;
pub use scheduler::CosineSchedule;
pub use trainer::{Trainer, TrainerConfig};
