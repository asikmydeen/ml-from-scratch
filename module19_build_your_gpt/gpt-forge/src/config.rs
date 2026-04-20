//! Configuration system for GPT Forge.
//!
//! Defines model architecture, training hyperparameters, and application-level
//! configuration. Supports loading from TOML files with CLI overrides.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Model architecture
// ---------------------------------------------------------------------------

/// GPT model architecture configuration.
///
/// All sizes (vocab, dimensions, heads, layers) are specified here and shared
/// with the model module that actually builds the transformer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GptConfig {
    /// Vocabulary size (number of unique tokens the model can handle).
    pub vocab_size: usize,
    /// Model/embedding dimension (d_model).
    pub d_model: usize,
    /// Number of attention heads per layer.
    pub n_heads: usize,
    /// Number of transformer blocks (layers).
    pub n_layers: usize,
    /// Feed-forward inner dimension (typically 4 * d_model).
    pub d_ff: usize,
    /// Maximum sequence length the model can process.
    pub max_seq_len: usize,
    /// Dropout probability (0.0 = no dropout).
    pub dropout: f64,
    /// Whether to use bias in linear projections and layer norms.
    pub bias: bool,
    /// Use SwiGLU FFN + RMSNorm (modern). When false, uses simple FFN + LayerNorm (legacy).
    #[serde(default = "default_true")]
    pub swiglu: bool,
}

fn default_true() -> bool {
    true
}

impl GptConfig {
    /// Calculate the total number of trainable parameters.
    ///
    /// Llama-style architecture:
    /// - Token embedding:      vocab_size * d_model (weight-tied with lm_head)
    /// - No positional embedding (RoPE is parameter-free)
    /// - Per transformer block:
    ///     - Attention Q,K,V,Out:  4 * d_model^2 (+ biases)
    ///     - SwiGLU FFN:          3 * d_model * d_ff (gate + up + down) (+ biases)
    ///     - Two RMSNorms:        2 * d_model (weight only)
    /// - Final RMSNorm:        d_model
    pub fn param_count(&self) -> usize {
        let d = self.d_model;
        let v = self.vocab_size;
        let ff = self.d_ff;
        let n = self.n_layers;

        let token_emb = v * d;

        let bias_terms = if self.bias { 1 } else { 0 };
        let attn = 4 * (d * d + bias_terms * d);
        let swiglu_ffn = 3 * d * ff + bias_terms * (2 * ff + d);
        let norms = 2 * d;
        let per_block = attn + swiglu_ffn + norms;

        let final_norm = d;

        token_emb + n * per_block + final_norm
    }

    /// Rough VRAM estimate in GB for training with AdamW in bf16.
    ///
    /// The estimate accounts for:
    /// - Model weights in bf16: params * 2 bytes
    /// - Optimizer states (AdamW first & second moments): params * 4 * 2 bytes
    /// - Gradients in bf16: params * 2 bytes
    /// - Activation memory (rough heuristic): ~2x model size for typical batch
    /// - Overhead buffer: +20%
    pub fn estimate_vram_gb(&self) -> f64 {
        let params = self.param_count() as f64;

        let model_bytes = params * 2.0; // bf16 weights
        let grad_bytes = params * 2.0; // bf16 gradients
        let optimizer_bytes = params * 4.0 * 2.0; // two fp32 moment buffers
        let activation_bytes = model_bytes * 2.0; // rough heuristic

        let total = model_bytes + grad_bytes + optimizer_bytes + activation_bytes;
        let with_overhead = total * 1.2; // 20% overhead

        with_overhead / (1024.0 * 1024.0 * 1024.0)
    }

    /// Human-readable parameter count (e.g., "124.4M" or "1.3B").
    pub fn param_count_display(&self) -> String {
        let p = self.param_count() as f64;
        if p >= 1e9 {
            format!("{:.1}B", p / 1e9)
        } else if p >= 1e6 {
            format!("{:.1}M", p / 1e6)
        } else if p >= 1e3 {
            format!("{:.1}K", p / 1e3)
        } else {
            format!("{}", self.param_count())
        }
    }
}

// ---------------------------------------------------------------------------
// Training hyperparameters
// ---------------------------------------------------------------------------

/// Training configuration — controls the optimisation loop.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingConfig {
    /// Total number of training epochs.
    pub num_epochs: usize,
    /// Micro-batch size (per gradient accumulation step).
    pub batch_size: usize,
    /// Peak learning rate (after warmup).
    pub learning_rate: f64,
    /// Minimum learning rate (at end of cosine decay).
    pub min_lr: f64,
    /// Number of warmup steps for the learning rate schedule.
    pub warmup_steps: usize,
    /// AdamW weight decay coefficient.
    pub weight_decay: f64,
    /// Gradient accumulation steps (effective batch = batch_size * grad_accum_steps).
    pub grad_accum_steps: usize,
    /// Maximum gradient norm for clipping.
    pub max_grad_norm: f64,
    /// Whether to use bf16 mixed precision training.
    pub mixed_precision: bool,
    /// Log training metrics every N steps.
    pub log_interval: usize,
    /// Save a checkpoint every N steps.
    pub checkpoint_interval: usize,
    /// Run evaluation every N steps.
    pub eval_interval: usize,
}

// ---------------------------------------------------------------------------
// Application-level configuration
// ---------------------------------------------------------------------------

/// Top-level application configuration combining model, training, and paths.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    /// Model architecture settings.
    pub model: GptConfig,
    /// Training hyperparameters.
    pub training: TrainingConfig,
    /// Dataset identifier: "tinystories", "openwebtext", or a filesystem path.
    pub dataset: String,
    /// Directory where checkpoints and logs are written.
    pub output_dir: PathBuf,
    /// Directory where downloaded/processed datasets are stored.
    pub data_dir: PathBuf,
}

impl AppConfig {
    /// Load an AppConfig from a TOML file.
    pub fn from_toml(path: &Path) -> Result<Self> {
        let contents = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read config file: {}", path.display()))?;
        let config: AppConfig = toml::from_str(&contents)
            .with_context(|| format!("Failed to parse config file: {}", path.display()))?;
        Ok(config)
    }

    /// Serialize the config to a TOML string.
    pub fn to_toml_string(&self) -> Result<String> {
        toml::to_string_pretty(self).context("Failed to serialize config to TOML")
    }

    /// Save the config to a TOML file.
    pub fn save_toml(&self, path: &Path) -> Result<()> {
        let contents = self.to_toml_string()?;
        std::fs::write(path, contents)
            .with_context(|| format!("Failed to write config file: {}", path.display()))?;
        Ok(())
    }

    /// Effective batch size accounting for gradient accumulation.
    pub fn effective_batch_size(&self) -> usize {
        self.training.batch_size * self.training.grad_accum_steps
    }

    /// Rough estimate of wall-clock training time in hours.
    ///
    /// Based on empirical throughput of ~3000 tokens/sec/B-params on a single
    /// GPU for bf16 training. Very approximate — actual time depends heavily
    /// on hardware, dataset size, and I/O.
    pub fn estimate_training_hours(&self, dataset_tokens: usize) -> f64 {
        let params_b = self.model.param_count() as f64 / 1e9;
        // Rough tokens/sec: smaller models are faster per param
        let tokens_per_sec = 3000.0 / params_b.max(0.05);
        let total_tokens = (dataset_tokens * self.training.num_epochs) as f64;
        total_tokens / tokens_per_sec / 3600.0
    }
}

// ---------------------------------------------------------------------------
// Presets
// ---------------------------------------------------------------------------

/// Shared default training config — tuned for a single-GPU setup.
fn default_training() -> TrainingConfig {
    TrainingConfig {
        num_epochs: 1,
        batch_size: 16,
        learning_rate: 3e-4,
        min_lr: 3e-5,
        warmup_steps: 200,
        weight_decay: 0.1,
        grad_accum_steps: 4,
        max_grad_norm: 1.0,
        mixed_precision: true,
        log_interval: 10,
        checkpoint_interval: 1000,
        eval_interval: 500,
    }
}

/// Shared default paths.
fn default_paths() -> (PathBuf, PathBuf) {
    let output = PathBuf::from("output");
    let data = PathBuf::from("data");
    (output, data)
}

/// ~50M parameter preset — fast iteration, good for debugging.
pub fn preset_tiny() -> AppConfig {
    let (output_dir, data_dir) = default_paths();
    AppConfig {
        model: GptConfig {
            vocab_size: 32000,
            d_model: 512,
            n_heads: 8,
            n_layers: 8,
            d_ff: 2048,
            max_seq_len: 1024,
            dropout: 0.1,
            bias: false,
            swiglu: true,
        },
        training: TrainingConfig {
            batch_size: 32,
            grad_accum_steps: 2,
            learning_rate: 6e-4,
            min_lr: 6e-5,
            warmup_steps: 100,
            checkpoint_interval: 2000,
            eval_interval: 500,
            ..default_training()
        },
        dataset: "tinystories".to_string(),
        output_dir: output_dir.join("tiny_50m"),
        data_dir,
    }
}

/// ~125M parameter preset — GPT-2 Small scale.
pub fn preset_small() -> AppConfig {
    let (output_dir, data_dir) = default_paths();
    AppConfig {
        model: GptConfig {
            vocab_size: 50257,
            d_model: 768,
            n_heads: 12,
            n_layers: 12,
            d_ff: 3072,
            max_seq_len: 1024,
            dropout: 0.1,
            bias: true,
            swiglu: true,
        },
        training: TrainingConfig {
            batch_size: 16,
            grad_accum_steps: 4,
            learning_rate: 3e-4,
            min_lr: 3e-5,
            warmup_steps: 200,
            ..default_training()
        },
        dataset: "tinystories".to_string(),
        output_dir: output_dir.join("small_125m"),
        data_dir,
    }
}

/// ~350M parameter preset — GPT-2 Medium scale.
pub fn preset_medium() -> AppConfig {
    let (output_dir, data_dir) = default_paths();
    AppConfig {
        model: GptConfig {
            vocab_size: 50257,
            d_model: 1024,
            n_heads: 16,
            n_layers: 24,
            d_ff: 4096,
            max_seq_len: 1024,
            dropout: 0.1,
            bias: true,
            swiglu: true,
        },
        training: TrainingConfig {
            batch_size: 8,
            grad_accum_steps: 8,
            learning_rate: 2e-4,
            min_lr: 2e-5,
            warmup_steps: 500,
            checkpoint_interval: 500,
            eval_interval: 250,
            ..default_training()
        },
        dataset: "openwebtext".to_string(),
        output_dir: output_dir.join("medium_350m"),
        data_dir,
    }
}

/// ~1B parameter preset — requires a high-VRAM GPU (>=24GB).
pub fn preset_large() -> AppConfig {
    let (output_dir, data_dir) = default_paths();
    AppConfig {
        model: GptConfig {
            vocab_size: 50257,
            d_model: 2048,
            n_heads: 16,
            n_layers: 24,
            d_ff: 8192,
            max_seq_len: 2048,
            dropout: 0.0,
            bias: false,
            swiglu: true,
        },
        training: TrainingConfig {
            batch_size: 4,
            grad_accum_steps: 16,
            learning_rate: 1.5e-4,
            min_lr: 1.5e-5,
            warmup_steps: 1000,
            checkpoint_interval: 500,
            eval_interval: 250,
            ..default_training()
        },
        dataset: "openwebtext".to_string(),
        output_dir: output_dir.join("large_1b"),
        data_dir,
    }
}

/// ~2B parameter preset — requires >=40GB VRAM.
pub fn preset_xl() -> AppConfig {
    let (output_dir, data_dir) = default_paths();
    AppConfig {
        model: GptConfig {
            vocab_size: 50257,
            d_model: 2560,
            n_heads: 20,
            n_layers: 32,
            d_ff: 10240,
            max_seq_len: 2048,
            dropout: 0.0,
            bias: false,
            swiglu: true,
        },
        training: TrainingConfig {
            batch_size: 2,
            grad_accum_steps: 32,
            learning_rate: 1e-4,
            min_lr: 1e-5,
            warmup_steps: 2000,
            checkpoint_interval: 250,
            eval_interval: 125,
            ..default_training()
        },
        dataset: "openwebtext".to_string(),
        output_dir: output_dir.join("xl_2b"),
        data_dir,
    }
}

/// Return all presets in order of size for display in the CLI.
pub fn all_presets() -> Vec<(&'static str, AppConfig)> {
    vec![
        ("Tiny (50M)", preset_tiny()),
        ("Small (125M)", preset_small()),
        ("Medium (350M)", preset_medium()),
        ("Large (1B)", preset_large()),
        ("XL (2B)", preset_xl()),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_param_counts_are_reasonable() {
        let tiny = preset_tiny();
        let small = preset_small();
        let medium = preset_medium();
        let large = preset_large();
        let xl = preset_xl();

        // Rough sanity checks — SwiGLU has 3 FFN projections so models are ~50% larger in FFN
        assert!(tiny.model.param_count() > 30_000_000, "tiny should be >30M");
        assert!(tiny.model.param_count() < 100_000_000, "tiny should be <100M");

        assert!(small.model.param_count() > 100_000_000, "small should be >100M");
        assert!(small.model.param_count() < 300_000_000, "small should be <300M");

        assert!(medium.model.param_count() > 250_000_000, "medium should be >250M");
        assert!(medium.model.param_count() < 700_000_000, "medium should be <700M");

        assert!(large.model.param_count() > 800_000_000, "large should be >800M");
        assert!(large.model.param_count() < 2_500_000_000, "large should be <2.5B");

        assert!(xl.model.param_count() > 1_500_000_000, "xl should be >1.5B");
        assert!(xl.model.param_count() < 5_000_000_000, "xl should be <5B");

        // Each preset should be larger than the previous
        assert!(small.model.param_count() > tiny.model.param_count());
        assert!(medium.model.param_count() > small.model.param_count());
        assert!(large.model.param_count() > medium.model.param_count());
        assert!(xl.model.param_count() > large.model.param_count());
    }

    #[test]
    fn vram_estimates_are_positive() {
        for (name, config) in all_presets() {
            let vram = config.model.estimate_vram_gb();
            assert!(vram > 0.0, "{name} VRAM estimate should be positive");
        }
    }

    #[test]
    fn toml_roundtrip() {
        let config = preset_tiny();
        let toml_str = config.to_toml_string().unwrap();
        let parsed: AppConfig = toml::from_str(&toml_str).unwrap();
        assert_eq!(config.model.d_model, parsed.model.d_model);
        assert_eq!(config.training.learning_rate, parsed.training.learning_rate);
    }
}
