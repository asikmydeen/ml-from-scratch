//! GPT Forge CLI entry point.
//!
//! Wires the CLI actions to the actual data pipeline, model, training loop,
//! and text generation components.

use std::path::PathBuf;

use anyhow::{Context, Result};
use candle_core::{DType, Device};

use gpt_forge::cli::{run_cli, CliAction};
use gpt_forge::config::AppConfig;
use gpt_forge::data::{download_dataset, load_pretrained_tokenizer, prepare_dataset, tokenize_file, DataLoader, Dataset};
use gpt_forge::model::{generate, GenerationConfig, Gpt};
use gpt_forge::training::{load_checkpoint, Trainer, TrainerConfig, TrainingState};

fn main() -> Result<()> {
    // Initialize logging
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    match run_cli()? {
        CliAction::Train(config) => run_train(&config, None)?,
        CliAction::Generate {
            checkpoint,
            prompt,
            temperature,
            top_k,
            top_p,
            max_tokens,
        } => run_generate(&checkpoint, &prompt, temperature, top_k, top_p, max_tokens)?,
        CliAction::Resume { checkpoint, config } => run_train(&config, Some(&checkpoint))?,
        CliAction::Info(path) => run_info(&path)?,
        CliAction::Teach => gpt_forge::teach::run_teach()?,
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Select compute device: CUDA if available, otherwise CPU.
fn select_device() -> Result<Device> {
    match Device::new_cuda(0) {
        Ok(dev) => {
            tracing::info!("Using CUDA device 0");
            Ok(dev)
        }
        Err(_) => {
            tracing::warn!("CUDA not available, falling back to CPU");
            Ok(Device::Cpu)
        }
    }
}

/// Choose DType based on mixed_precision flag and device.
/// bf16 on CUDA when mixed_precision=true, f32 otherwise.
fn select_dtype(mixed_precision: bool, device: &Device) -> DType {
    if mixed_precision && device.is_cuda() {
        tracing::info!("Using bf16 mixed precision");
        DType::BF16
    } else {
        tracing::info!("Using f32 precision");
        DType::F32
    }
}

/// Map the dataset string from config to the Dataset enum.
fn parse_dataset(name: &str) -> Dataset {
    match name.to_lowercase().as_str() {
        "glaive-function-calling" | "glaive" | "function-calling" => Dataset::GlaiveFunctionCalling,
        "tinystories" | "tiny_stories" | "tiny-stories" => Dataset::TinyStories,
        "openwebtext" | "open_web_text" | "owt" => Dataset::OpenWebText,
        other => Dataset::Custom(PathBuf::from(other)),
    }
}

// ---------------------------------------------------------------------------
// Train (fresh or resume)
// ---------------------------------------------------------------------------

/// Run the full training pipeline:
/// 1. Download dataset
/// 2. Load/train tokenizer
/// 3. Tokenize dataset to binary
/// 4. Create DataLoader
/// 5. Build model
/// 6. (Optional) Load checkpoint to resume
/// 7. Run training loop
fn run_train(config: &AppConfig, resume_from: Option<&PathBuf>) -> Result<()> {
    let mut config = config.clone();
    let device = select_device()?;
    let dtype = select_dtype(config.training.mixed_precision, &device);

    println!(
        "\n  Model:    {} parameters",
        config.model.param_count_display()
    );
    println!(
        "  VRAM est: {:.1} GB",
        config.model.estimate_vram_gb()
    );
    println!(
        "  Batch:    {} (effective {})",
        config.training.batch_size,
        config.effective_batch_size()
    );
    println!("  Dataset:  {}", config.dataset);
    println!("  Output:   {}\n", config.output_dir.display());

    // --- Step 1: Download dataset ---
    let dataset = parse_dataset(&config.dataset);
    let raw_path = download_dataset(&dataset, &config.data_dir)
        .context("Dataset download failed")?;
    tracing::info!("Dataset ready at {}", raw_path.display());

    // --- Step 1b: Prepare dataset (convert JSON→text if needed) ---
    let text_path = prepare_dataset(&raw_path, &dataset)
        .context("Dataset preparation failed")?;

    // --- Step 2: Load tokenizer ---
    // Use GPT-2's pre-trained tokenizer (vocab_size=50257).
    // The model's vocab_size in config should match.
    let tokenizer = load_pretrained_tokenizer()
        .context("Failed to load tokenizer")?;
    let vocab_size = tokenizer.get_vocab_size(true);
    tracing::info!("Tokenizer vocab size: {}", vocab_size);

    if vocab_size != config.model.vocab_size {
        tracing::warn!(
            "Config vocab_size ({}) != tokenizer vocab_size ({}). Using tokenizer's.",
            config.model.vocab_size,
            vocab_size
        );
        config.model.vocab_size = vocab_size;
    }

    // --- Step 3: Tokenize dataset to binary ---
    let tokens_path = config.data_dir.join("tokens.bin");
    if tokens_path.exists() {
        tracing::info!("Tokenized data already exists at {}", tokens_path.display());
    } else {
        let num_tokens = tokenize_file(&tokenizer, &text_path, &tokens_path)
            .context("Tokenization failed")?;
        tracing::info!("Tokenized {} tokens to {}", num_tokens, tokens_path.display());
    }

    // --- Step 4: Create DataLoader ---
    let loader = DataLoader::new(
        &tokens_path,
        config.model.max_seq_len,
        config.training.batch_size,
        &device,
    )
    .context("Failed to create data loader")?;

    println!(
        "  Tokens:   {} ({:.1} MB)\n",
        loader.num_tokens(),
        (loader.num_tokens() * 4) as f64 / 1_048_576.0
    );

    // --- Step 5: Build model ---
    let (model, mut varmap) = Gpt::from_config(&config.model, dtype, &device)
        .map_err(|e| anyhow::anyhow!("Failed to build model: {e}"))?;

    // --- Step 6: Optionally load checkpoint for resume ---
    let trainer_config = TrainerConfig::from_app_config(&config);
    let mut trainer = if let Some(ckpt_path) = resume_from {
        let state = load_checkpoint(&mut varmap, ckpt_path)
            .with_context(|| format!("Failed to load checkpoint: {}", ckpt_path.display()))?;
        println!(
            "  Resumed from step {}, epoch {}, best loss {:.4}\n",
            state.step, state.epoch, state.best_loss
        );
        Trainer::new(trainer_config).with_state(state)
    } else {
        Trainer::new(trainer_config)
    };

    // --- Step 7: Save config alongside output ---
    std::fs::create_dir_all(&config.output_dir)
        .with_context(|| format!("Cannot create output dir: {}", config.output_dir.display()))?;
    config
        .save_toml(&config.output_dir.join("config.toml"))
        .context("Failed to save config")?;

    // --- Step 8: Train! ---
    trainer.train(&model, &mut varmap, &loader)?;

    println!("\n  Training complete!");
    println!(
        "  Final step: {}, best loss: {:.4}",
        trainer.state().step,
        trainer.state().best_loss
    );
    println!(
        "  Checkpoints saved to: {}\n",
        config.output_dir.join("checkpoints").display()
    );

    Ok(())
}

// ---------------------------------------------------------------------------
// Generate
// ---------------------------------------------------------------------------

/// Detect whether a safetensors checkpoint uses SwiGLU (has gate_proj) or legacy FFN.
fn detect_checkpoint_swiglu(checkpoint: &PathBuf) -> Result<bool> {
    let weights_path = checkpoint.with_extension("safetensors");
    let data = std::fs::read(&weights_path)
        .with_context(|| format!("Cannot read checkpoint: {}", weights_path.display()))?;
    // Read safetensors header: first 8 bytes are header length (u64 LE)
    if data.len() < 8 {
        anyhow::bail!("Checkpoint file too small");
    }
    let header_len = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
    let header_str = std::str::from_utf8(&data[8..8 + header_len])
        .context("Invalid UTF-8 in safetensors header")?;
    Ok(header_str.contains("gate_proj"))
}

/// Load a trained model from a checkpoint and generate text.
fn run_generate(
    checkpoint: &PathBuf,
    prompt: &str,
    temperature: f64,
    top_k: usize,
    top_p: f64,
    max_tokens: usize,
) -> Result<()> {
    let device = select_device()?;

    // Load the config saved alongside the checkpoint.
    // Convention: config.toml lives in the parent of the checkpoints directory.
    let config_path = checkpoint
        .parent()
        .and_then(|p| p.parent())
        .map(|p| p.join("config.toml"))
        .unwrap_or_else(|| PathBuf::from("config.toml"));

    let mut config = if config_path.exists() {
        AppConfig::from_toml(&config_path)
            .with_context(|| format!("Failed to load config from {}", config_path.display()))?
    } else {
        tracing::warn!(
            "No config.toml found at {}. Using small preset as default.",
            config_path.display()
        );
        gpt_forge::config::preset_small()
    };

    // Auto-detect architecture from checkpoint tensors
    let has_swiglu = detect_checkpoint_swiglu(checkpoint)?;
    if !has_swiglu {
        tracing::info!("Detected legacy architecture (LayerNorm + GELU FFN)");
        config.model.swiglu = false;
    }

    let dtype = select_dtype(config.training.mixed_precision, &device);

    // Build model and load weights from checkpoint.
    let (model, mut varmap) = Gpt::from_config(&config.model, dtype, &device)
        .map_err(|e| anyhow::anyhow!("Failed to build model: {e}"))?;

    load_checkpoint(&mut varmap, checkpoint)
        .with_context(|| format!("Failed to load checkpoint: {}", checkpoint.display()))?;

    tracing::info!("Model loaded from {}", checkpoint.display());

    // Load tokenizer for encoding prompt and decoding output.
    let tokenizer = load_pretrained_tokenizer()
        .context("Failed to load tokenizer")?;

    // Encode the prompt.
    let encoding = tokenizer
        .encode(prompt, false)
        .map_err(|e| anyhow::anyhow!("Failed to encode prompt: {e}"))?;
    let prompt_tokens = encoding.get_ids().to_vec();

    println!("\nPrompt: {prompt}");
    println!("Prompt tokens: {}\n", prompt_tokens.len());

    // Generate tokens.
    let gen_config = GenerationConfig {
        max_new_tokens: max_tokens,
        temperature,
        top_k,
        top_p,
    };

    let output_tokens = generate(&model, &prompt_tokens, &gen_config, &device)
        .map_err(|e| anyhow::anyhow!("Generation failed: {e}"))?;

    // Decode back to text.
    let output_text = tokenizer
        .decode(&output_tokens, true)
        .map_err(|e| anyhow::anyhow!("Failed to decode tokens: {e}"))?;

    println!("--- Generated Text ---\n");
    println!("{output_text}");
    println!("\n--- End ({} tokens) ---\n", output_tokens.len());

    Ok(())
}

// ---------------------------------------------------------------------------
// Info
// ---------------------------------------------------------------------------

/// Display information about a saved checkpoint.
fn run_info(path: &PathBuf) -> Result<()> {
    // Read the training state JSON.
    let state_path = path.with_extension("state.json");
    let state_json = std::fs::read_to_string(&state_path)
        .with_context(|| format!("No state file found at {}", state_path.display()))?;
    let state: TrainingState = serde_json::from_str(&state_json)
        .context("Failed to parse training state")?;

    // Check if weights file exists and get its size.
    let weights_path = path.with_extension("safetensors");
    let weights_size = if weights_path.exists() {
        let meta = std::fs::metadata(&weights_path)?;
        meta.len()
    } else {
        0
    };

    // Try to load the config for parameter count.
    let config_path = path
        .parent()
        .and_then(|p| p.parent())
        .map(|p| p.join("config.toml"))
        .unwrap_or_else(|| PathBuf::from("config.toml"));

    println!("\n  Checkpoint: {}", path.display());
    println!("  Weights:    {} ({:.1} MB)", weights_path.display(), weights_size as f64 / 1_048_576.0);
    println!("  Step:       {}", state.step);
    println!("  Epoch:      {}", state.epoch);
    println!("  Best loss:  {:.4}", state.best_loss);
    println!(
        "  Loss history: {} entries",
        state.loss_history.len()
    );

    if let Some(last_losses) = state.loss_history.len().checked_sub(5) {
        println!("  Recent losses: {:?}", &state.loss_history[last_losses..]);
    } else if !state.loss_history.is_empty() {
        println!("  Losses: {:?}", state.loss_history);
    }

    if config_path.exists() {
        if let Ok(config) = AppConfig::from_toml(&config_path) {
            println!("\n  Model config:");
            println!("    Parameters: {}", config.model.param_count_display());
            println!("    d_model:    {}", config.model.d_model);
            println!("    n_heads:    {}", config.model.n_heads);
            println!("    n_layers:   {}", config.model.n_layers);
            println!("    d_ff:       {}", config.model.d_ff);
            println!("    vocab_size: {}", config.model.vocab_size);
            println!("    max_seq:    {}", config.model.max_seq_len);
        }
    }

    println!();
    Ok(())
}
