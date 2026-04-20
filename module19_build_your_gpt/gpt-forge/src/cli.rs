//! Interactive CLI for GPT Forge.
//!
//! Guides the user through model selection, dataset choice, and training
//! configuration with a friendly terminal UI. Detects GPU hardware
//! automatically and provides VRAM/time estimates at every step.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};
use console::style;
use dialoguer::{theme::ColorfulTheme, Confirm, Input, Select};

use crate::config::{all_presets, AppConfig};

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// The action the user chose from the main menu.
pub enum CliAction {
    /// Train a model from scratch with the given configuration.
    Train(AppConfig),

    /// Generate text from a trained checkpoint.
    Generate {
        checkpoint: PathBuf,
        prompt: String,
        temperature: f64,
        top_k: usize,
        top_p: f64,
        max_tokens: usize,
    },

    /// Resume training from a checkpoint.
    Resume {
        checkpoint: PathBuf,
        config: AppConfig,
    },

    /// Print model info for a checkpoint.
    Info(PathBuf),

    /// Interactive teaching walkthrough — learn how GPT works step by step.
    Teach,
}

// ---------------------------------------------------------------------------
// GPU detection
// ---------------------------------------------------------------------------

/// Information about a detected NVIDIA GPU.
struct GpuInfo {
    name: String,
    total_mb: u64,
    free_mb: u64,
}

impl GpuInfo {
    fn total_gb(&self) -> f64 {
        self.total_mb as f64 / 1024.0
    }

    fn free_gb(&self) -> f64 {
        self.free_mb as f64 / 1024.0
    }
}

/// Try to detect an NVIDIA GPU via nvidia-smi.
fn detect_gpu() -> Option<GpuInfo> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout.lines().next()?;
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 3 {
        return None;
    }

    Some(GpuInfo {
        name: parts[0].to_string(),
        total_mb: parts[1].parse().ok()?,
        free_mb: parts[2].parse().ok()?,
    })
}

// ---------------------------------------------------------------------------
// Banner
// ---------------------------------------------------------------------------

fn print_banner() {
    let banner = r#"
   ╔═══════════════════════════════════════════╗
   ║         GPT Forge v0.1.0                  ║
   ║   Build Your Own Language Model           ║
   ╚═══════════════════════════════════════════╝
"#;
    println!("{}", style(banner).cyan().bold());
}

// ---------------------------------------------------------------------------
// Checkpoint discovery
// ---------------------------------------------------------------------------

/// Find checkpoint files (*.safetensors or *.bin) in the output directory.
fn find_checkpoints(base_dir: &Path) -> Vec<PathBuf> {
    let mut checkpoints = Vec::new();

    if !base_dir.exists() {
        return checkpoints;
    }

    // Walk the output directory looking for checkpoint files
    if let Ok(entries) = std::fs::read_dir(base_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                // Recurse one level into model subdirectories
                if let Ok(sub_entries) = std::fs::read_dir(&path) {
                    for sub_entry in sub_entries.flatten() {
                        let sub_path = sub_entry.path();
                        if is_checkpoint(&sub_path) {
                            checkpoints.push(sub_path);
                        }
                    }
                }
            } else if is_checkpoint(&path) {
                checkpoints.push(path);
            }
        }
    }

    checkpoints.sort();
    checkpoints
}

fn is_checkpoint(path: &Path) -> bool {
    match path.extension().and_then(|e| e.to_str()) {
        Some("safetensors" | "bin" | "pt") => true,
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Model size selection
// ---------------------------------------------------------------------------

/// Present a table of model presets and let the user pick one.
fn select_model_size(gpu: &Option<GpuInfo>) -> Result<AppConfig> {
    let presets = all_presets();

    println!("\n{}", style("Available Model Sizes:").bold().underlined());
    println!(
        "  {:<18} {:>10} {:>12} {:>14}",
        "Name", "Params", "Est. VRAM", "Head dim"
    );
    println!("  {}", "─".repeat(58));

    for (name, config) in &presets {
        let params = config.model.param_count_display();
        let vram = format!("{:.1} GB", config.model.estimate_vram_gb());
        let head_dim = config.model.d_model / config.model.n_heads;

        // Warn if VRAM exceeds available GPU memory
        let warning = match gpu {
            Some(ref g) if config.model.estimate_vram_gb() > g.free_gb() => {
                format!(" {}", style("⚠ exceeds free VRAM").red())
            }
            _ => String::new(),
        };

        println!(
            "  {:<18} {:>10} {:>12}   d_head={:<4}{}",
            name, params, vram, head_dim, warning
        );
    }
    println!();

    let items: Vec<String> = presets
        .iter()
        .map(|(name, config)| {
            format!(
                "{} — {} params, ~{:.1} GB VRAM",
                name,
                config.model.param_count_display(),
                config.model.estimate_vram_gb()
            )
        })
        .collect();

    let selection = Select::with_theme(&ColorfulTheme::default())
        .with_prompt("Select model size")
        .items(&items)
        .default(0)
        .interact()
        .context("Model selection cancelled")?;

    let (_, config) = &presets[selection];

    // Warn if selected model exceeds VRAM
    if let Some(ref g) = gpu {
        if config.model.estimate_vram_gb() > g.free_gb() {
            println!(
                "\n{}",
                style(format!(
                    "  Warning: This model needs ~{:.1} GB but only {:.1} GB free on {}.",
                    config.model.estimate_vram_gb(),
                    g.free_gb(),
                    g.name
                ))
                .yellow()
                .bold()
            );
            let proceed = Confirm::with_theme(&ColorfulTheme::default())
                .with_prompt("Continue anyway?")
                .default(false)
                .interact()
                .context("Confirmation cancelled")?;
            if !proceed {
                // Let them pick again
                return select_model_size(gpu);
            }
        }
    }

    Ok(config.clone())
}

// ---------------------------------------------------------------------------
// Dataset selection
// ---------------------------------------------------------------------------

fn select_dataset(config: &mut AppConfig) -> Result<()> {
    let datasets = vec![
        "Glaive Function Calling — 113K tool-use conversations, build a useful model (~271MB)",
        "TinyStories — Short stories, fast training, great for testing (~500MB)",
        "OpenWebText — General web text for larger training (~1.9GB)",
        "Custom path — Provide your own dataset file",
    ];

    let selection = Select::with_theme(&ColorfulTheme::default())
        .with_prompt("Select dataset")
        .items(&datasets)
        .default(0)
        .interact()
        .context("Dataset selection cancelled")?;

    config.dataset = match selection {
        0 => "glaive-function-calling".to_string(),
        1 => "tinystories".to_string(),
        2 => "openwebtext".to_string(),
        3 => {
            let path: String = Input::with_theme(&ColorfulTheme::default())
                .with_prompt("Enter path to dataset file")
                .interact_text()
                .context("Path input cancelled")?;
            path
        }
        _ => unreachable!(),
    };

    Ok(())
}

// ---------------------------------------------------------------------------
// Training settings customization
// ---------------------------------------------------------------------------

fn customize_training(config: &mut AppConfig) -> Result<()> {
    println!("\n{}", style("Current Training Settings:").bold().underlined());
    println!(
        "  Learning rate:      {}",
        style(format!("{:.1e}", config.training.learning_rate)).green()
    );
    println!(
        "  Min LR:             {}",
        style(format!("{:.1e}", config.training.min_lr)).green()
    );
    println!(
        "  Batch size:         {}",
        style(config.training.batch_size).green()
    );
    println!(
        "  Grad accum steps:   {}",
        style(config.training.grad_accum_steps).green()
    );
    println!(
        "  Effective batch:    {}",
        style(config.effective_batch_size()).green()
    );
    println!(
        "  Epochs:             {}",
        style(config.training.num_epochs).green()
    );
    println!(
        "  Warmup steps:       {}",
        style(config.training.warmup_steps).green()
    );
    println!(
        "  Weight decay:       {}",
        style(config.training.weight_decay).green()
    );
    println!(
        "  Max grad norm:      {}",
        style(config.training.max_grad_norm).green()
    );
    println!(
        "  Mixed precision:    {}",
        style(if config.training.mixed_precision {
            "bf16"
        } else {
            "fp32"
        })
        .green()
    );
    println!(
        "  Log interval:       {} steps",
        style(config.training.log_interval).green()
    );
    println!(
        "  Checkpoint interval:{} steps",
        style(config.training.checkpoint_interval).green()
    );
    println!(
        "  Eval interval:      {} steps",
        style(config.training.eval_interval).green()
    );

    let customize = Confirm::with_theme(&ColorfulTheme::default())
        .with_prompt("Customize training settings?")
        .default(false)
        .interact()
        .context("Customize prompt cancelled")?;

    if !customize {
        return Ok(());
    }

    config.training.learning_rate = Input::with_theme(&ColorfulTheme::default())
        .with_prompt("Peak learning rate")
        .default(config.training.learning_rate)
        .interact_text()
        .context("LR input cancelled")?;

    config.training.batch_size = Input::with_theme(&ColorfulTheme::default())
        .with_prompt("Micro-batch size")
        .default(config.training.batch_size)
        .interact_text()
        .context("Batch size input cancelled")?;

    config.training.grad_accum_steps = Input::with_theme(&ColorfulTheme::default())
        .with_prompt("Gradient accumulation steps")
        .default(config.training.grad_accum_steps)
        .interact_text()
        .context("Grad accum input cancelled")?;

    config.training.num_epochs = Input::with_theme(&ColorfulTheme::default())
        .with_prompt("Number of epochs")
        .default(config.training.num_epochs)
        .interact_text()
        .context("Epochs input cancelled")?;

    config.training.warmup_steps = Input::with_theme(&ColorfulTheme::default())
        .with_prompt("Warmup steps")
        .default(config.training.warmup_steps)
        .interact_text()
        .context("Warmup input cancelled")?;

    config.training.mixed_precision = Confirm::with_theme(&ColorfulTheme::default())
        .with_prompt("Use bf16 mixed precision?")
        .default(config.training.mixed_precision)
        .interact()
        .context("Mixed precision prompt cancelled")?;

    println!(
        "\n  Effective batch size: {}",
        style(config.effective_batch_size()).cyan().bold()
    );

    Ok(())
}

// ---------------------------------------------------------------------------
// Confirmation summary
// ---------------------------------------------------------------------------

fn print_train_summary(config: &AppConfig, gpu: &Option<GpuInfo>) {
    println!("\n{}", style("═══ Training Summary ═══").bold().cyan());
    println!(
        "  Model:       {} ({} params)",
        style(&format!(
            "{}d / {}h / {}L",
            config.model.d_model, config.model.n_heads, config.model.n_layers
        ))
        .green(),
        style(config.model.param_count_display()).green().bold()
    );
    println!(
        "  VRAM est:    {}",
        style(format!("{:.1} GB", config.model.estimate_vram_gb())).green()
    );
    if let Some(ref g) = gpu {
        println!(
            "  GPU:         {} ({:.0} GB free / {:.0} GB total)",
            style(&g.name).green(),
            g.free_gb(),
            g.total_gb()
        );
    }
    println!("  Dataset:     {}", style(&config.dataset).green());
    println!(
        "  Batch:       {} micro x {} accum = {} effective",
        config.training.batch_size,
        config.training.grad_accum_steps,
        style(config.effective_batch_size()).green().bold()
    );
    println!(
        "  LR:          {:.1e} -> {:.1e}",
        config.training.learning_rate, config.training.min_lr
    );
    println!(
        "  Precision:   {}",
        if config.training.mixed_precision {
            style("bf16").green()
        } else {
            style("fp32").yellow()
        }
    );
    println!(
        "  Output:      {}",
        style(config.output_dir.display()).green()
    );
    println!("{}", style("════════════════════════").cyan());
}

// ---------------------------------------------------------------------------
// Generate flow
// ---------------------------------------------------------------------------

fn run_generate_flow() -> Result<CliAction> {
    let output_dir = PathBuf::from("output");
    let checkpoints = find_checkpoints(&output_dir);

    if checkpoints.is_empty() {
        println!(
            "\n{}",
            style("  No checkpoints found in output/. Train a model first!").yellow()
        );
        anyhow::bail!("No checkpoints available");
    }

    let items: Vec<String> = checkpoints
        .iter()
        .map(|p| p.display().to_string())
        .collect();

    let selection = Select::with_theme(&ColorfulTheme::default())
        .with_prompt("Select checkpoint")
        .items(&items)
        .default(0)
        .interact()
        .context("Checkpoint selection cancelled")?;

    let checkpoint = checkpoints[selection].clone();

    let prompt: String = Input::with_theme(&ColorfulTheme::default())
        .with_prompt("Enter prompt")
        .default("Once upon a time".to_string())
        .interact_text()
        .context("Prompt input cancelled")?;

    let temperature: f64 = Input::with_theme(&ColorfulTheme::default())
        .with_prompt("Temperature (0.0 = greedy, 1.0 = creative)")
        .default(0.8)
        .interact_text()
        .context("Temperature input cancelled")?;

    let top_k: usize = Input::with_theme(&ColorfulTheme::default())
        .with_prompt("Top-K (0 = disabled)")
        .default(50)
        .interact_text()
        .context("Top-K input cancelled")?;

    let top_p: f64 = Input::with_theme(&ColorfulTheme::default())
        .with_prompt("Top-P / nucleus (1.0 = disabled)")
        .default(0.95)
        .interact_text()
        .context("Top-P input cancelled")?;

    let max_tokens: usize = Input::with_theme(&ColorfulTheme::default())
        .with_prompt("Max tokens to generate")
        .default(256)
        .interact_text()
        .context("Max tokens input cancelled")?;

    Ok(CliAction::Generate {
        checkpoint,
        prompt,
        temperature,
        top_k,
        top_p,
        max_tokens,
    })
}

// ---------------------------------------------------------------------------
// Resume flow
// ---------------------------------------------------------------------------

fn run_resume_flow() -> Result<CliAction> {
    let output_dir = PathBuf::from("output");
    let checkpoints = find_checkpoints(&output_dir);

    if checkpoints.is_empty() {
        println!(
            "\n{}",
            style("  No checkpoints found in output/. Train a model first!").yellow()
        );
        anyhow::bail!("No checkpoints available");
    }

    let items: Vec<String> = checkpoints
        .iter()
        .map(|p| p.display().to_string())
        .collect();

    let selection = Select::with_theme(&ColorfulTheme::default())
        .with_prompt("Select checkpoint to resume from")
        .items(&items)
        .default(items.len() - 1)
        .interact()
        .context("Checkpoint selection cancelled")?;

    let checkpoint = checkpoints[selection].clone();

    // Try to load the config that was saved alongside the checkpoint
    let config_path = checkpoint.with_extension("toml");
    let config = if config_path.exists() {
        println!(
            "  Loading config from {}",
            style(config_path.display()).green()
        );
        AppConfig::from_toml(&config_path)?
    } else {
        println!(
            "{}",
            style("  No config file found alongside checkpoint. Using Small preset as base.")
                .yellow()
        );
        crate::config::preset_small()
    };

    Ok(CliAction::Resume { checkpoint, config })
}

// ---------------------------------------------------------------------------
// Info flow
// ---------------------------------------------------------------------------

fn run_info_flow() -> Result<CliAction> {
    let output_dir = PathBuf::from("output");
    let checkpoints = find_checkpoints(&output_dir);

    if checkpoints.is_empty() {
        println!(
            "\n{}",
            style("  No checkpoints found in output/.").yellow()
        );
        anyhow::bail!("No checkpoints available");
    }

    let items: Vec<String> = checkpoints
        .iter()
        .map(|p| p.display().to_string())
        .collect();

    let selection = Select::with_theme(&ColorfulTheme::default())
        .with_prompt("Select checkpoint to inspect")
        .items(&items)
        .default(0)
        .interact()
        .context("Checkpoint selection cancelled")?;

    Ok(CliAction::Info(checkpoints[selection].clone()))
}

// ---------------------------------------------------------------------------
// Main CLI entry point
// ---------------------------------------------------------------------------

/// Run the interactive CLI and return the action the user chose.
///
/// Supports a `--config <path.toml>` flag to skip the interactive menu
/// and start training directly from a config file.
pub fn run_cli() -> Result<CliAction> {
    print_banner();

    // --- Check for --config flag (non-interactive mode) ---
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--config") {
        let config_path = args
            .get(pos + 1)
            .ok_or_else(|| anyhow::anyhow!("--config requires a path to a TOML file"))?;
        let config = AppConfig::from_toml(std::path::Path::new(config_path))
            .with_context(|| format!("Failed to load config from {config_path}"))?;
        println!(
            "  {} {}",
            style("Config:").bold(),
            style(config_path).green()
        );
        return Ok(CliAction::Train(config));
    }

    // --- Check for --teach flag (interactive learning walkthrough) ---
    if args.iter().any(|a| a == "--teach") {
        return Ok(CliAction::Teach);
    }

    // --- Check for --generate flag (non-interactive generation) ---
    if args.iter().any(|a| a == "--generate") {
        let checkpoint = args
            .iter()
            .position(|a| a == "--checkpoint")
            .and_then(|p| args.get(p + 1))
            .map(PathBuf::from)
            .ok_or_else(|| anyhow::anyhow!("--generate requires --checkpoint <path>"))?;

        let prompt = args
            .iter()
            .position(|a| a == "--prompt")
            .and_then(|p| args.get(p + 1))
            .cloned()
            .unwrap_or_else(|| "Once upon a time".to_string());

        let temperature: f64 = args
            .iter()
            .position(|a| a == "--temperature")
            .and_then(|p| args.get(p + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.8);

        let top_k: usize = args
            .iter()
            .position(|a| a == "--top-k")
            .and_then(|p| args.get(p + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(50);

        let top_p: f64 = args
            .iter()
            .position(|a| a == "--top-p")
            .and_then(|p| args.get(p + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.95);

        let max_tokens: usize = args
            .iter()
            .position(|a| a == "--max-tokens")
            .and_then(|p| args.get(p + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(256);

        return Ok(CliAction::Generate {
            checkpoint,
            prompt,
            temperature,
            top_k,
            top_p,
            max_tokens,
        });
    }

    // --- GPU detection ---
    let gpu = detect_gpu();
    match &gpu {
        Some(g) => {
            println!(
                "  {} {} ({:.0} GB total, {:.0} GB free)",
                style("Detected:").bold(),
                style(&g.name).green().bold(),
                g.total_gb(),
                g.free_gb()
            );
        }
        None => {
            println!(
                "  {} {}",
                style("Warning:").yellow().bold(),
                style("No NVIDIA GPU detected. Training will use CPU (very slow).").yellow()
            );
            let proceed = Confirm::with_theme(&ColorfulTheme::default())
                .with_prompt("Continue in CPU mode?")
                .default(true)
                .interact()
                .context("CPU mode prompt cancelled")?;
            if !proceed {
                anyhow::bail!("Cancelled — GPU required for practical training");
            }
        }
    }

    println!();

    // --- Main menu ---
    let menu_items = vec![
        "Train a new model from scratch",
        "Continue training from checkpoint",
        "Generate text from a trained model",
        "Show model info",
        "Learn how GPT works (interactive walkthrough)",
    ];

    let selection = Select::with_theme(&ColorfulTheme::default())
        .with_prompt("What would you like to do?")
        .items(&menu_items)
        .default(0)
        .interact()
        .context("Menu selection cancelled")?;

    match selection {
        // ---- Train new model ----
        0 => {
            let mut config = select_model_size(&gpu)?;
            select_dataset(&mut config)?;
            customize_training(&mut config)?;
            print_train_summary(&config, &gpu);

            let confirmed = Confirm::with_theme(&ColorfulTheme::default())
                .with_prompt("Start training?")
                .default(true)
                .interact()
                .context("Confirmation cancelled")?;

            if !confirmed {
                anyhow::bail!("Training cancelled by user");
            }

            // Save the config alongside the output for reproducibility
            std::fs::create_dir_all(&config.output_dir).ok();
            let config_save_path = config.output_dir.join("config.toml");
            config.save_toml(&config_save_path).ok();
            println!(
                "  Config saved to {}",
                style(config_save_path.display()).dim()
            );

            Ok(CliAction::Train(config))
        }

        // ---- Resume training ----
        1 => run_resume_flow(),

        // ---- Generate text ----
        2 => run_generate_flow(),

        // ---- Show info ----
        3 => run_info_flow(),

        // ---- Interactive teach mode ----
        4 => Ok(CliAction::Teach),

        _ => unreachable!(),
    }
}
