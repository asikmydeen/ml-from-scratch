//! Interactive teaching mode — builds a GPT step by step, showing every layer.
//!
//! Run with: gpt-forge --teach
//!
//! This walks through the entire model architecture using a REAL tiny model
//! with actual tensor data, pausing at each step to explain what's happening.

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use console::style;

use crate::config::GptConfig;
use crate::model::block::{RmsNorm, TransformerBlock};
use crate::model::embedding::TokenEmbedding;
use crate::model::gpt::Gpt;

fn wait_for_enter(msg: &str) {
    use std::io::{self, Write};
    print!("\n  {} {}", style("▶").green().bold(), style(msg).dim());
    io::stdout().flush().ok();
    let mut buf = String::new();
    io::stdin().read_line(&mut buf).ok();
}

fn section(num: usize, title: &str) {
    println!(
        "\n{}",
        style(format!("═══════════════════════════════════════════════════════════")).cyan()
    );
    println!(
        "  {} {}",
        style(format!("Step {num}:")).cyan().bold(),
        style(title).white().bold()
    );
    println!(
        "{}",
        style("═══════════════════════════════════════════════════════════").cyan()
    );
}

fn show_tensor_stats(name: &str, t: &Tensor) {
    let t_f32 = t.to_dtype(DType::F32).unwrap();
    let flat = t_f32.flatten_all().unwrap();
    let min: f32 = flat.min(0).unwrap().to_scalar().unwrap();
    let max: f32 = flat.max(0).unwrap().to_scalar().unwrap();
    let mean: f32 = flat.mean(0).unwrap().to_scalar().unwrap();
    let numel = flat.dim(0).unwrap();
    println!(
        "    {}: shape={:?}, dtype={:?}, min={:.4}, max={:.4}, mean={:.4}, numel={}",
        style(name).yellow(),
        t.dims(),
        t.dtype(),
        min,
        max,
        mean,
        numel
    );
}

fn show_first_values(name: &str, t: &Tensor, n: usize) {
    let t_f32 = t.to_dtype(DType::F32).unwrap();
    let flat = t_f32.flatten_all().unwrap();
    let len = flat.dim(0).unwrap().min(n);
    let vals: Vec<f32> = flat.narrow(0, 0, len).unwrap().to_vec1().unwrap();
    let formatted: Vec<String> = vals.iter().map(|v| format!("{:.4}", v)).collect();
    println!(
        "    {} first {} values: [{}]",
        style(name).yellow(),
        len,
        formatted.join(", ")
    );
}

fn teach_config() -> GptConfig {
    GptConfig {
        vocab_size: 256,
        d_model: 64,
        n_heads: 4,
        n_layers: 2,
        d_ff: 256,
        max_seq_len: 32,
        dropout: 0.0,
        bias: false,
        swiglu: true,
    }
}

pub fn run_teach() -> Result<()> {
    let device = Device::Cpu;
    let config = teach_config();

    println!(
        "\n{}",
        style(r#"
   ╔═══════════════════════════════════════════════════════╗
   ║          GPT Forge — Interactive Teaching Mode        ║
   ║                                                       ║
   ║   We'll build a GPT from scratch, layer by layer,     ║
   ║   with REAL tensors, showing exactly what happens      ║
   ║   at every step.                                       ║
   ╚═══════════════════════════════════════════════════════╝
"#)
        .cyan()
        .bold()
    );

    println!("  Our teaching model:");
    println!("    vocab_size:  {} (tiny — real models use 50K+)", style(config.vocab_size).green());
    println!("    d_model:     {} (hidden dimension — GPT-2 uses 768, Llama uses 4096)", style(config.d_model).green());
    println!("    n_heads:     {} (attention heads — each gets d_model/n_heads = {} dims)", style(config.n_heads).green(), config.d_model / config.n_heads);
    println!("    n_layers:    {} (transformer blocks — GPT-2 has 12, Llama 32)", style(config.n_layers).green());
    println!("    d_ff:        {} (FFN inner dim — typically 4× d_model)", style(config.d_ff).green());
    println!("    max_seq_len: {} (context window — GPT-4 has 128K)", style(config.max_seq_len).green());
    println!("    swiglu:      {} (modern Llama-style FFN)", style("true").green());
    println!("    parameters:  {}", style(format!("{}", config.param_count())).green().bold());

    wait_for_enter("Press Enter to begin...");

    // -------------------------------------------------------------------------
    // Step 1: Tokenization
    // -------------------------------------------------------------------------
    section(1, "Tokenization — Turning Text Into Numbers");

    println!();
    println!("  Before a model can process text, every word must become a number.");
    println!("  Real models use BPE (Byte Pair Encoding) with 50K+ tokens.");
    println!("  For teaching, we'll use simple byte-level tokens (each byte = 1 token).");
    println!();

    let text = "Hello GPT";
    let token_ids: Vec<u32> = text.bytes().map(|b| b as u32).collect();

    println!("  Input text:  \"{}\"", style(text).green());
    println!("  As bytes:    {:?}", text.as_bytes());
    println!("  Token IDs:   {:?}", token_ids);
    println!();
    println!("  Each character maps to its ASCII value:");
    for (ch, id) in text.chars().zip(&token_ids) {
        println!("    '{}' → {}", style(ch).green(), style(id).yellow());
    }
    println!();
    println!("  {} In real models, common words like \"the\" are single tokens,", style("Note:").cyan().bold());
    println!("  while rare words get split into subword pieces: \"unhappiness\" → [\"un\", \"happiness\"]");
    println!("  GPT-2's tokenizer has 50,257 tokens learned from web text via BPE.");

    wait_for_enter("Press Enter for Step 2...");

    // -------------------------------------------------------------------------
    // Step 2: Token Embedding
    // -------------------------------------------------------------------------
    section(2, "Token Embedding — Numbers Become Vectors");

    println!();
    println!("  Each token ID is looked up in a table of shape (vocab_size, d_model).");
    println!("  This table is LEARNED during training — each row is a token's meaning");
    println!("  encoded as a {}-dimensional vector.", config.d_model);
    println!();
    println!("  Think of it as a dictionary:");
    println!("    Token 72 ('H') → [{}-dim vector capturing the meaning of 'H']", config.d_model);
    println!("    Token 101 ('e') → [{}-dim vector capturing the meaning of 'e']", config.d_model);
    println!();
    println!("  This is Module 02, Step 01 in action — word embeddings.");
    println!();

    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let token_emb = TokenEmbedding::new(vb.pp("token_emb"), &config)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    let input_tensor = Tensor::new(&token_ids[..], &device)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .unsqueeze(0)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    println!("  Input tensor shape: {:?}  (1 batch × {} tokens)", input_tensor.dims(), token_ids.len());

    let embedded = token_emb.forward(&input_tensor)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    println!("  After embedding:    {:?}  (1 batch × {} tokens × {} dims)", embedded.dims(), token_ids.len(), config.d_model);
    println!();
    show_tensor_stats("embeddings", &embedded);
    show_first_values("token 'H'", &embedded.narrow(1, 0, 1).map_err(|e| anyhow::anyhow!("{e}"))?, 8);
    show_first_values("token 'e'", &embedded.narrow(1, 1, 1).map_err(|e| anyhow::anyhow!("{e}"))?, 8);
    println!();
    println!("  {} These values are random right now (untrained). After training,", style("Key insight:").cyan().bold());
    println!("  similar tokens will have similar vectors — the model learns that");
    println!("  'cat' and 'dog' are closer together than 'cat' and 'pizza'.");

    wait_for_enter("Press Enter for Step 3...");

    // -------------------------------------------------------------------------
    // Step 3: Why No Positional Embedding?
    // -------------------------------------------------------------------------
    section(3, "Position Encoding — RoPE vs Learned Positions");

    println!();
    println!("  In Module 02, you learned that GPT-2 adds a POSITION embedding:");
    println!("    output = token_embedding + position_embedding");
    println!();
    println!("  But our model uses RoPE (Rotary Position Embeddings) instead.");
    println!("  RoPE doesn't add anything here — it ROTATES the Q and K vectors");
    println!("  inside attention (Step 5). So at this stage, we just have the");
    println!("  raw token embeddings with NO position information yet.");
    println!();
    println!("  Why is RoPE better?");
    println!("    1. No extra parameters (RoPE uses a fixed formula)");
    println!("    2. Captures RELATIVE position: distance between tokens matters,");
    println!("       not absolute position");
    println!("    3. Generalizes better to sequences longer than training data");
    println!();
    println!("  {}:", style("GPT-2 (learned)").yellow());
    println!("    Position 0 → fixed vector, Position 1 → fixed vector, ...");
    println!("    Problem: what happens at position 1025 if max_seq_len=1024? Crash!");
    println!();
    println!("  {}:", style("Llama/Our model (RoPE)").green());
    println!("    Position is encoded as a ROTATION angle in attention.");
    println!("    The angle between positions 0,1 is the same as 50,51 — relative!");
    println!("    Can handle any sequence length (the formula works for any number).");

    wait_for_enter("Press Enter for Step 4...");

    // -------------------------------------------------------------------------
    // Step 4: RMSNorm
    // -------------------------------------------------------------------------
    section(4, "RMSNorm — Keeping Activations Stable");

    println!();
    println!("  Before attention, we normalize the embeddings. This prevents");
    println!("  values from growing too large or too small as they flow through layers.");
    println!();
    println!("  Module 02 used LayerNorm: normalize to mean=0, variance=1, then scale+shift.");
    println!("  We use RMSNorm: normalize by the root-mean-square only. Simpler, faster.");
    println!();
    println!("  {}:", style("LayerNorm formula").yellow());
    println!("    output = (x - mean(x)) / sqrt(var(x) + ε) × γ + β");
    println!();
    println!("  {}:", style("RMSNorm formula").green());
    println!("    output = x / sqrt(mean(x²) + ε) × γ");
    println!();
    println!("  No mean subtraction, no bias β. ~15% faster, same quality.");
    println!();

    let varmap2 = VarMap::new();
    let vb2 = VarBuilder::from_varmap(&varmap2, DType::F32, &device);
    let rmsnorm = RmsNorm::new(config.d_model, 1e-5, vb2.pp("norm"))
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    println!("  Before RMSNorm:");
    show_tensor_stats("input", &embedded);

    let normed = rmsnorm.forward(&embedded)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    println!("  After RMSNorm:");
    show_tensor_stats("output", &normed);
    println!();
    println!("  {} Notice the values are now more uniform (mean closer to 0,", style("See:").cyan().bold());
    println!("  range is tighter). This makes the model numerically stable.");

    wait_for_enter("Press Enter for Step 5...");

    // -------------------------------------------------------------------------
    // Step 5: Causal Self-Attention with RoPE
    // -------------------------------------------------------------------------
    section(5, "Causal Self-Attention with RoPE — The Heart of the Transformer");

    println!();
    println!("  This is the core mechanism from Module 02, Step 03-04.");
    println!("  Each token asks: \"Which other tokens should I pay attention to?\"");
    println!();
    println!("  The steps:");
    println!("    1. Project input into Q (Query), K (Key), V (Value) vectors");
    println!("    2. Split into {} heads (each head gets {} dims)", config.n_heads, config.d_model / config.n_heads);
    println!("    3. Apply RoPE rotation to Q and K (encodes position!)");
    println!("    4. Compute attention: scores = (Q × K^T) / sqrt(d_k)");
    println!("    5. Apply causal mask (can't see future tokens)");
    println!("    6. Softmax → attention weights (probabilities)");
    println!("    7. Weighted sum of V vectors → output");
    println!();
    println!("  Let's trace through the shapes:");
    println!();

    let seq_len = token_ids.len();
    let head_dim = config.d_model / config.n_heads;
    println!("    Input:              (1, {}, {})     — batch, seq_len, d_model", seq_len, config.d_model);
    println!("    After Q/K/V proj:   (1, {}, {})     — same shape, different content", seq_len, config.d_model);
    println!("    Reshape to heads:   (1, {}, {}, {})  — batch, n_heads, seq_len, head_dim", config.n_heads, seq_len, head_dim);
    println!("    After RoPE:         (1, {}, {}, {})  — Q and K rotated by position", config.n_heads, seq_len, head_dim);
    println!("    Attention scores:   (1, {}, {}, {})  — each head: seq_len × seq_len", config.n_heads, seq_len, seq_len);
    println!("    After mask+softmax: (1, {}, {}, {})  — probabilities (rows sum to 1)", config.n_heads, seq_len, seq_len);
    println!("    Weighted values:    (1, {}, {}, {})  — attend to V", config.n_heads, seq_len, head_dim);
    println!("    Concatenate heads:  (1, {}, {})     — back to d_model", seq_len, config.d_model);
    println!("    Output projection:  (1, {}, {})     — final linear layer", seq_len, config.d_model);
    println!();
    println!("  The {} is crucial:", style("causal mask").yellow().bold());
    println!();

    let mask_size = seq_len.min(6);
    println!("    Attention mask (showing {}×{}):", mask_size, mask_size);
    for i in 0..mask_size {
        let row: String = (0..mask_size)
            .map(|j| if j <= i { " ✓  " } else { " ✗  " })
            .collect();
        let label = if i < token_ids.len() {
            format!("'{}'", text.as_bytes()[i] as char)
        } else {
            format!("{}", i)
        };
        println!("    {:>4} │{}", label, row);
    }
    println!();
    println!("  ✓ = can attend,  ✗ = blocked (future token)");
    println!("  Token 'l' can see 'H','e','l' but NOT 'l','o',' ','G','P','T'");
    println!();
    println!("  This is what makes it CAUSAL — each position can only attend to");
    println!("  itself and earlier positions. This is how the model generates text");
    println!("  left-to-right without cheating.");

    wait_for_enter("Press Enter for Step 6...");

    // -------------------------------------------------------------------------
    // Step 6: SwiGLU Feed-Forward Network
    // -------------------------------------------------------------------------
    section(6, "SwiGLU Feed-Forward — The Other Half of the Block");

    println!();
    println!("  After attention, each token passes through a feed-forward network.");
    println!("  This is where the model does its \"thinking\" — transforming the");
    println!("  attended representation into something more useful.");
    println!();
    println!("  Module 02 used a simple FFN:");
    println!("    {} output = down_proj(GELU(up_proj(x)))   [2 matrices]", style("GPT-2:").yellow());
    println!();
    println!("  We use SwiGLU — a gated version with 3 matrices:");
    println!("    {} output = down_proj(SiLU(gate(x)) × up(x))  [3 matrices]", style("Ours:").green());
    println!();
    println!("  The gate controls which features pass through:");
    println!();
    println!("    gate_proj(x) → apply SiLU activation → these are the \"gates\"");
    println!("    up_proj(x)   → these are the \"values\"");
    println!("    gates × values → element-wise product (gate decides what survives)");
    println!("    down_proj(result) → project back to d_model");
    println!();
    println!("  Shapes:");
    println!("    Input:      (1, {}, {})   — d_model", seq_len, config.d_model);
    println!("    gate_proj:  (1, {}, {})  — expand to d_ff", seq_len, config.d_ff);
    println!("    up_proj:    (1, {}, {})  — expand to d_ff", seq_len, config.d_ff);
    println!("    SiLU(gate) × up: (1, {}, {})  — gated values", seq_len, config.d_ff);
    println!("    down_proj:  (1, {}, {})   — compress back to d_model", seq_len, config.d_model);
    println!();
    println!("  SwiGLU uses {} FFN parameters per layer because of the 3rd matrix.", style("50% more").yellow().bold());
    println!("  But it produces better results per parameter — the gating mechanism");
    println!("  lets the model be more selective about which features matter.");

    wait_for_enter("Press Enter for Step 7...");

    // -------------------------------------------------------------------------
    // Step 7: Full Transformer Block
    // -------------------------------------------------------------------------
    section(7, "Full Transformer Block — Putting It Together");

    println!();
    println!("  One transformer block combines everything with residual connections:");
    println!();
    println!("    Input ─────────────────────────────┐");
    println!("      │                                 │ (residual)");
    println!("      ▼                                 │");
    println!("    RMSNorm → Attention (with RoPE) ────+─→ h1");
    println!("      │                                 │");
    println!("      │ ────────────────────────────────┐");
    println!("      │                                 │ (residual)");
    println!("      ▼                                 │");
    println!("    RMSNorm → SwiGLU FFN ───────────────+─→ Output");
    println!();
    println!("  The residual connections (the + arrows) are critical:");
    println!("  output = input + sublayer(input)");
    println!();
    println!("  This means gradients can flow DIRECTLY from the output back to the");
    println!("  input, skipping over the sublayers. Without residuals, deep networks");
    println!("  (24+ layers) would be nearly impossible to train — gradients would");
    println!("  vanish to zero before reaching the early layers.");
    println!();
    println!("  Let's run a real block:");
    println!();

    let varmap3 = VarMap::new();
    let vb3 = VarBuilder::from_varmap(&varmap3, DType::F32, &device);
    let block = TransformerBlock::new(vb3.pp("block"), &config)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    show_tensor_stats("block input", &embedded);

    let block_out = block.forward(&embedded, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    show_tensor_stats("block output", &block_out);

    let diff = (&block_out - &embedded).map_err(|e| anyhow::anyhow!("{e}"))?
        .abs().map_err(|e| anyhow::anyhow!("{e}"))?
        .mean_all().map_err(|e| anyhow::anyhow!("{e}"))?
        .to_scalar::<f32>().map_err(|e| anyhow::anyhow!("{e}"))?;
    println!("    Mean absolute difference from input: {:.6}", style(format!("{:.6}", diff)).yellow());
    println!();
    println!("  {} The shapes are identical (that's the point of residuals).", style("Notice:").cyan().bold());
    println!("  But the VALUES changed — the block transformed the representation.");
    println!("  Our model stacks {} of these blocks. Each one refines the", config.n_layers);
    println!("  representation further.");

    wait_for_enter("Press Enter for Step 8...");

    // -------------------------------------------------------------------------
    // Step 8: Full Model Forward Pass
    // -------------------------------------------------------------------------
    section(8, "Full Model — From Token IDs to Logits");

    println!();
    println!("  Now let's run the COMPLETE model end-to-end:");
    println!();
    println!("    token_ids → TokenEmbed → Block 0 → Block 1 → RMSNorm → LM Head → logits");
    println!();

    let (model, _full_varmap) = Gpt::from_config(&config, DType::F32, &device)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    println!("  Model parameter count: {}", style(config.param_count()).green().bold());
    println!("  Where do the parameters live?");

    let d = config.d_model;
    let ff = config.d_ff;
    let tok_params = config.vocab_size * d;
    let attn_params = 4 * d * d;
    let ffn_params = 3 * d * ff;
    let norm_params = 2 * d;
    let block_params = attn_params + ffn_params + norm_params;

    println!("    Token embedding:     {:>8} ({:.1}%)", tok_params, 100.0 * tok_params as f64 / config.param_count() as f64);
    println!("    Per block:");
    println!("      Attention (Q,K,V,O): {:>6} ({:.1}% of block)", attn_params, 100.0 * attn_params as f64 / block_params as f64);
    println!("      SwiGLU FFN (3 proj): {:>6} ({:.1}% of block)", ffn_params, 100.0 * ffn_params as f64 / block_params as f64);
    println!("      2× RMSNorm:          {:>6} ({:.1}% of block)", norm_params, 100.0 * norm_params as f64 / block_params as f64);
    println!("    × {} blocks:          {:>8}", config.n_layers, config.n_layers * block_params);
    println!("    Final RMSNorm:       {:>8}", d);
    println!("    LM Head:             {:>8} (FREE — weight-tied with embedding!)", 0);
    println!("    ─────────────────────────────");
    println!("    Total:               {:>8}", style(config.param_count()).green().bold());
    println!();
    println!("  {} The FFN dominates ({:.0}% of each block). This is typical!", style("Key:").cyan().bold(), 100.0 * ffn_params as f64 / block_params as f64);
    println!("  And the LM Head is FREE because it shares the embedding weights.");
    println!();

    let logits = model.forward(&input_tensor, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    println!("  Forward pass complete!");
    show_tensor_stats("logits", &logits);
    println!();
    println!("  Logits shape: {:?}", logits.dims());
    println!("  = (1 batch, {} tokens, {} vocab_size)", seq_len, config.vocab_size);
    println!();
    println!("  Each position has {} logits — one per possible next token.", config.vocab_size);
    println!("  The last position's logits predict what comes after the ENTIRE input.");

    wait_for_enter("Press Enter for Step 9...");

    // -------------------------------------------------------------------------
    // Step 9: From Logits to Next Token
    // -------------------------------------------------------------------------
    section(9, "Sampling — Turning Logits Into the Next Token");

    println!();
    println!("  The logits are raw scores — not probabilities. We need softmax:");
    println!();

    let last_logits = logits.narrow(1, seq_len - 1, 1)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .squeeze(0).map_err(|e| anyhow::anyhow!("{e}"))?
        .squeeze(0).map_err(|e| anyhow::anyhow!("{e}"))?;

    let probs = candle_nn::ops::softmax_last_dim(
        &last_logits.unsqueeze(0).map_err(|e| anyhow::anyhow!("{e}"))?
    ).map_err(|e| anyhow::anyhow!("{e}"))?
        .squeeze(0).map_err(|e| anyhow::anyhow!("{e}"))?;

    let probs_vec: Vec<f32> = probs.to_vec1().map_err(|e| anyhow::anyhow!("{e}"))?;

    let mut indexed: Vec<(usize, f32)> = probs_vec.iter().enumerate().map(|(i, &p)| (i, p)).collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    println!("  Top 10 predicted next tokens (after \"{}\")", text);
    println!("  {:>6}  {:>8}  {}", "Token", "Prob", "Char");
    println!("  {:>6}  {:>8}  {}", "─────", "────────", "────");
    for (token_id, prob) in indexed.iter().take(10) {
        let ch = if *token_id < 128 {
            let c = *token_id as u8 as char;
            if c.is_ascii_graphic() || c == ' ' {
                format!("'{}'", c)
            } else {
                format!("\\x{:02x}", token_id)
            }
        } else {
            format!("#{}", token_id)
        };
        let bar_len = (prob * 200.0) as usize;
        let bar: String = "█".repeat(bar_len.min(30));
        println!(
            "  {:>6}  {:>7.4}%  {:>4}  {}",
            token_id,
            prob * 100.0,
            ch,
            style(bar).green()
        );
    }
    println!();
    println!("  {} The predictions are random garbage — the model is untrained!", style("Expected:").cyan().bold());
    println!("  After training, the model would predict sensible next tokens.");
    println!();
    println!("  Sampling strategies (Module 02, Step 06):");
    println!("    Temperature: scale logits by T before softmax (lower = more confident)");
    println!("    Top-k:       only consider the k most likely tokens");
    println!("    Top-p:       only consider tokens until cumulative prob > p");

    wait_for_enter("Press Enter for Step 10...");

    // -------------------------------------------------------------------------
    // Step 10: Training — How the Model Learns
    // -------------------------------------------------------------------------
    section(10, "Training — How the Model Learns (The Loop)");

    println!();
    println!("  Training is where ALL the magic happens. The model starts random");
    println!("  (as you just saw) and gradually learns to predict text.");
    println!();
    println!("  The training loop (you've seen this since Module 01!):");
    println!();
    println!("    for each batch of text:");
    println!("      1. Input:  \"The cat sat on the\"");
    println!("         Target: \"he cat sat on the \" (shifted by 1)");
    println!("      2. Forward: model predicts next token at each position");
    println!("      3. Loss: cross-entropy between predictions and targets");
    println!("      4. Backward: compute gradients (how to adjust each weight)");
    println!("      5. Update: AdamW adjusts weights to reduce loss");
    println!();
    println!("  Let's compute a real loss:");
    println!();

    let targets = Tensor::new(&token_ids[1..], &device)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .unsqueeze(0)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let input_for_loss = Tensor::new(&token_ids[..token_ids.len()-1], &device)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .unsqueeze(0)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    let loss_logits = model.forward(&input_for_loss, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    let (b, s, v) = loss_logits.dims3().map_err(|e| anyhow::anyhow!("{e}"))?;
    let loss_logits_flat = loss_logits.reshape((b * s, v)).map_err(|e| anyhow::anyhow!("{e}"))?;
    let targets_flat = targets.reshape(b * s).map_err(|e| anyhow::anyhow!("{e}"))?;
    let loss = candle_nn::loss::cross_entropy(&loss_logits_flat, &targets_flat)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let loss_val: f32 = loss.to_scalar().map_err(|e| anyhow::anyhow!("{e}"))?;

    println!("    Input tokens:    {:?}  (\"{}\")", &token_ids[..token_ids.len()-1], &text[..text.len()-1]);
    println!("    Target tokens:   {:?}  (\"{}\")", &token_ids[1..], &text[1..]);
    println!("    Cross-entropy loss: {}", style(format!("{:.4}", loss_val)).yellow().bold());
    println!();

    let random_loss = (config.vocab_size as f64).ln();
    println!("    Random baseline: ln({}) = {:.4}", config.vocab_size, random_loss);
    println!("    Our loss:        {:.4}", loss_val);
    println!();
    if (loss_val as f64 - random_loss).abs() < 1.0 {
        println!("    {} Close to random — expected for an untrained model!", style("✓").green().bold());
    } else {
        println!("    (With random weights, loss should be near {:.2})", random_loss);
    }
    println!();
    println!("  After training, the loss drops from ~{:.1} to ~2-3 (model gets better", random_loss);
    println!("  at predicting the next token). The gap between random and trained");
    println!("  represents everything the model has learned about language.");
    println!();
    println!("  The training infrastructure (Module 03):");
    println!("    • AdamW optimizer: adaptive per-parameter learning rates");
    println!("    • Cosine LR schedule: warm up, then decay smoothly");
    println!("    • Gradient accumulation: simulate large batches on limited VRAM");
    println!("    • Gradient clipping: prevent exploding gradient spikes");
    println!("    • BF16 mixed precision: half the memory, 2-8× faster on GPU");

    wait_for_enter("Press Enter for Step 11...");

    // -------------------------------------------------------------------------
    // Step 11: Weight Tying
    // -------------------------------------------------------------------------
    section(11, "Weight Tying — One Matrix, Two Jobs");

    println!();
    println!("  The LM head (output layer) needs to convert hidden states to logits:");
    println!("    logits = hidden_state × W_output   shape: (d_model) × (d_model, vocab_size) → (vocab_size)");
    println!();
    println!("  The token embedding converts token IDs to hidden states:");
    println!("    embedding = W_embed[token_id]       shape: (vocab_size, d_model)");
    println!();
    println!("  {} They're the SAME matrix!", style("Key insight:").cyan().bold());
    println!("    W_output = W_embed^T (transposed)");
    println!();
    println!("  Why this works: the logit for token X is the dot product of the");
    println!("  hidden state with token X's embedding vector. High dot product means");
    println!("  the model is saying \"the current context is similar to how token X");
    println!("  is typically used\" — so X gets a high probability.");
    println!();
    println!("  Parameter savings:");
    println!("    Without tying: {} extra parameters", style(config.vocab_size * config.d_model).yellow());
    println!("    With tying:    {} extra parameters", style(0).green().bold());
    println!();
    println!("  For a real model (vocab=50257, d_model=2048): saves {} parameters!",
        style(format!("{}M", 50257 * 2048 / 1_000_000)).green().bold());

    wait_for_enter("Press Enter for Step 12...");

    // -------------------------------------------------------------------------
    // Step 12: Putting It All Together
    // -------------------------------------------------------------------------
    section(12, "The Complete Picture — Everything Connects");

    println!();
    println!("  You've now seen every component of a modern GPT. Let's recap how");
    println!("  each piece connects to what you learned in the curriculum:");
    println!();
    println!("  ┌───────────────────────────────────────────────────────────────┐");
    println!("  │                     Module 01 (Foundations)                    │");
    println!("  │  Gradients, backprop, neural networks, training loop          │");
    println!("  │  → These power the training loop that optimizes ALL weights   │");
    println!("  ├───────────────────────────────────────────────────────────────┤");
    println!("  │                     Module 02 (Transformers)                  │");
    println!("  │  Embeddings, attention, transformer blocks, mini-GPT          │");
    println!("  │  → The core architecture — we upgraded to modern variants:    │");
    println!("  │    LayerNorm → RMSNorm, GELU → SwiGLU, Absolute → RoPE      │");
    println!("  ├───────────────────────────────────────────────────────────────┤");
    println!("  │                     Module 03 (Training at Scale)             │");
    println!("  │  BPE, AdamW, cosine LR, bf16, gradient accumulation          │");
    println!("  │  → Every one of these is in our training loop                 │");
    println!("  ├───────────────────────────────────────────────────────────────┤");
    println!("  │                     Module 06 (Quantization)                  │");
    println!("  │  fp32, fp16, bf16, int8                                       │");
    println!("  │  → We train in bf16 (same range as fp32, half the memory)    │");
    println!("  ├───────────────────────────────────────────────────────────────┤");
    println!("  │                     Module 14 (Inference Optimization)        │");
    println!("  │  KV cache, flash attention                                    │");
    println!("  │  → RoPE was designed for KV caching (relative positions)     │");
    println!("  └───────────────────────────────────────────────────────────────┘");
    println!();
    println!("  The complete data flow:");
    println!();
    println!("    \"Hello GPT\" → tokenize → [72, 101, 108, ...] → embed → (1, 9, 64)");
    println!("    → Block 0: RMSNorm → RoPE Attention → residual → RMSNorm → SwiGLU → residual");
    println!("    → Block 1: RMSNorm → RoPE Attention → residual → RMSNorm → SwiGLU → residual");
    println!("    → Final RMSNorm → matmul with embedding^T → logits (1, 9, 256)");
    println!("    → softmax → probabilities → sample → next token → decode → text");
    println!();
    println!("  This is the SAME architecture used by:");
    println!("    • Llama (Meta)  • Gemma (Google)  • Mistral  • Qwen (Alibaba)");
    println!("  The only difference is scale. You now understand every piece.");
    println!();
    println!(
        "{}",
        style("  ✓ Teaching session complete! You've traced through a real GPT.").green().bold()
    );
    println!();
    println!("  Next steps:");
    println!("    • Run a real training:  ./target/release/gpt-forge --config configs/learning_small.toml");
    println!("    • Read the code:        src/model/ — each file is one component you just learned");
    println!("    • Try the exercises:    NOTEBOOK.md has 8 hands-on exercises");
    println!("    • Compare:              Look at Nandi-Mini-150M's architecture tricks");
    println!();

    Ok(())
}
