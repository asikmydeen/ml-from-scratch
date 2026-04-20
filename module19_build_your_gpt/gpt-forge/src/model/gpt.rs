// gpt.rs — Full GPT model assembly (Llama-style architecture)
//
// Modern architecture:
//   1. Token embeddings only (no positional — RoPE handles position in attention)
//   2. RMSNorm instead of LayerNorm
//   3. SwiGLU feed-forward
//   4. Weight tying: lm_head shares weights with token embedding
//
//   token_ids -> TokenEmb -> [TransformerBlock] x N -> RMSNorm -> lm_head (tied) -> logits

use candle_core::{DType, Result, Tensor};
use candle_nn::{VarBuilder, VarMap};

use crate::config::GptConfig;
use super::block::{RmsNorm, TransformerBlock};
use super::embedding::TokenEmbedding;

// ---------------------------------------------------------------------------
// Config validation
// ---------------------------------------------------------------------------

fn validate_config(config: &GptConfig) -> Result<()> {
    if config.d_model % config.n_heads != 0 {
        candle_core::bail!(
            "d_model ({}) must be divisible by n_heads ({})",
            config.d_model,
            config.n_heads
        );
    }
    if config.vocab_size == 0 {
        candle_core::bail!("vocab_size must be > 0");
    }
    if config.max_seq_len == 0 {
        candle_core::bail!("max_seq_len must be > 0");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// GPT Model
// ---------------------------------------------------------------------------

/// Complete GPT language model with Llama-style architecture.
///
/// Uses RoPE (no positional embedding table), RMSNorm, SwiGLU, and weight
/// tying between the token embedding and language model head.
#[derive(Debug)]
pub struct Gpt {
    token_emb: TokenEmbedding,
    blocks: Vec<TransformerBlock>,
    ln_f: RmsNorm,
    dropout: f64,
    config: GptConfig,
}

impl Gpt {
    pub fn new(vb: VarBuilder, config: &GptConfig) -> Result<Self> {
        validate_config(config)?;

        let token_emb = TokenEmbedding::new(vb.pp("embedding.token_emb"), config)?;

        let mut blocks = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let block = TransformerBlock::new(vb.pp(format!("blocks.{i}")), config)?;
            blocks.push(block);
        }

        let ln_f = RmsNorm::new(config.d_model, 1e-5, vb.pp("ln_f"))?;

        Ok(Self {
            token_emb,
            blocks,
            ln_f,
            dropout: config.dropout,
            config: config.clone(),
        })
    }

    /// Forward pass: token IDs -> logits.
    ///
    /// Weight tying: the lm_head uses the token embedding weight matrix
    /// transposed, so output logits are dot products with embedding vectors.
    /// This saves ~vocab_size * d_model parameters and often improves quality.
    pub fn forward(&self, token_ids: &Tensor, train: bool) -> Result<Tensor> {
        // Step 1: Token embeddings (no positional — RoPE handles it in attention)
        let mut h = self.token_emb.forward(token_ids)?;

        if train && self.dropout > 0.0 {
            h = candle_nn::ops::dropout(&h, self.dropout as f32)?;
        }

        // Step 2: Transformer blocks
        for block in &self.blocks {
            h = block.forward(&h, train)?;
        }

        // Step 3: Final RMSNorm
        h = self.ln_f.forward(&h)?;

        // Step 4: Weight-tied lm_head — matmul with embedding weights
        // embedding shape: (vocab_size, d_model) -> transposed: (d_model, vocab_size)
        // h shape: (batch, seq_len, d_model)
        // logits = h @ embedding^T -> (batch, seq_len, vocab_size)
        let emb_weight = self.token_emb.embeddings().embeddings().t()?;
        let logits = h.broadcast_matmul(&emb_weight)?;

        Ok(logits)
    }

    /// Parameter count. With weight tying, lm_head doesn't add extra params.
    /// No positional embedding table either (RoPE is parameter-free).
    pub fn param_count(config: &GptConfig) -> usize {
        let d = config.d_model;
        let n = config.n_layers;
        let v = config.vocab_size;
        let f = config.d_ff;
        let bias_count = if config.bias { 1 } else { 0 };

        // Token embedding only (no positional, no lm_head due to tying)
        let tok_emb = v * d;

        // Per block:
        //   Attention: Q,K,V,Out = 4*(d*d + bias*d)
        //   SwiGLU FFN: gate(d*f) + up(d*f) + down(f*d) + biases
        //   2 RMSNorms: 2*d (weight only, no bias)
        let attn_per_block = 4 * (d * d + bias_count * d);
        let ffn_per_block = 3 * d * f + bias_count * (2 * f + d);
        let norm_per_block = 2 * d;
        let per_block = attn_per_block + ffn_per_block + norm_per_block;

        // Final RMSNorm: d (weight only)
        let final_norm = d;

        tok_emb + (n * per_block) + final_norm
    }

    pub fn config(&self) -> &GptConfig {
        &self.config
    }

    pub fn from_config(
        config: &GptConfig,
        dtype: DType,
        device: &candle_core::Device,
    ) -> Result<(Self, VarMap)> {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, dtype, device);
        let model = Self::new(vb, config)?;
        Ok((model, varmap))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn tiny_test_config() -> GptConfig {
        GptConfig {
            vocab_size: 256,
            d_model: 64,
            n_heads: 4,
            n_layers: 2,
            d_ff: 256,
            max_seq_len: 128,
            dropout: 0.0,
            bias: true,
            swiglu: true,
        }
    }

    #[test]
    fn test_gpt_forward_shape() -> Result<()> {
        let config = tiny_test_config();
        let device = Device::Cpu;
        let (model, _varmap) = Gpt::from_config(&config, DType::F32, &device)?;

        let input = Tensor::zeros((2, 16), DType::U32, &device)?;
        let logits = model.forward(&input, false)?;

        assert_eq!(logits.dims(), &[2, 16, config.vocab_size]);
        Ok(())
    }

    #[test]
    fn test_gpt_single_token() -> Result<()> {
        let config = tiny_test_config();
        let device = Device::Cpu;
        let (model, _varmap) = Gpt::from_config(&config, DType::F32, &device)?;

        let input = Tensor::zeros((1, 1), DType::U32, &device)?;
        let logits = model.forward(&input, false)?;

        assert_eq!(logits.dims(), &[1, 1, config.vocab_size]);
        Ok(())
    }

    #[test]
    fn test_param_count() {
        let config = tiny_test_config();
        let count = Gpt::param_count(&config);
        assert!(count > 0);
        assert!(count < 1_000_000, "Tiny model params: {count}");
    }

    #[test]
    fn test_config_validation() {
        let good = tiny_test_config();
        assert!(validate_config(&good).is_ok());

        let bad = GptConfig {
            d_model: 65,
            n_heads: 4,
            ..good
        };
        assert!(validate_config(&bad).is_err());

        let bad = GptConfig {
            vocab_size: 0,
            ..good
        };
        assert!(validate_config(&bad).is_err());
    }
}
