// block.rs — Transformer block (Llama-style pre-norm architecture)
//
// Modern architecture using RMSNorm + SwiGLU, following Llama/Gemma/Mistral.
//
// Architecture of one block:
//
//   Input
//     |
//     +---> RMSNorm --> CausalSelfAttention --+
//     |                                       |  (residual connection)
//     +<--------------------------------------+
//     |
//     +---> RMSNorm --> SwiGLU FFN --+
//     |                              |  (residual connection)
//     +<-----------------------------+
//     |
//   Output

use candle_core::{DType, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder};

use super::attention::CausalSelfAttention;
use crate::config::GptConfig;

// ---------------------------------------------------------------------------
// RMSNorm (replaces LayerNorm — faster, no mean computation)
// ---------------------------------------------------------------------------

/// Root Mean Square Layer Normalization.
///
/// Unlike LayerNorm which centers by subtracting the mean, RMSNorm only
/// normalizes by the RMS (root mean square) of the activations. This is
/// ~10-15% faster than LayerNorm and empirically equivalent in quality.
/// Used by Llama, Gemma, Mistral, and most modern LLMs.
///
/// Formula: x * weight / sqrt(mean(x^2) + eps)
#[derive(Debug)]
pub struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    pub fn new(dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get_with_hints(dim, "weight", candle_nn::Init::Const(1.0))?;
        Ok(Self { weight, eps })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x_f32 = x.to_dtype(DType::F32)?;
        let sq = (&x_f32 * &x_f32)?;
        let mean_sq = sq.mean_keepdim(candle_core::D::Minus1)?;
        let rms = (mean_sq + self.eps)?.sqrt()?;
        let normed = x_f32.broadcast_div(&rms)?;
        let normed = normed.to_dtype(x.dtype())?;
        normed.broadcast_mul(&self.weight)
    }
}

// ---------------------------------------------------------------------------
// Feed-Forward Networks
// ---------------------------------------------------------------------------

/// SwiGLU feed-forward network (Llama/Gemma/Mistral style).
///
/// SwiGLU uses a gated mechanism: two parallel projections, one through
/// SiLU (swish) activation, multiplied element-wise, then projected down.
///
/// Formula: down_proj(silu(gate_proj(x)) * up_proj(x))
#[derive(Debug)]
struct SwiGluFeedForward {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    dropout: f64,
}

impl SwiGluFeedForward {
    fn new(vb: VarBuilder, config: &GptConfig) -> Result<Self> {
        let linear_fn = if config.bias {
            candle_nn::linear
        } else {
            candle_nn::linear_no_bias
        };

        let gate_proj = linear_fn(config.d_model, config.d_ff, vb.pp("gate_proj"))?;
        let up_proj = linear_fn(config.d_model, config.d_ff, vb.pp("up_proj"))?;
        let down_proj = linear_fn(config.d_ff, config.d_model, vb.pp("down_proj"))?;

        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
            dropout: config.dropout,
        })
    }

    fn forward(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        let gate = candle_nn::ops::silu(&self.gate_proj.forward(x)?)?;
        let up = self.up_proj.forward(x)?;
        let h = (gate * up)?;
        let h = self.down_proj.forward(&h)?;

        if train && self.dropout > 0.0 {
            candle_nn::ops::dropout(&h, self.dropout as f32)
        } else {
            Ok(h)
        }
    }
}

/// Simple GELU feed-forward network (GPT-2 style).
///
/// Formula: down_proj(gelu(up_proj(x)))
#[derive(Debug)]
struct SimpleFeedForward {
    up_proj: Linear,
    down_proj: Linear,
    dropout: f64,
}

impl SimpleFeedForward {
    fn new(vb: VarBuilder, config: &GptConfig) -> Result<Self> {
        let linear_fn = if config.bias {
            candle_nn::linear
        } else {
            candle_nn::linear_no_bias
        };

        let up_proj = linear_fn(config.d_model, config.d_ff, vb.pp("up_proj"))?;
        let down_proj = linear_fn(config.d_ff, config.d_model, vb.pp("down_proj"))?;

        Ok(Self {
            up_proj,
            down_proj,
            dropout: config.dropout,
        })
    }

    fn forward(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        let h = self.up_proj.forward(x)?;
        let h = h.gelu_erf()?;
        let h = self.down_proj.forward(&h)?;

        if train && self.dropout > 0.0 {
            candle_nn::ops::dropout(&h, self.dropout as f32)
        } else {
            Ok(h)
        }
    }
}

/// Enum to dispatch between FFN variants.
#[derive(Debug)]
enum FeedForward {
    SwiGlu(SwiGluFeedForward),
    Simple(SimpleFeedForward),
}

impl FeedForward {
    fn forward(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        match self {
            Self::SwiGlu(ffn) => ffn.forward(x, train),
            Self::Simple(ffn) => ffn.forward(x, train),
        }
    }
}

// ---------------------------------------------------------------------------
// Norm layer abstraction
// ---------------------------------------------------------------------------

/// Enum to dispatch between norm variants.
#[derive(Debug)]
enum Norm {
    Rms(RmsNorm),
    Layer(candle_nn::LayerNorm),
}

impl Norm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Rms(n) => n.forward(x),
            Self::Layer(n) => Module::forward(n, x),
        }
    }
}

// ---------------------------------------------------------------------------
// Transformer Block
// ---------------------------------------------------------------------------

/// A single Transformer block supporting both modern (RMSNorm + SwiGLU)
/// and legacy (LayerNorm + GELU FFN) architectures.
#[derive(Debug)]
pub struct TransformerBlock {
    ln1: Norm,
    attn: CausalSelfAttention,
    ln2: Norm,
    ffn: FeedForward,
    dropout: f64,
}

impl TransformerBlock {
    pub fn new(vb: VarBuilder, config: &GptConfig) -> Result<Self> {
        let (ln1, ln2) = if config.swiglu {
            (
                Norm::Rms(RmsNorm::new(config.d_model, 1e-5, vb.pp("ln1"))?),
                Norm::Rms(RmsNorm::new(config.d_model, 1e-5, vb.pp("ln2"))?),
            )
        } else {
            (
                Norm::Layer(candle_nn::layer_norm(config.d_model, 1e-5, vb.pp("ln1"))?),
                Norm::Layer(candle_nn::layer_norm(config.d_model, 1e-5, vb.pp("ln2"))?),
            )
        };

        let attn = CausalSelfAttention::new(vb.pp("attn"), config)?;

        let ffn = if config.swiglu {
            FeedForward::SwiGlu(SwiGluFeedForward::new(vb.pp("ffn"), config)?)
        } else {
            FeedForward::Simple(SimpleFeedForward::new(vb.pp("ffn"), config)?)
        };

        Ok(Self {
            ln1,
            attn,
            ln2,
            ffn,
            dropout: config.dropout,
        })
    }

    /// Forward pass through the Transformer block.
    ///
    /// Input shape:  (batch, seq_len, d_model)
    /// Output shape: (batch, seq_len, d_model)
    pub fn forward(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        // Sub-layer 1: Pre-norm -> Attention -> Residual
        let residual = x;
        let h = self.ln1.forward(x)?;
        let h = self.attn.forward(&h, train)?;
        let h = if train && self.dropout > 0.0 {
            candle_nn::ops::dropout(&h, self.dropout as f32)?
        } else {
            h
        };
        let x = (residual + h)?;

        // Sub-layer 2: Pre-norm -> FFN -> Residual
        let residual = &x;
        let h = self.ln2.forward(&x)?;
        let h = self.ffn.forward(&h, train)?;
        let h = if train && self.dropout > 0.0 {
            candle_nn::ops::dropout(&h, self.dropout as f32)?
        } else {
            h
        };
        residual + h
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_nn::VarMap;

    fn test_config() -> GptConfig {
        GptConfig {
            vocab_size: 100,
            d_model: 64,
            n_heads: 4,
            n_layers: 2,
            d_ff: 256,
            max_seq_len: 32,
            dropout: 0.0,
            bias: true,
            swiglu: true,
        }
    }

    #[test]
    fn test_block_preserves_shape() -> Result<()> {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let config = test_config();

        let block = TransformerBlock::new(vb, &config)?;
        let input = Tensor::randn(0f32, 1.0, (2, 8, 64), &device)?;
        let output = block.forward(&input, false)?;

        assert_eq!(output.dims(), input.dims());
        Ok(())
    }

    #[test]
    fn test_block_different_from_input() -> Result<()> {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let config = test_config();

        let block = TransformerBlock::new(vb, &config)?;
        let input = Tensor::randn(0f32, 1.0, (1, 4, 64), &device)?;
        let output = block.forward(&input, false)?;

        let diff = (&output - &input)?.abs()?.sum_all()?.to_scalar::<f32>()?;
        assert!(diff > 0.0, "Block output should differ from input");
        Ok(())
    }

    #[test]
    fn test_rmsnorm_preserves_shape() -> Result<()> {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);

        let norm = RmsNorm::new(64, 1e-5, vb)?;
        let input = Tensor::randn(0f32, 1.0, (2, 8, 64), &device)?;
        let output = norm.forward(&input)?;

        assert_eq!(output.dims(), input.dims());
        Ok(())
    }
}
