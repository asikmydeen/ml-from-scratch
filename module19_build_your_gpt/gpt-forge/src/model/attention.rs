// attention.rs — Multi-head causal self-attention with RoPE
//
// Uses Rotary Position Embeddings (RoPE) instead of learned absolute positions.
// RoPE encodes position by rotating Q and K vectors — nearby tokens get similar
// rotations, distant tokens get different rotations. This gives better length
// generalization and eliminates the need for a separate position embedding table.
//
// RoPE is used by Llama, Gemma, Mistral, and most modern LLMs.

use candle_core::{DType, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder};

use crate::config::GptConfig;

// ---------------------------------------------------------------------------
// RoPE (Rotary Position Embeddings)
// ---------------------------------------------------------------------------

/// Precomputed RoPE frequency table.
///
/// RoPE works by rotating pairs of dimensions in the Q and K vectors.
/// Each pair gets a different rotation frequency based on position:
///   freq_i = 1 / (base^(2i/d)) for dimension pair i
///   rotation at position p = p * freq_i
///
/// We precompute cos and sin tables for all positions up to max_seq_len.
#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
}

impl RotaryEmbedding {
    /// Build the RoPE frequency tables for a given head dimension and max sequence length.
    pub fn new(head_dim: usize, max_seq_len: usize, device: &candle_core::Device) -> Result<Self> {
        let half_dim = head_dim / 2;
        let base: f32 = 10000.0;

        // Frequencies: 1/base^(2i/d) for i in [0, half_dim)
        let freqs: Vec<f32> = (0..half_dim)
            .map(|i| 1.0 / base.powf(2.0 * i as f32 / head_dim as f32))
            .collect();
        let freqs = Tensor::from_vec(freqs, (1, half_dim), device)?;

        // Positions: [0, 1, 2, ..., max_seq_len-1]
        let positions: Vec<f32> = (0..max_seq_len).map(|p| p as f32).collect();
        let positions = Tensor::from_vec(positions, (max_seq_len, 1), device)?;

        // Outer product: (max_seq_len, half_dim) of angles
        let angles = positions.matmul(&freqs)?;

        // Precompute cos and sin, shape: (1, 1, max_seq_len, half_dim) for broadcasting
        let cos = angles.cos()?.unsqueeze(0)?.unsqueeze(0)?;
        let sin = angles.sin()?.unsqueeze(0)?.unsqueeze(0)?;

        Ok(Self { cos, sin })
    }

    /// Apply rotary embeddings to Q or K tensor.
    ///
    /// Input shape: (batch, n_heads, seq_len, head_dim)
    /// The rotation pairs adjacent dimensions: (x0,x1), (x2,x3), ...
    pub fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let seq_len = x.dim(2)?;
        let half_dim = x.dim(3)? / 2;

        // Slice precomputed tables to current sequence length
        let cos = self.cos.narrow(2, 0, seq_len)?.to_dtype(x.dtype())?;
        let sin = self.sin.narrow(2, 0, seq_len)?.to_dtype(x.dtype())?;

        // Split x into first half and second half of dimensions
        let x1 = x.narrow(3, 0, half_dim)?;
        let x2 = x.narrow(3, half_dim, half_dim)?;

        // Apply rotation: [x1*cos - x2*sin, x1*sin + x2*cos]
        let rotated_x1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
        let rotated_x2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;

        Tensor::cat(&[&rotated_x1, &rotated_x2], 3)
    }
}

// ---------------------------------------------------------------------------
// Causal Self-Attention with RoPE
// ---------------------------------------------------------------------------

/// Multi-head causal self-attention with Rotary Position Embeddings.
#[derive(Debug)]
pub struct CausalSelfAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    rope: RotaryEmbedding,
    n_heads: usize,
    head_dim: usize,
    dropout: f64,
}

impl CausalSelfAttention {
    pub fn new(vb: VarBuilder, config: &GptConfig) -> Result<Self> {
        let d_model = config.d_model;
        let head_dim = d_model / config.n_heads;
        assert_eq!(
            d_model % config.n_heads,
            0,
            "d_model ({d_model}) must be divisible by n_heads ({})",
            config.n_heads
        );

        let linear_fn = if config.bias {
            candle_nn::linear
        } else {
            candle_nn::linear_no_bias
        };

        let q_proj = linear_fn(d_model, d_model, vb.pp("q_proj"))?;
        let k_proj = linear_fn(d_model, d_model, vb.pp("k_proj"))?;
        let v_proj = linear_fn(d_model, d_model, vb.pp("v_proj"))?;
        let out_proj = linear_fn(d_model, d_model, vb.pp("out_proj"))?;

        let rope = RotaryEmbedding::new(head_dim, config.max_seq_len, vb.device())?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            rope,
            n_heads: config.n_heads,
            head_dim,
            dropout: config.dropout,
        })
    }

    /// Forward pass with RoPE applied to Q and K.
    ///
    /// Input shape:  (batch, seq_len, d_model)
    /// Output shape: (batch, seq_len, d_model)
    pub fn forward(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        let (batch, seq_len, _d_model) = x.dims3()?;

        // Step 1: Linear projections
        let q = self.q_proj.forward(x)?;
        let k = self.k_proj.forward(x)?;
        let v = self.v_proj.forward(x)?;

        // Step 2: Reshape to (batch, n_heads, seq_len, head_dim)
        let q = q
            .reshape((batch, seq_len, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = k
            .reshape((batch, seq_len, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((batch, seq_len, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        // Step 3: Apply RoPE to Q and K (not V — this is by design)
        let q = self.rope.apply(&q)?;
        let k = self.rope.apply(&k)?;

        // Step 4: Scaled dot-product attention
        let scale = (self.head_dim as f64).sqrt();
        let attn_scores = (q.matmul(&k.transpose(2, 3)?)? / scale)?;

        // Step 5: Causal mask
        let mask = Self::causal_mask(seq_len, x.device(), x.dtype())?;
        let attn_scores = attn_scores.broadcast_add(&mask)?;

        // Step 6: Softmax
        let attn_weights = candle_nn::ops::softmax_last_dim(&attn_scores)?;

        // Step 7: Dropout
        let attn_weights = if train && self.dropout > 0.0 {
            candle_nn::ops::dropout(&attn_weights, self.dropout as f32)?
        } else {
            attn_weights
        };

        // Step 8: Weighted sum + reshape + output projection
        let attn_output = attn_weights.matmul(&v)?;
        let attn_output = attn_output
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, seq_len, self.n_heads * self.head_dim))?;

        self.out_proj.forward(&attn_output)
    }

    /// Causal mask: 0 for allowed positions, -1e9 for future positions.
    fn causal_mask(seq_len: usize, device: &candle_core::Device, dtype: DType) -> Result<Tensor> {
        let mut mask_data = vec![0u8; seq_len * seq_len];
        for i in 0..seq_len {
            for j in 0..=i {
                mask_data[i * seq_len + j] = 1;
            }
        }
        let mask = Tensor::from_vec(mask_data, (seq_len, seq_len), device)?;
        let mask = mask.to_dtype(dtype)?;
        let neg_inf = ((mask.ones_like()? - &mask)? * -1e9)?;
        neg_inf.unsqueeze(0)?.unsqueeze(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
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
    fn test_attention_output_shape() -> Result<()> {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let config = test_config();

        let attn = CausalSelfAttention::new(vb, &config)?;
        let input = Tensor::randn(0f32, 1.0, (2, 8, 64), &device)?;
        let output = attn.forward(&input, false)?;

        assert_eq!(output.dims(), &[2, 8, 64]);
        Ok(())
    }

    #[test]
    fn test_causal_mask_blocks_future() -> Result<()> {
        let device = Device::Cpu;
        let mask = CausalSelfAttention::causal_mask(4, &device, DType::F32)?;
        let mask = mask.squeeze(0)?.squeeze(0)?;

        let val: f32 = mask.get(0)?.get(1)?.to_scalar()?;
        assert!(val < -1e8, "Future position should be masked (got {val})");

        let val: f32 = mask.get(1)?.get(0)?.to_scalar()?;
        assert!(
            val.abs() < 1e-6,
            "Past position should not be masked (got {val})"
        );

        Ok(())
    }

    #[test]
    fn test_rope_preserves_shape() -> Result<()> {
        let device = Device::Cpu;
        let rope = RotaryEmbedding::new(16, 32, &device)?;
        let input = Tensor::randn(0f32, 1.0, (2, 4, 8, 16), &device)?;
        let output = rope.apply(&input)?;
        assert_eq!(output.dims(), input.dims());
        Ok(())
    }
}
