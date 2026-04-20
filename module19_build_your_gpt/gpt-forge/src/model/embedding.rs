// embedding.rs — Token and positional embeddings for GPT
//
// GPT-2 uses two learned embedding tables:
//   1. Token embeddings: map each token ID to a dense vector (vocab_size x d_model)
//   2. Positional embeddings: encode position information (max_seq_len x d_model)
//
// Unlike the original Transformer which uses fixed sinusoidal positional encodings,
// GPT-2 learns the positional embeddings during training. The final embedding is
// the sum of token + positional embeddings, followed by dropout for regularization.

use candle_core::{Result, Tensor};
use candle_nn::{Embedding, Module, VarBuilder};

use crate::config::GptConfig;

// ---------------------------------------------------------------------------
// Token Embedding
// ---------------------------------------------------------------------------

/// Learned token embedding table: maps token IDs (integers) to dense vectors.
///
/// This is a simple lookup table of shape (vocab_size, d_model). Each row
/// corresponds to one token in the vocabulary. During the forward pass, we
/// index into this table using the input token IDs.
#[derive(Debug)]
pub struct TokenEmbedding {
    embedding: Embedding,
}

impl TokenEmbedding {
    /// Create a new token embedding table.
    ///
    /// The VarBuilder handles weight initialization and parameter naming.
    /// The weight matrix has shape (vocab_size, d_model).
    pub fn new(vb: VarBuilder, config: &GptConfig) -> Result<Self> {
        let embedding = candle_nn::embedding(config.vocab_size, config.d_model, vb.pp("weight"))?;
        Ok(Self { embedding })
    }

    /// Look up embeddings for a batch of token IDs.
    ///
    /// Input:  token_ids of shape (batch_size, seq_len) with dtype u32
    /// Output: embeddings of shape (batch_size, seq_len, d_model)
    pub fn forward(&self, token_ids: &Tensor) -> Result<Tensor> {
        self.embedding.forward(token_ids)
    }

    /// Return a reference to the underlying embedding, useful for weight tying
    /// with the language model head (lm_head shares weights with token embeddings).
    pub fn embeddings(&self) -> &Embedding {
        &self.embedding
    }
}

// ---------------------------------------------------------------------------
// Positional Embedding
// ---------------------------------------------------------------------------

/// Learned positional embedding table (GPT-2 style).
///
/// Each position in the sequence (0..max_seq_len) gets its own learned vector
/// of dimension d_model. This is in contrast to the original Transformer which
/// uses fixed sinusoidal encodings. The learned approach lets the model discover
/// whatever positional patterns are most useful during training.
///
/// Shape: (max_seq_len, d_model)
#[derive(Debug)]
pub struct PositionalEmbedding {
    embedding: Embedding,
}

impl PositionalEmbedding {
    /// Create a new positional embedding table.
    ///
    /// The weight matrix has shape (max_seq_len, d_model).
    pub fn new(vb: VarBuilder, config: &GptConfig) -> Result<Self> {
        let embedding =
            candle_nn::embedding(config.max_seq_len, config.d_model, vb.pp("weight"))?;
        Ok(Self { embedding })
    }

    /// Look up positional embeddings for positions 0..seq_len.
    ///
    /// Creates a position tensor [0, 1, 2, ..., seq_len-1] and indexes into
    /// the embedding table. The result has shape (1, seq_len, d_model) which
    /// broadcasts across the batch dimension when added to token embeddings.
    pub fn forward(&self, seq_len: usize, device: &candle_core::Device) -> Result<Tensor> {
        // Create position indices: [0, 1, 2, ..., seq_len - 1]
        let positions = Tensor::arange(0u32, seq_len as u32, device)?;
        // Look up embeddings: (seq_len, d_model), then unsqueeze for batch broadcast
        let pos_emb = self.embedding.forward(&positions)?;
        pos_emb.unsqueeze(0) // (1, seq_len, d_model)
    }
}

// ---------------------------------------------------------------------------
// Combined embedding: token + position + dropout
// ---------------------------------------------------------------------------

/// Full embedding layer that combines token embeddings with positional embeddings.
///
/// Forward pass:
///   1. Look up token embeddings from the token ID input
///   2. Look up positional embeddings for positions 0..seq_len
///   3. Add them element-wise (broadcasting across batch)
///   4. Apply dropout for regularization
///
/// The dropout is essential during training — it randomly zeros out some
/// embedding dimensions, forcing the model to not rely on any single feature.
#[derive(Debug)]
pub struct CombinedEmbedding {
    pub token_emb: TokenEmbedding,
    pub pos_emb: PositionalEmbedding,
    dropout: f64,
}

impl CombinedEmbedding {
    pub fn new(vb: VarBuilder, config: &GptConfig) -> Result<Self> {
        let token_emb = TokenEmbedding::new(vb.pp("token_emb"), config)?;
        let pos_emb = PositionalEmbedding::new(vb.pp("pos_emb"), config)?;
        Ok(Self {
            token_emb,
            pos_emb,
            dropout: config.dropout,
        })
    }

    /// Compute combined embeddings for a batch of token sequences.
    ///
    /// Input:  token_ids of shape (batch_size, seq_len)
    /// Output: embeddings of shape (batch_size, seq_len, d_model)
    pub fn forward(&self, token_ids: &Tensor, train: bool) -> Result<Tensor> {
        let (_batch_size, seq_len) = token_ids.dims2()?;
        let device = token_ids.device();

        // Token embeddings: (batch, seq_len, d_model)
        let tok = self.token_emb.forward(token_ids)?;

        // Positional embeddings: (1, seq_len, d_model) — broadcasts over batch
        let pos = self.pos_emb.forward(seq_len, device)?;

        // Sum and apply dropout (broadcast_add handles batch dim mismatch)
        let combined = tok.broadcast_add(&pos)?;

        if train && self.dropout > 0.0 {
            candle_nn::ops::dropout(&combined, self.dropout as f32)
        } else {
            Ok(combined)
        }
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
            dropout: 0.0, // disable dropout for deterministic tests
            bias: true,
            swiglu: true,
        }
    }

    #[test]
    fn test_token_embedding_shape() -> Result<()> {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let config = test_config();

        let emb = TokenEmbedding::new(vb, &config)?;
        let input = Tensor::zeros((2, 8), DType::U32, &device)?; // batch=2, seq=8
        let output = emb.forward(&input)?;

        assert_eq!(output.dims(), &[2, 8, 64]); // (batch, seq, d_model)
        Ok(())
    }

    #[test]
    fn test_positional_embedding_shape() -> Result<()> {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let config = test_config();

        let emb = PositionalEmbedding::new(vb, &config)?;
        let output = emb.forward(8, &device)?;

        assert_eq!(output.dims(), &[1, 8, 64]); // (1, seq, d_model)
        Ok(())
    }

    #[test]
    fn test_combined_embedding_shape() -> Result<()> {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let config = test_config();

        let emb = CombinedEmbedding::new(vb, &config)?;
        let input = Tensor::zeros((2, 8), DType::U32, &device)?;
        let output = emb.forward(&input, false)?;

        assert_eq!(output.dims(), &[2, 8, 64]); // (batch, seq, d_model)
        Ok(())
    }
}
