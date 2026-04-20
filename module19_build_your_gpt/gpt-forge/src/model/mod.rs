// model/mod.rs — Re-exports all GPT model components
//
// Llama-style decoder-only transformer using the candle ML framework.
// Architecture: RoPE + RMSNorm + SwiGLU + weight-tied lm_head.

pub mod attention;
pub mod block;
pub mod embedding;
pub mod generate;
pub mod gpt;

pub use attention::CausalSelfAttention;
pub use block::{RmsNorm, TransformerBlock};
pub use embedding::TokenEmbedding;
pub use generate::{generate, generate_greedy, GenerationConfig};
pub use gpt::Gpt;
