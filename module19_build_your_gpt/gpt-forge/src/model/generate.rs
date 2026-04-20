// generate.rs — Text generation with sampling strategies
//
// Once a GPT model is trained, we use it to generate text autoregressively:
//   1. Start with a prompt (sequence of token IDs)
//   2. Feed the prompt through the model to get logits for the next token
//   3. Sample a token from the logits (using temperature, top-k, top-p)
//   4. Append the sampled token to the sequence
//   5. Repeat until we've generated enough tokens
//
// Sampling strategies control the trade-off between quality and diversity:
//
//   - Temperature: scales logits before softmax. Lower temperature (e.g., 0.5)
//     makes the distribution sharper (more confident/repetitive). Higher temperature
//     (e.g., 1.5) makes it flatter (more creative/random). Temperature = 1.0 is
//     the default (unmodified distribution).
//
//   - Top-k: only consider the k most likely tokens, zero out the rest.
//     Prevents sampling very unlikely tokens. k=50 is a common default.
//
//   - Top-p (nucleus sampling): only consider the smallest set of tokens whose
//     cumulative probability exceeds p. More dynamic than top-k — it adapts
//     to the shape of the distribution. p=0.9 is a common default.

use candle_core::{Result, Tensor};
use rand::distributions::Distribution;
use rand::Rng;

use super::gpt::Gpt;

// ---------------------------------------------------------------------------
// Generation Configuration
// ---------------------------------------------------------------------------

/// Configuration for text generation.
///
/// Controls the sampling strategy and generation length.
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    /// Maximum number of new tokens to generate
    pub max_new_tokens: usize,
    /// Temperature for logit scaling (1.0 = no change, <1.0 = sharper, >1.0 = flatter)
    pub temperature: f64,
    /// Top-k: only sample from the top k tokens (0 = disabled)
    pub top_k: usize,
    /// Top-p (nucleus): only sample from tokens with cumulative prob >= p (1.0 = disabled)
    pub top_p: f64,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 100,
            temperature: 1.0,
            top_k: 50,
            top_p: 0.9,
        }
    }
}

// ---------------------------------------------------------------------------
// Sampling Functions
// ---------------------------------------------------------------------------

/// Apply temperature scaling to logits.
///
/// Divides logits by the temperature value before softmax:
///   - temperature < 1.0: sharpens the distribution (more confident predictions)
///   - temperature = 1.0: no change
///   - temperature > 1.0: flattens the distribution (more uniform/random)
///
/// Mathematically: softmax(logits / T) produces a distribution with the same
/// mode but different entropy. Lower T -> lower entropy -> more deterministic.
fn apply_temperature(logits: &Tensor, temperature: f64) -> Result<Tensor> {
    if (temperature - 1.0).abs() < 1e-8 {
        return Ok(logits.clone());
    }
    logits / temperature
}

/// Apply top-k filtering to logits.
///
/// Keeps only the top k highest logits, setting all others to -infinity.
/// This prevents the model from sampling extremely unlikely tokens.
///
/// Algorithm:
///   1. Sort logits in descending order
///   2. Find the k-th highest value (the threshold)
///   3. Set all logits below the threshold to -infinity
fn apply_top_k(logits: &Tensor, k: usize) -> Result<Tensor> {
    let vocab_size = logits.dim(candle_core::D::Minus1)?;
    if k == 0 || k >= vocab_size {
        return Ok(logits.clone());
    }

    // Sort logits in descending order to find the k-th value
    let sorted = logits.arg_sort_last_dim(false)?; // indices sorted descending
    let sorted_logits = logits.gather(&sorted, candle_core::D::Minus1)?;

    // The k-th value is the threshold — anything below it gets masked
    let threshold = sorted_logits.narrow(candle_core::D::Minus1, k - 1, 1)?;

    // Create mask: 1 where logits >= threshold, 0 elsewhere
    let mask = logits.ge(&threshold.broadcast_as(logits.shape())?)?;

    // Where mask is 0, replace with -inf
    let neg_inf = Tensor::new(&[-1e9f32], logits.device())?.broadcast_as(logits.shape())?;
    let mask_f = mask.to_dtype(logits.dtype())?;
    let inv_mask_f = (mask_f.ones_like()? - &mask_f)?;

    // result = logits * mask + neg_inf * (1 - mask)
    let result = (logits * &mask_f)?.add(&(neg_inf * inv_mask_f)?)?;
    Ok(result)
}

/// Apply top-p (nucleus) sampling to logits.
///
/// Keeps the smallest set of tokens whose cumulative probability exceeds p.
/// Unlike top-k which uses a fixed number of tokens, top-p adapts to the
/// distribution — if the model is confident, fewer tokens are kept; if
/// uncertain, more tokens are kept.
///
/// Algorithm:
///   1. Sort logits in descending order
///   2. Compute softmax (probabilities)
///   3. Compute cumulative sum of probabilities
///   4. Find where cumulative sum exceeds p
///   5. Zero out all tokens beyond that point
fn apply_top_p(logits: &Tensor, p: f64) -> Result<Tensor> {
    if p >= 1.0 {
        return Ok(logits.clone());
    }

    // Sort logits in descending order
    let sorted_indices = logits.arg_sort_last_dim(false)?;
    let sorted_logits = logits.gather(&sorted_indices, candle_core::D::Minus1)?;

    // Compute softmax probabilities of the sorted logits
    let sorted_probs = candle_nn::ops::softmax_last_dim(&sorted_logits)?;

    // Cumulative sum of probabilities
    let cumulative_probs = sorted_probs.cumsum(candle_core::D::Minus1)?;

    // Create mask: keep tokens where cumulative prob <= p (plus the first token that exceeds p)
    // We shift cumulative_probs right by 1 so that the token that first crosses p is included
    let threshold = Tensor::new(&[p as f32], logits.device())?.broadcast_as(cumulative_probs.shape())?;

    // Mask: 1 where cumsum - current_prob < p (i.e., before crossing the threshold)
    // This is equivalent to: the shifted cumsum (excluding current token) < p
    let shifted_cumsum = (&cumulative_probs - &sorted_probs)?;
    let mask = shifted_cumsum.lt(&threshold)?;
    let mask_f = mask.to_dtype(sorted_logits.dtype())?;

    // Apply mask to sorted logits
    let neg_inf = Tensor::new(&[-1e9f32], logits.device())?.broadcast_as(sorted_logits.shape())?;
    let inv_mask_f = (mask_f.ones_like()? - &mask_f)?;
    let masked_sorted = (&sorted_logits * &mask_f)?.add(&(&neg_inf * &inv_mask_f)?)?;

    // Unsort: scatter back to original positions
    // Create an "inverse permutation" to put values back in their original positions
    let result = scatter_to_original(&masked_sorted, &sorted_indices, logits)?;
    Ok(result)
}

/// Scatter sorted values back to their original positions.
///
/// Given sorted values and the indices that produced the sort, reconstruct
/// the original ordering. This is the inverse of a gather operation.
fn scatter_to_original(sorted_values: &Tensor, sorted_indices: &Tensor, _original: &Tensor) -> Result<Tensor> {
    // Create inverse permutation: arg_sort on sorted_indices gives us
    // for each original position, its rank in sorted order.
    // Then gathering from sorted_values with this inverse index
    // reconstructs the original ordering.
    let inv_indices = sorted_indices.arg_sort_last_dim(true)?;
    sorted_values.gather(&inv_indices, candle_core::D::Minus1)
}

/// Sample a single token from a probability distribution.
///
/// Converts logits to probabilities via softmax, then samples one token
/// according to those probabilities using the provided RNG.
fn sample_from_logits(logits: &Tensor, rng: &mut impl Rng) -> Result<u32> {
    let probs = candle_nn::ops::softmax_last_dim(logits)?;
    let probs_vec: Vec<f32> = probs.squeeze(0)?.to_vec1()?;

    // Use weighted index sampling
    let dist = rand::distributions::WeightedIndex::new(&probs_vec)
        .map_err(|e| candle_core::Error::Msg(format!("Sampling error: {e}")))?;

    Ok(dist.sample(rng) as u32)
}

// ---------------------------------------------------------------------------
// Generation Loop
// ---------------------------------------------------------------------------

/// Autoregressively generate tokens from a prompt.
///
/// Starting from the prompt token IDs, repeatedly:
///   1. Run the model on the current sequence
///   2. Extract logits for the last position (the prediction for the next token)
///   3. Apply temperature scaling, top-k, and top-p filtering
///   4. Sample a token from the filtered distribution
///   5. Append the token and repeat
///
/// The sequence grows by one token per step. If the sequence exceeds the
/// model's max_seq_len, we truncate from the left (sliding window) to stay
/// within the context window.
///
/// # Arguments
/// * `model` - The trained GPT model
/// * `prompt_tokens` - Initial token IDs (1D tensor or slice)
/// * `gen_config` - Generation parameters (temperature, top_k, top_p, max_new_tokens)
/// * `device` - The compute device (CPU or CUDA)
///
/// # Returns
/// A vector of all generated token IDs (not including the prompt).
pub fn generate(
    model: &Gpt,
    prompt_tokens: &[u32],
    gen_config: &GenerationConfig,
    device: &candle_core::Device,
) -> Result<Vec<u32>> {
    let max_seq_len = model.config().max_seq_len;
    let mut rng = rand::thread_rng();
    let mut generated: Vec<u32> = Vec::with_capacity(gen_config.max_new_tokens);

    // Build the running sequence (prompt + generated so far)
    let mut sequence: Vec<u32> = prompt_tokens.to_vec();

    for _step in 0..gen_config.max_new_tokens {
        // Truncate to max_seq_len if the sequence is too long (sliding window)
        let context = if sequence.len() > max_seq_len {
            &sequence[sequence.len() - max_seq_len..]
        } else {
            &sequence[..]
        };

        // Create input tensor: (1, seq_len)
        let input = Tensor::new(context, device)?.unsqueeze(0)?;

        // Forward pass (inference mode, no dropout)
        let logits = model.forward(&input, false)?;

        // Extract logits for the last position: (1, vocab_size)
        let seq_len = context.len();
        let last_logits = logits.narrow(1, seq_len - 1, 1)?.squeeze(1)?;

        // Move to CPU and cast to f32 for sampling
        // (arg_sort/sampling are cheap on CPU and avoids CUDA kernel limitations)
        let last_logits = last_logits.to_device(&candle_core::Device::Cpu)?.to_dtype(candle_core::DType::F32)?;

        // Apply temperature scaling
        let scaled = apply_temperature(&last_logits, gen_config.temperature)?;

        // Apply top-k filtering
        let filtered = apply_top_k(&scaled, gen_config.top_k)?;

        // Apply top-p (nucleus) filtering
        let filtered = apply_top_p(&filtered, gen_config.top_p)?;

        // Sample the next token
        let next_token = sample_from_logits(&filtered, &mut rng)?;

        sequence.push(next_token);
        generated.push(next_token);
    }

    Ok(generated)
}

/// Greedy generation: always pick the most likely next token.
///
/// This is deterministic — no randomness. Useful for evaluation and debugging.
/// Tends to produce repetitive text for open-ended generation, but is reliable
/// for tasks with clear "correct" answers.
pub fn generate_greedy(
    model: &Gpt,
    prompt_tokens: &[u32],
    max_new_tokens: usize,
    device: &candle_core::Device,
) -> Result<Vec<u32>> {
    let max_seq_len = model.config().max_seq_len;
    let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens);
    let mut sequence: Vec<u32> = prompt_tokens.to_vec();

    for _step in 0..max_new_tokens {
        let context = if sequence.len() > max_seq_len {
            &sequence[sequence.len() - max_seq_len..]
        } else {
            &sequence[..]
        };

        let input = Tensor::new(context, device)?.unsqueeze(0)?;
        let logits = model.forward(&input, false)?;

        let seq_len = context.len();
        let last_logits = logits.narrow(1, seq_len - 1, 1)?.squeeze(1)?;
        let last_logits = last_logits.to_device(&candle_core::Device::Cpu)?.to_dtype(candle_core::DType::F32)?;

        // Argmax: pick the token with the highest logit
        // squeeze(0) removes the batch dim so argmax returns a scalar
        let next_token = last_logits
            .squeeze(0)?
            .argmax(0)?
            .to_scalar::<u32>()?;

        sequence.push(next_token);
        generated.push(next_token);
    }

    Ok(generated)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn test_temperature_scaling() -> Result<()> {
        let device = Device::Cpu;
        let logits = Tensor::new(&[1.0f32, 2.0, 3.0], &device)?.unsqueeze(0)?;

        // Temperature = 1.0 should not change logits
        let scaled = apply_temperature(&logits, 1.0)?;
        let diff = (&logits - &scaled)?.abs()?.sum_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-6);

        // Temperature = 0.5 should double the logits
        let scaled = apply_temperature(&logits, 0.5)?;
        let expected = Tensor::new(&[2.0f32, 4.0, 6.0], &device)?.unsqueeze(0)?;
        let diff = (&expected - &scaled)?
            .abs()?
            .sum_all()?
            .to_scalar::<f32>()?;
        assert!(diff < 1e-5);

        Ok(())
    }

    #[test]
    fn test_top_k_filtering() -> Result<()> {
        let device = Device::Cpu;
        let logits = Tensor::new(&[1.0f32, 5.0, 3.0, 2.0, 4.0], &device)?.unsqueeze(0)?;

        // Top-2 should keep only the 2 highest values (5.0 and 4.0)
        let filtered = apply_top_k(&logits, 2)?;
        let vals: Vec<f32> = filtered.squeeze(0)?.to_vec1()?;

        // Positions 1 and 4 should remain, others should be very negative
        assert!(vals[0] < -1e8, "Position 0 (1.0) should be masked");
        assert!((vals[1] - 5.0).abs() < 1e-5, "Position 1 (5.0) should remain");
        assert!(vals[2] < -1e8, "Position 2 (3.0) should be masked");
        assert!(vals[3] < -1e8, "Position 3 (2.0) should be masked");
        assert!((vals[4] - 4.0).abs() < 1e-5, "Position 4 (4.0) should remain");

        Ok(())
    }

    #[test]
    fn test_top_k_disabled() -> Result<()> {
        let device = Device::Cpu;
        let logits = Tensor::new(&[1.0f32, 2.0, 3.0], &device)?.unsqueeze(0)?;

        // k=0 should be a no-op
        let filtered = apply_top_k(&logits, 0)?;
        let diff = (&logits - &filtered)?
            .abs()?
            .sum_all()?
            .to_scalar::<f32>()?;
        assert!(diff < 1e-6);

        Ok(())
    }

    #[test]
    fn test_top_p_disabled() -> Result<()> {
        let device = Device::Cpu;
        let logits = Tensor::new(&[1.0f32, 2.0, 3.0], &device)?.unsqueeze(0)?;

        // p=1.0 should be a no-op
        let filtered = apply_top_p(&logits, 1.0)?;
        let diff = (&logits - &filtered)?
            .abs()?
            .sum_all()?
            .to_scalar::<f32>()?;
        assert!(diff < 1e-6);

        Ok(())
    }

    fn tiny_test_config() -> crate::config::GptConfig {
        crate::config::GptConfig {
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
    fn test_greedy_generation_runs() -> Result<()> {
        let config = tiny_test_config();
        let device = Device::Cpu;
        let (model, _varmap) = Gpt::from_config(&config, DType::F32, &device)?;

        let prompt = vec![0u32, 1, 2];
        let generated = generate_greedy(&model, &prompt, 5, &device)?;

        // Should generate exactly 5 tokens
        assert_eq!(generated.len(), 5);

        // All tokens should be valid vocabulary indices
        for &tok in &generated {
            assert!(
                (tok as usize) < config.vocab_size,
                "Token {tok} >= vocab_size {}",
                config.vocab_size
            );
        }

        Ok(())
    }

    #[test]
    fn test_sampled_generation_runs() -> Result<()> {
        let config = tiny_test_config();
        let device = Device::Cpu;
        let (model, _varmap) = Gpt::from_config(&config, DType::F32, &device)?;

        let prompt = vec![0u32, 1, 2];
        let gen_config = GenerationConfig {
            max_new_tokens: 5,
            temperature: 0.8,
            top_k: 10,
            top_p: 0.9,
        };

        let generated = generate(&model, &prompt, &gen_config, &device)?;
        assert_eq!(generated.len(), 5);

        Ok(())
    }
}
