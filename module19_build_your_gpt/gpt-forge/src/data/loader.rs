//! Batched data loading with memory-mapped I/O.
//!
//! The `DataLoader` reads from a binary token file (produced by `tokenize_file`)
//! using `memmap2` for zero-copy access. Each call to `next_batch` samples a
//! random set of contiguous sequences and returns `(input, target)` tensor pairs
//! where `target` is `input` shifted right by one position — exactly what a
//! causal language model needs.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use memmap2::Mmap;
use rand::Rng;

// ---------------------------------------------------------------------------
// DataLoader
// ---------------------------------------------------------------------------

/// Memory-mapped batched data loader for GPT training.
///
/// Tokens are stored on disk as contiguous little-endian `u32` values.
/// The mmap lets us access them without loading the entire file into RAM,
/// which matters for multi-GB datasets.
///
/// Each batch is assembled by picking `batch_size` random offsets into the
/// token stream and slicing out `seq_len + 1` tokens at each offset:
///
/// ```text
///   tokens[offset .. offset + seq_len]       -> input
///   tokens[offset + 1 .. offset + seq_len + 1] -> target
/// ```
pub struct DataLoader {
    /// Memory-mapped view of the binary token file.
    mmap: Mmap,

    /// Number of tokens in each sequence (context window).
    seq_len: usize,

    /// Number of sequences per batch.
    batch_size: usize,

    /// Device to place tensors on (CPU or CUDA).
    device: Device,

    /// Total number of tokens in the dataset.
    num_tokens: usize,
}

impl DataLoader {
    /// Create a new `DataLoader` from a binary token file.
    ///
    /// The token file must contain raw little-endian `u32` values (as produced
    /// by `tokenize_file`). Its size must be a multiple of 4 bytes and contain
    /// at least `seq_len + 1` tokens.
    ///
    /// # Arguments
    /// * `token_file` — path to the binary token file
    /// * `seq_len`    — context window length (number of tokens per sequence)
    /// * `batch_size` — number of sequences per batch
    /// * `device`     — device for the output tensors (CPU / CUDA)
    pub fn new(
        token_file: &Path,
        seq_len: usize,
        batch_size: usize,
        device: &Device,
    ) -> Result<Self> {
        let file = fs::File::open(token_file)
            .with_context(|| format!("Cannot open token file: {}", token_file.display()))?;

        // Safety: the file is read-only and we don't modify the mapping.
        let mmap = unsafe {
            Mmap::map(&file)
                .with_context(|| format!("Failed to mmap {}", token_file.display()))?
        };

        // Each token is a u32 = 4 bytes.
        let file_len = mmap.len();
        anyhow::ensure!(
            file_len % 4 == 0,
            "Token file size ({file_len} bytes) is not a multiple of 4"
        );
        let num_tokens = file_len / 4;

        anyhow::ensure!(
            num_tokens > seq_len,
            "Token file has {num_tokens} tokens but seq_len is {seq_len} — \
             need at least seq_len + 1 tokens"
        );

        tracing::info!(
            "DataLoader: {} tokens, seq_len={}, batch_size={}, device={:?}",
            num_tokens,
            seq_len,
            batch_size,
            device
        );

        Ok(Self {
            mmap,
            seq_len,
            batch_size,
            device: device.clone(),
            num_tokens,
        })
    }

    /// Sample a random batch of `(input, target)` tensors.
    ///
    /// Each sequence in the batch starts at a uniformly random offset in the
    /// token stream. This means the model sees a different random window of
    /// the dataset on every call — no epoch boundaries, no sequential sweep.
    ///
    /// # Returns
    /// * `input`  — shape `[batch_size, seq_len]`, dtype `u32`
    /// * `target` — shape `[batch_size, seq_len]`, dtype `u32`
    ///
    /// where `target[b][i] = input[b][i + 1]` (shifted by one position).
    pub fn next_batch(&self) -> candle_core::Result<(Tensor, Tensor)> {
        let mut rng = rand::thread_rng();

        // The maximum valid starting offset: we need seq_len + 1 tokens
        // starting from the offset (seq_len for input, +1 for the last target).
        let max_offset = self.num_tokens - self.seq_len - 1;

        let mut input_data: Vec<u32> = Vec::with_capacity(self.batch_size * self.seq_len);
        let mut target_data: Vec<u32> = Vec::with_capacity(self.batch_size * self.seq_len);

        for _ in 0..self.batch_size {
            // Pick a random starting position.
            let offset = rng.gen_range(0..=max_offset);

            // Read seq_len + 1 contiguous tokens from the mmap.
            // Each token is 4 bytes (little-endian u32).
            let byte_start = offset * 4;
            let byte_end = byte_start + (self.seq_len + 1) * 4;
            let bytes = &self.mmap[byte_start..byte_end];

            // Convert bytes to u32 tokens.
            let tokens: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();

            // input  = tokens[0 .. seq_len]
            // target = tokens[1 .. seq_len + 1]
            input_data.extend_from_slice(&tokens[..self.seq_len]);
            target_data.extend_from_slice(&tokens[1..=self.seq_len]);
        }

        // Create tensors on the target device.
        // We use DType::U32 to match the token ID type.
        let input = Tensor::from_vec(
            input_data,
            &[self.batch_size, self.seq_len],
            &self.device,
        )?;
        let target = Tensor::from_vec(
            target_data,
            &[self.batch_size, self.seq_len],
            &self.device,
        )?;

        Ok((input, target))
    }

    /// Total number of tokens in the dataset.
    pub fn num_tokens(&self) -> usize {
        self.num_tokens
    }

    /// Estimate how many batches fit in one "epoch" of `tokens_per_epoch` tokens.
    ///
    /// Since we sample randomly (with replacement), there's no true epoch
    /// boundary. This is a convenience for scheduling learning rate decay
    /// or logging: it tells you how many batches consume roughly
    /// `tokens_per_epoch` tokens in total.
    ///
    /// If you want one full pass over the dataset, pass `self.num_tokens()`.
    pub fn num_batches(&self, tokens_per_epoch: usize) -> usize {
        let tokens_per_batch = self.batch_size * self.seq_len;
        if tokens_per_batch == 0 {
            return 0;
        }
        tokens_per_epoch / tokens_per_batch
    }
}
