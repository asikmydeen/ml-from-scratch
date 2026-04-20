//! Tokenizer setup — train a BPE tokenizer or load GPT-2's pre-trained one.
//!
//! Uses the `tokenizers` crate (HuggingFace's Rust tokenizer library) which
//! gives us a battle-tested, fast BPE implementation identical to what the
//! Python `transformers` library uses.
//!
//! Tokenized output is saved as raw little-endian `u32` bytes so it can be
//! memory-mapped later by the `DataLoader` for zero-copy batch serving.

use std::fs;
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result};
use tokenizers::decoders::DecoderWrapper;
use tokenizers::models::bpe::{BpeTrainerBuilder, BPE};
use tokenizers::normalizers::NormalizerWrapper;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::processors::PostProcessorWrapper;
use tokenizers::{AddedToken, Tokenizer, TokenizerBuilder};

// ---------------------------------------------------------------------------
// Train a fresh BPE tokenizer from a text corpus
// ---------------------------------------------------------------------------

/// Train a Byte-Pair Encoding tokenizer on the given text file.
///
/// This mirrors the approach used by GPT-2: byte-level BPE with no explicit
/// normalisation (the byte-level pre-tokenizer handles Unicode). The resulting
/// tokenizer can encode any UTF-8 string without unknown tokens.
///
/// # Arguments
/// * `text_path`  — path to the plain-text training corpus
/// * `vocab_size` — desired vocabulary size (e.g. 4096, 8192, 32000)
///
/// # Returns
/// A trained `Tokenizer` ready for encoding and decoding.
pub fn train_tokenizer(text_path: &Path, vocab_size: usize) -> Result<Tokenizer> {
    anyhow::ensure!(
        text_path.exists(),
        "Training text not found: {}",
        text_path.display()
    );

    tracing::info!(
        "Training BPE tokenizer (vocab_size={}) from {}",
        vocab_size,
        text_path.display()
    );

    // Configure the BPE trainer using the builder pattern.
    let mut trainer = BpeTrainerBuilder::new()
        .vocab_size(vocab_size)
        .min_frequency(2)
        .show_progress(true)
        .special_tokens(vec![
            AddedToken::from("<|endoftext|>", true),
            AddedToken::from("<|padding|>", true),
        ])
        .build();

    // Build the tokenizer using TokenizerBuilder — this keeps the generic
    // model type as BPE (matching the trainer), rather than the erased
    // ModelWrapper that Tokenizer::new() produces.
    let mut tokenizer = TokenizerBuilder::<
        BPE,
        NormalizerWrapper,
        PreTokenizerWrapper,
        PostProcessorWrapper,
        DecoderWrapper,
    >::new()
        .with_model(BPE::default())
        .with_pre_tokenizer(Some(PreTokenizerWrapper::ByteLevel(ByteLevel::default())))
        .with_post_processor(Some(PostProcessorWrapper::ByteLevel(ByteLevel::default())))
        .with_decoder(Some(DecoderWrapper::ByteLevel(ByteLevel::default())))
        .build()
        .map_err(|e| anyhow::anyhow!("Failed to build tokenizer: {e}"))?;

    // Train on the corpus file.
    let files = vec![text_path.to_string_lossy().into_owned()];
    tokenizer
        .train_from_files(&mut trainer, files)
        .map_err(|e| anyhow::anyhow!("Tokenizer training failed: {e}"))?;

    tracing::info!("Tokenizer trained — vocab size: {}", tokenizer.get_vocab_size(true));

    // Save and reload as the standard Tokenizer type (ModelWrapper-based)
    // so the return type matches load_pretrained_tokenizer().
    let json = tokenizer
        .to_string(false)
        .map_err(|e| anyhow::anyhow!("Failed to serialize tokenizer: {e}"))?;
    let tokenizer = Tokenizer::from_bytes(json.as_bytes())
        .map_err(|e| anyhow::anyhow!("Failed to deserialize tokenizer: {e}"))?;

    Ok(tokenizer)
}

// ---------------------------------------------------------------------------
// Load GPT-2's pre-trained tokenizer
// ---------------------------------------------------------------------------

/// Load the GPT-2 pre-trained tokenizer from HuggingFace Hub.
///
/// This uses `Tokenizer::from_pretrained` which downloads and caches the
/// tokenizer configuration automatically. The GPT-2 tokenizer has a vocab
/// size of 50257 and uses byte-level BPE.
///
/// Requires the `http` feature on the `tokenizers` crate.
///
/// # Returns
/// A ready-to-use `Tokenizer` with GPT-2's vocabulary and merge rules.
pub fn load_pretrained_tokenizer() -> Result<Tokenizer> {
    tracing::info!("Loading pre-trained GPT-2 tokenizer from HuggingFace Hub");

    let tokenizer = Tokenizer::from_pretrained("gpt2", None)
        .map_err(|e| anyhow::anyhow!("Failed to load GPT-2 tokenizer: {e}"))?;

    tracing::info!(
        "GPT-2 tokenizer loaded — vocab size: {}",
        tokenizer.get_vocab_size(true)
    );
    Ok(tokenizer)
}

// ---------------------------------------------------------------------------
// Tokenize an entire file to binary
// ---------------------------------------------------------------------------

/// Tokenize a text file and save the token IDs as raw little-endian `u32` bytes.
///
/// The binary format is simply `[u32; N]` written contiguously. This allows
/// the `DataLoader` to memory-map the file and read tokens at zero cost
/// without any deserialization.
///
/// # Arguments
/// * `tokenizer`   — a trained or pre-trained tokenizer
/// * `text_path`   — path to the input text file
/// * `output_path` — where to write the binary token file
///
/// # Returns
/// The total number of tokens produced.
pub fn tokenize_file(
    tokenizer: &Tokenizer,
    text_path: &Path,
    output_path: &Path,
) -> Result<usize> {
    anyhow::ensure!(
        text_path.exists(),
        "Text file not found: {}",
        text_path.display()
    );

    tracing::info!(
        "Tokenizing {} -> {}",
        text_path.display(),
        output_path.display()
    );

    // Read the full text into memory. For very large files you'd want to
    // stream in chunks, but for datasets that fit in RAM this is simplest.
    let text = fs::read_to_string(text_path)
        .with_context(|| format!("Failed to read {}", text_path.display()))?;

    // Encode the text. We process the whole thing at once — the tokenizers
    // crate is fast enough that this is fine for files up to a few GB.
    let encoding = tokenizer
        .encode(text.as_str(), false)
        .map_err(|e| anyhow::anyhow!("Tokenization failed: {e}"))?;

    let token_ids = encoding.get_ids(); // &[u32]
    let num_tokens = token_ids.len();

    // Write token IDs as raw little-endian u32 bytes.
    // Each token is 4 bytes, so the file size is exactly num_tokens * 4.
    let mut file = fs::File::create(output_path)
        .with_context(|| format!("Cannot create {}", output_path.display()))?;

    for &id in token_ids {
        file.write_all(&id.to_le_bytes())?;
    }

    file.flush()?;
    tracing::info!(
        "Tokenized {} tokens ({:.2} MB on disk)",
        num_tokens,
        (num_tokens * 4) as f64 / 1_048_576.0
    );

    Ok(num_tokens)
}
