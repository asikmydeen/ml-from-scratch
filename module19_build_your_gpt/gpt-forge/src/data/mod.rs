//! Data pipeline for GPT training.
//!
//! This module handles the full data lifecycle:
//! 1. **Download** — fetch datasets (TinyStories, Glaive Function Calling) from HuggingFace
//! 2. **Prepare**  — convert structured JSON datasets to plain text for tokenization
//! 3. **Tokenize** — convert raw text to token IDs using BPE (train or load GPT-2)
//! 4. **Load**    — memory-mapped batched data loading with random sampling

pub mod download;
pub mod loader;
pub mod prepare;
pub mod tokenizer;

pub use download::{download_dataset, Dataset};
pub use loader::DataLoader;
pub use prepare::prepare_dataset;
pub use tokenizer::{load_pretrained_tokenizer, tokenize_file, train_tokenizer};
