//! GPT Forge — Build, train, and run your own GPT language model from scratch.
//!
//! This crate provides a complete pipeline:
//! 1. Interactive CLI for configuration (`cli`)
//! 2. Model architecture and training configs (`config`)
//! 3. Data loading and tokenisation (`data`)
//! 4. Transformer model implementation (`model`)
//! 5. Training loop with checkpointing (`training`)

pub mod cli;
pub mod config;
pub mod data;
pub mod model;
pub mod teach;
pub mod training;
