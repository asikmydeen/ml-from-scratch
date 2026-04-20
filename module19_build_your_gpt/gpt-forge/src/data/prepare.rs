//! Dataset preparation — convert structured JSON datasets to plain text.
//!
//! Different datasets come in different formats (JSON conversations, JSONL, etc.)
//! This module normalizes them all into plain text files that the tokenizer
//! can process. Each conversation is separated by `<|endoftext|>` tokens.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use anyhow::{Context, Result};

use super::download::Dataset;

/// Prepare a downloaded dataset file for tokenization.
///
/// If the file is already plain text (.txt), returns the path unchanged.
/// If it's JSON/JSONL (e.g. function-calling datasets), converts conversations
/// to a plain text file and returns the path to the converted file.
pub fn prepare_dataset(raw_path: &Path, dataset: &Dataset) -> Result<std::path::PathBuf> {
    match dataset {
        Dataset::GlaiveFunctionCalling => {
            let output = raw_path.with_extension("txt");
            if output.exists() {
                tracing::info!("Prepared text already exists at {}", output.display());
                return Ok(output);
            }
            convert_glaive_json(raw_path, &output)?;
            Ok(output)
        }
        _ => Ok(raw_path.to_path_buf()),
    }
}

/// Convert the Glaive function-calling JSON dataset to plain text.
///
/// Input format (glaive-function-calling-v2.json):
/// ```json
/// [
///   {
///     "system": "SYSTEM: You are a helpful assistant with access to...\n{\"name\": \"func\"...}",
///     "chat": "USER: ...\nASSISTANT: <functioncall> {...}\nFUNCTION RESPONSE: {...}\nASSISTANT: ..."
///   },
///   ...
/// ]
/// ```
///
/// Output format (plain text, one conversation per block, separated by <|endoftext|>):
/// ```text
/// SYSTEM: You are a helpful assistant...
/// USER: What's the weather?
/// ASSISTANT: <functioncall> {"name": "get_weather", "arguments": {"city": "NYC"}}
/// FUNCTION RESPONSE: {"temp": 72}
/// ASSISTANT: It's 72°F in NYC.
/// <|endoftext|>
/// ```
fn convert_glaive_json(input_path: &Path, output_path: &Path) -> Result<()> {
    tracing::info!(
        "Converting Glaive JSON → text: {} → {}",
        input_path.display(),
        output_path.display()
    );

    let raw = fs::read_to_string(input_path)
        .with_context(|| format!("Failed to read {}", input_path.display()))?;

    // Parse the JSON array. The file is a single JSON array of objects.
    let records: Vec<serde_json::Value> = serde_json::from_str(&raw)
        .with_context(|| "Failed to parse Glaive JSON — expected a JSON array")?;

    let mut output = fs::File::create(output_path)
        .with_context(|| format!("Cannot create {}", output_path.display()))?;

    let total = records.len();
    let mut written = 0;

    for record in &records {
        let system = record.get("system").and_then(|v| v.as_str()).unwrap_or("");
        let chat = record.get("chat").and_then(|v| v.as_str()).unwrap_or("");

        if chat.is_empty() {
            continue;
        }

        // Write the system prompt (trimmed)
        let system_trimmed = system.trim();
        if !system_trimmed.is_empty() {
            writeln!(output, "{}", system_trimmed)?;
        }

        // Write the chat conversation
        writeln!(output, "{}", chat.trim())?;

        // Separator between conversations
        writeln!(output, "<|endoftext|>")?;

        written += 1;
    }

    output.flush()?;
    let file_size = fs::metadata(output_path)?.len();
    tracing::info!(
        "Converted {} conversations ({:.1} MB text)",
        written,
        file_size as f64 / 1_048_576.0
    );

    if written == 0 {
        anyhow::bail!("No conversations extracted from {} records", total);
    }

    Ok(())
}

/// Convert a JSONL file (one JSON per line) with ShareGPT format to plain text.
///
/// Each line has:
/// ```json
/// {"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}
/// ```
#[allow(dead_code)]
fn convert_sharegpt_jsonl(input_path: &Path, output_path: &Path) -> Result<()> {
    tracing::info!(
        "Converting ShareGPT JSONL → text: {} → {}",
        input_path.display(),
        output_path.display()
    );

    let file = fs::File::open(input_path)
        .with_context(|| format!("Failed to open {}", input_path.display()))?;
    let reader = BufReader::new(file);

    let mut output = fs::File::create(output_path)
        .with_context(|| format!("Cannot create {}", output_path.display()))?;

    let mut written = 0;

    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }

        let record: serde_json::Value = serde_json::from_str(&line)
            .with_context(|| "Failed to parse JSONL line")?;

        let conversations = match record.get("conversations").and_then(|v| v.as_array()) {
            Some(c) => c,
            None => continue,
        };

        for msg in conversations {
            let role = msg.get("from").and_then(|v| v.as_str()).unwrap_or("unknown");
            let value = msg.get("value").and_then(|v| v.as_str()).unwrap_or("");

            let prefix = match role {
                "human" => "USER",
                "gpt" => "ASSISTANT",
                "function_call" => "ASSISTANT",
                "observation" => "FUNCTION RESPONSE",
                "system" => "SYSTEM",
                other => other,
            };

            writeln!(output, "{}: {}", prefix, value.trim())?;
        }

        writeln!(output, "<|endoftext|>")?;
        written += 1;
    }

    output.flush()?;
    tracing::info!("Converted {} conversations from JSONL", written);
    Ok(())
}
