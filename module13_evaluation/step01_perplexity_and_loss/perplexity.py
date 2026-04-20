"""
Perplexity and Loss — Measuring Language Model Quality
=======================================================

This script demonstrates:
1. Computing perplexity of a model on different text domains
2. Comparing two models' perplexity head-to-head
3. Bits-per-character (BPC) computation for tokenizer-independent comparison
4. Per-token loss visualization to see where models struggle
5. How domain-specific text affects perplexity

Perplexity = exp(average cross-entropy loss)
Intuition: "How many tokens is the model choosing between on average?"
Lower perplexity = better model (more confident, more accurate predictions)
"""

import torch
import torch.nn.functional as F
import numpy as np
import math
import time
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============================================================
# Configuration
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

# ============================================================
# Sample texts from different domains
# ============================================================
TEXTS = {
    "wikipedia": """
    The Transformer architecture was introduced in 2017 by researchers at Google in the paper
    "Attention Is All You Need". It replaced recurrent neural networks as the dominant architecture
    for natural language processing tasks. The key innovation was the self-attention mechanism,
    which allows the model to weigh the importance of different parts of the input sequence when
    producing each output element. Unlike RNNs, Transformers can process all positions in parallel,
    making them significantly faster to train on modern hardware. The architecture consists of an
    encoder and decoder, each composed of multiple layers of multi-head self-attention and
    feed-forward neural networks. Since its introduction, the Transformer has been adapted for
    a wide range of tasks including machine translation, text generation, image recognition,
    and protein structure prediction.
    """,

    "python_code": """
    def binary_search(arr, target):
        left, right = 0, len(arr) - 1
        while left <= right:
            mid = (left + right) // 2
            if arr[mid] == target:
                return mid
            elif arr[mid] < target:
                left = mid + 1
            else:
                right = mid - 1
        return -1

    def merge_sort(arr):
        if len(arr) <= 1:
            return arr
        mid = len(arr) // 2
        left = merge_sort(arr[:mid])
        right = merge_sort(arr[mid:])
        return merge(left, right)

    def merge(left, right):
        result = []
        i = j = 0
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                result.append(left[i])
                i += 1
            else:
                result.append(right[j])
                j += 1
        result.extend(left[i:])
        result.extend(right[j:])
        return result
    """,

    "poetry": """
    Do not go gentle into that good night,
    Old age should burn and rave at close of day;
    Rage, rage against the dying of the light.

    Though wise men at their end know dark is right,
    Because their words had forked no lightning they
    Do not go gentle into that good night.

    Good men, the last wave by, crying how bright
    Their frail deeds might have danced in a green bay,
    Rage, rage against the dying of the light.
    """,

    "casual_chat": """
    hey so like i was thinking about getting a new laptop but idk if i should wait for the
    new ones coming out next month lol. my friend says the m4 macbook is amazing but its
    kinda expensive tbh. what do u think? also did u see that new movie everyone is talking
    about? apparently its really good but the reviews are all over the place haha. anyway
    wanna grab coffee later? im free after 3 if thats cool with you. lmk!!
    """,

    "repetitive": """
    The cat sat on the mat. The dog sat on the rug. The bird sat on the branch.
    The cat sat on the mat. The dog sat on the rug. The bird sat on the branch.
    The cat sat on the mat. The dog sat on the rug. The bird sat on the branch.
    The cat sat on the mat. The dog sat on the rug. The bird sat on the branch.
    """,
}


def load_model_and_tokenizer(model_name: str):
    """Load a causal language model and its tokenizer."""
    print(f"\nLoading {model_name}...")
    start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        device_map=DEVICE,
    )
    model.set_default_device = None  # Suppress warnings
    model.requires_grad_(False)

    elapsed = time.time() - start
    param_count = sum(p.numel() for p in model.parameters())
    print(f"  Loaded in {elapsed:.1f}s | {param_count/1e6:.0f}M parameters")

    return model, tokenizer


def compute_perplexity(
    model, tokenizer, text: str, max_length: int = 1024, stride: int = 512
):
    """
    Compute perplexity of a model on a given text.

    Uses a sliding window approach for texts longer than the model's context window.
    This is the standard method used in language model evaluation.

    Args:
        model: The causal language model
        tokenizer: The tokenizer
        text: Input text to compute perplexity on
        max_length: Maximum context window size
        stride: How much to slide the window (overlap = max_length - stride)

    Returns:
        dict with perplexity, loss, bits_per_char, and per-token details
    """
    # Tokenize the full text
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids.to(DEVICE)
    seq_len = input_ids.size(1)

    # Track negative log-likelihoods for each token
    nlls = []
    token_losses = []  # Per-token loss for visualization
    prev_end = 0

    # Sliding window approach
    for begin in range(0, seq_len, stride):
        end = min(begin + max_length, seq_len)
        target_begin = max(begin, prev_end)  # Only score new tokens (avoid double-counting)
        target_len = end - target_begin

        # Get the input window
        input_window = input_ids[:, begin:end]

        # Create labels: -100 for tokens we don't want to score
        # We only score tokens from target_begin to end
        labels = input_window.clone()
        labels[:, : -(end - target_begin)] = -100  # Mask overlap region

        with torch.no_grad():
            outputs = model(input_window, labels=labels)
            # The loss is averaged over non-masked tokens
            neg_log_likelihood = outputs.loss * target_len

        nlls.append(neg_log_likelihood.item())

        # Compute per-token losses for visualization
        logits = outputs.logits[:, :-1, :]  # Shift: predict next token
        shift_labels = input_window[:, 1:]  # Shift: actual next token
        per_token_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="none",
        )
        for i in range(target_begin - begin, end - begin - 1):
            token_id = input_ids[0, begin + i + 1].item()
            token_str = tokenizer.decode([token_id])
            loss_val = per_token_loss[i].item()
            token_losses.append((token_str, loss_val))

        prev_end = end
        if end == seq_len:
            break

    # Compute perplexity
    total_nll = sum(nlls)
    total_tokens = len(token_losses)

    if total_tokens == 0:
        return {"perplexity": float("inf"), "loss": float("inf")}

    avg_nll = total_nll / total_tokens
    perplexity = math.exp(avg_nll)

    # Compute bits-per-character (BPC)
    # BPC = NLL / ln(2) / chars_per_token
    total_chars = len(text.strip())
    bpc = (total_nll / math.log(2)) / total_chars if total_chars > 0 else float("inf")

    return {
        "perplexity": perplexity,
        "loss": avg_nll,
        "bpc": bpc,
        "total_tokens": total_tokens,
        "total_chars": total_chars,
        "token_losses": token_losses,
    }


def print_results_table(results: dict, model_name: str):
    """Print a formatted table of perplexity results across domains."""
    print(f"\n{'='*70}")
    print(f"  Perplexity Results for: {model_name}")
    print(f"{'='*70}")
    print(f"  {'Domain':<20} {'Perplexity':>12} {'Loss':>10} {'BPC':>8} {'Tokens':>8}")
    print(f"  {'-'*20} {'-'*12} {'-'*10} {'-'*8} {'-'*8}")

    for domain, result in sorted(results.items(), key=lambda x: x[1]["perplexity"]):
        print(
            f"  {domain:<20} {result['perplexity']:>12.2f} "
            f"{result['loss']:>10.4f} {result['bpc']:>8.4f} {result['total_tokens']:>8d}"
        )

    print(f"{'='*70}")


def show_per_token_losses(token_losses: list, domain: str, top_n: int = 10):
    """Show the tokens with highest and lowest losses (most/least surprising)."""
    if not token_losses:
        return

    sorted_losses = sorted(token_losses, key=lambda x: x[1], reverse=True)

    print(f"\n  Most SURPRISING tokens in '{domain}' (highest loss):")
    print(f"  {'Token':<20} {'Loss':>10} {'Perplexity':>12}")
    print(f"  {'-'*20} {'-'*10} {'-'*12}")
    for token, loss in sorted_losses[:top_n]:
        ppl = math.exp(loss)
        token_repr = repr(token)[:18]
        print(f"  {token_repr:<20} {loss:>10.4f} {ppl:>12.1f}")

    print(f"\n  Most PREDICTABLE tokens in '{domain}' (lowest loss):")
    print(f"  {'Token':<20} {'Loss':>10} {'Perplexity':>12}")
    print(f"  {'-'*20} {'-'*10} {'-'*12}")
    for token, loss in sorted_losses[-top_n:]:
        ppl = math.exp(loss)
        token_repr = repr(token)[:18]
        print(f"  {token_repr:<20} {loss:>10.4f} {ppl:>12.1f}")


def compare_models(model_names: list, texts: dict):
    """Compare perplexity of multiple models on the same texts."""
    all_results = {}

    for model_name in model_names:
        model, tokenizer = load_model_and_tokenizer(model_name)
        results = {}

        for domain, text in texts.items():
            print(f"  Computing perplexity on '{domain}'...")
            result = compute_perplexity(model, tokenizer, text)
            results[domain] = result

        all_results[model_name] = results
        print_results_table(results, model_name)

        # Show per-token analysis for one domain
        if "wikipedia" in results and results["wikipedia"]["token_losses"]:
            show_per_token_losses(results["wikipedia"]["token_losses"], "wikipedia")

        # Free memory
        del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # Head-to-head comparison
    if len(model_names) >= 2:
        print(f"\n{'='*70}")
        print(f"  HEAD-TO-HEAD COMPARISON")
        print(f"{'='*70}")
        print(f"  {'Domain':<20}", end="")
        for name in model_names:
            short_name = name.split("/")[-1][:15]
            print(f" {short_name:>15}", end="")
        print(f" {'Winner':>15}")
        print(f"  {'-'*20}", end="")
        for _ in model_names:
            print(f" {'-'*15}", end="")
        print(f" {'-'*15}")

        for domain in texts:
            print(f"  {domain:<20}", end="")
            ppls = []
            for name in model_names:
                ppl = all_results[name][domain]["perplexity"]
                ppls.append(ppl)
                print(f" {ppl:>15.2f}", end="")

            winner_idx = ppls.index(min(ppls))
            winner = model_names[winner_idx].split("/")[-1][:15]
            print(f" {winner:>15}")

        print(f"{'='*70}")

    return all_results


def demonstrate_perplexity_basics():
    """Show the basic math of perplexity with simple examples."""
    print("\n" + "=" * 70)
    print("  PERPLEXITY BASICS — Understanding the Math")
    print("=" * 70)

    # Example 1: Perfect prediction
    print("\n  Example 1: What if the model always predicts the right token?")
    print("  P(correct) = 1.0 for every token")
    print(f"  Loss = -log(1.0) = {-math.log(1.0):.4f}")
    print(f"  Perplexity = exp(0) = {math.exp(0):.4f}")
    print("  -> The model is 'choosing between' 1 token (perfect!)")

    # Example 2: Coin flip
    print("\n  Example 2: What if the model gives 50% to the right token?")
    print("  P(correct) = 0.5 for every token")
    print(f"  Loss = -log(0.5) = {-math.log(0.5):.4f}")
    print(f"  Perplexity = exp(0.693) = {math.exp(-math.log(0.5)):.4f}")
    print("  -> The model is 'choosing between' 2 tokens")

    # Example 3: Uniform over 100 tokens
    print("\n  Example 3: What if the model spreads probability over 100 tokens?")
    print("  P(correct) = 0.01 for every token")
    print(f"  Loss = -log(0.01) = {-math.log(0.01):.4f}")
    print(f"  Perplexity = exp(4.605) = {math.exp(-math.log(0.01)):.4f}")
    print("  -> The model is 'choosing between' 100 tokens")

    # Example 4: Real-world losses
    print("\n  Common loss values and their perplexity:")
    print(f"  {'Loss':>8} {'Perplexity':>12} {'Interpretation':<40}")
    print(f"  {'-'*8} {'-'*12} {'-'*40}")
    for loss_val in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
        ppl = math.exp(loss_val)
        if ppl < 5:
            interp = "Excellent — very confident"
        elif ppl < 15:
            interp = "Good — typical for strong LLMs"
        elif ppl < 50:
            interp = "Moderate — room for improvement"
        elif ppl < 150:
            interp = "Poor — significant uncertainty"
        else:
            interp = "Very poor — nearly random"
        print(f"  {loss_val:>8.1f} {ppl:>12.1f} {interp:<40}")


def demonstrate_bpc():
    """Show how bits-per-character works and why it's tokenizer-independent."""
    print("\n" + "=" * 70)
    print("  BITS-PER-CHARACTER (BPC) — Tokenizer-Independent Metric")
    print("=" * 70)

    print("""
  The problem with perplexity for cross-model comparison:

  Model A (BPE tokenizer, 50K vocab):
    "hello" -> ["hello"]  (1 token)
    If P("hello") = 0.001 -> loss = 6.9 -> PPL = 1000

  Model B (character tokenizer, 256 vocab):
    "hello" -> ["h","e","l","l","o"]  (5 tokens)
    If P(each) = 0.3 -> loss = 1.2 -> PPL = 3.3

  Model B looks MUCH better, but it's just predicting characters!

  BPC normalizes by characters, making comparison fair:
    Model A: BPC = 6.9 / ln(2) / 5 chars = 1.99 bits/char
    Model B: BPC = (5 * 1.2) / ln(2) / 5 chars = 1.73 bits/char

  Now the comparison is meaningful.

  English text entropy is roughly 1.0-1.5 BPC.
  A perfect model would achieve the true entropy of the text.
    """)


# ============================================================
# Main execution
# ============================================================
if __name__ == "__main__":
    print("=" * 70)
    print("  PERPLEXITY AND LOSS — Measuring Language Model Quality")
    print("=" * 70)

    # Part 1: Understand the math
    demonstrate_perplexity_basics()
    demonstrate_bpc()

    # Part 2: Compare models on different domains
    # Using two different-sized GPT-2 models for comparison
    print("\n" + "=" * 70)
    print("  REAL MODEL EVALUATION")
    print("=" * 70)

    # Start with a single model across domains
    print("\n--- Evaluating GPT-2 (124M) across domains ---")
    model, tokenizer = load_model_and_tokenizer("gpt2")

    results = {}
    for domain, text in TEXTS.items():
        print(f"  Computing perplexity on '{domain}'...")
        result = compute_perplexity(model, tokenizer, text)
        results[domain] = result

    print_results_table(results, "gpt2")

    # Show which tokens are hardest/easiest to predict
    for domain in ["wikipedia", "python_code", "poetry"]:
        if domain in results and results[domain].get("token_losses"):
            show_per_token_losses(results[domain]["token_losses"], domain, top_n=5)

    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # Part 3: Head-to-head comparison
    print("\n--- Head-to-head: GPT-2 (124M) vs GPT-2 Medium (355M) ---")
    all_results = compare_models(["gpt2", "gpt2-medium"], TEXTS)

    # Part 4: Summary and insights
    print("\n" + "=" * 70)
    print("  KEY INSIGHTS")
    print("=" * 70)
    print("""
  1. DOMAIN MATTERS: The same model has very different perplexity on
     different types of text. Repetitive text is easy, poetry is hard.

  2. BIGGER = BETTER (usually): GPT-2 Medium (355M) should have lower
     perplexity than GPT-2 Small (124M) on most domains.

  3. PER-TOKEN ANALYSIS: Some tokens are highly predictable (function
     words, closing brackets) while others are surprising (names,
     rare words, creative word choices).

  4. BPC FOR FAIR COMPARISON: When comparing models with different
     tokenizers, use bits-per-character instead of perplexity.

  5. LIMITATIONS: Low perplexity != good chatbot. A model can predict
     text well but still be unhelpful, unsafe, or factually wrong.
     Perplexity is necessary but not sufficient for model quality.
    """)
