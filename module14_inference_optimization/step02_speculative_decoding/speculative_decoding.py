"""
Speculative Decoding -- Multiple Tokens Per Forward Pass
=========================================================

This script demonstrates:
1. Standard autoregressive generation (baseline)
2. Speculative decoding with a draft model
3. Acceptance-rejection sampling
4. Measuring speedup and acceptance rates
5. Comparing performance on different text types

Speculative decoding uses a small fast model to propose tokens,
then verifies them with the large model in one forward pass.
The output is EXACTLY the same as the large model alone.
"""

import torch
import torch.nn.functional as F
import time
import math
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============================================================
# Configuration
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name()}")

# Speculation length (how many tokens the draft model proposes at once)
SPECULATION_LENGTH = 5


def load_models():
    """Load target (larger) and draft (smaller) models."""
    # Using GPT-2 medium as target and GPT-2 small as draft
    # In production, you'd use e.g., LLaMA-70B (target) + LLaMA-7B (draft)
    print("\nLoading target model (GPT-2 Medium, 355M)...")
    target_tokenizer = AutoTokenizer.from_pretrained("gpt2-medium")
    target_model = AutoModelForCausalLM.from_pretrained(
        "gpt2-medium",
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        device_map=DEVICE,
    )
    target_model.requires_grad_(False)

    print("Loading draft model (GPT-2 Small, 124M)...")
    draft_model = AutoModelForCausalLM.from_pretrained(
        "gpt2",
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        device_map=DEVICE,
    )
    draft_model.requires_grad_(False)

    if target_tokenizer.pad_token is None:
        target_tokenizer.pad_token = target_tokenizer.eos_token

    return target_model, draft_model, target_tokenizer


# ============================================================
# Standard Generation (baseline)
# ============================================================

def generate_standard(model, tokenizer, prompt: str, max_new_tokens: int = 50):
    """Standard autoregressive generation -- one token at a time."""
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(DEVICE)
    generated_ids = input_ids.clone()
    past_key_values = None

    start_time = time.time()
    tokens_generated = 0

    for _ in range(max_new_tokens):
        with torch.no_grad():
            if past_key_values is None:
                outputs = model(generated_ids, use_cache=True)
            else:
                outputs = model(
                    generated_ids[:, -1:],
                    past_key_values=past_key_values,
                    use_cache=True,
                )
            past_key_values = outputs.past_key_values

        # Greedy selection
        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        generated_ids = torch.cat([generated_ids, next_token], dim=-1)
        tokens_generated += 1

        if next_token.item() == tokenizer.eos_token_id:
            break

    total_time = time.time() - start_time
    text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

    return {
        "text": text,
        "tokens_generated": tokens_generated,
        "total_time": total_time,
        "tokens_per_second": tokens_generated / total_time if total_time > 0 else 0,
    }


# ============================================================
# Speculative Decoding
# ============================================================

def speculative_decode(
    target_model,
    draft_model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 50,
    speculation_length: int = 5,
):
    """
    Speculative decoding implementation.

    1. Draft model generates K candidate tokens
    2. Target model verifies all K tokens in one forward pass
    3. Accept matching tokens, reject at first mismatch
    4. Resample from target at rejection point

    This produces EXACTLY the same output as greedy decoding
    with the target model alone (for greedy/argmax sampling).
    """
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(DEVICE)
    generated_ids = input_ids.clone()

    start_time = time.time()
    tokens_generated = 0
    total_draft_tokens = 0
    total_accepted_tokens = 0
    acceptance_history = []

    # Track timing
    draft_time = 0
    verify_time = 0

    while tokens_generated < max_new_tokens:
        # ----- Step 1: Draft Phase -----
        # Use the small model to generate K candidate tokens
        draft_start = time.time()
        draft_ids = generated_ids.clone()
        draft_logits_list = []
        draft_past_kv = None

        for k in range(speculation_length):
            with torch.no_grad():
                if draft_past_kv is None:
                    draft_out = draft_model(draft_ids, use_cache=True)
                else:
                    draft_out = draft_model(
                        draft_ids[:, -1:],
                        past_key_values=draft_past_kv,
                        use_cache=True,
                    )
                draft_past_kv = draft_out.past_key_values

            draft_logits_list.append(draft_out.logits[:, -1, :])
            next_draft_token = torch.argmax(draft_out.logits[:, -1, :], dim=-1, keepdim=True)
            draft_ids = torch.cat([draft_ids, next_draft_token], dim=-1)

        # The K candidate tokens
        candidate_tokens = draft_ids[:, generated_ids.shape[1]:]  # [1, K]
        draft_time += time.time() - draft_start
        total_draft_tokens += speculation_length

        # ----- Step 2: Verify Phase -----
        # Run target model on the full sequence (original + candidates)
        # in ONE forward pass
        verify_start = time.time()
        verify_input = torch.cat([generated_ids, candidate_tokens], dim=-1)

        with torch.no_grad():
            target_out = target_model(verify_input, use_cache=False)

        # Get target model's preferred token at each candidate position
        # target_out.logits shape: [1, total_len, vocab_size]
        # We need logits at positions corresponding to each candidate
        start_pos = generated_ids.shape[1] - 1  # Position before first candidate
        verify_time += time.time() - verify_start

        # ----- Step 3: Accept/Reject Phase -----
        # Compare target's top token with draft's token at each position
        accepted = 0
        for k in range(speculation_length):
            target_logits_at_k = target_out.logits[:, start_pos + k, :]
            target_token = torch.argmax(target_logits_at_k, dim=-1)
            draft_token = candidate_tokens[:, k]

            if target_token.item() == draft_token.item():
                # Match! Accept this token
                accepted += 1
            else:
                # Mismatch! Use target's token instead and stop
                generated_ids = torch.cat(
                    [generated_ids, candidate_tokens[:, :k], target_token.unsqueeze(0)],
                    dim=-1,
                )
                tokens_generated += k + 1
                total_accepted_tokens += k
                acceptance_history.append(k)
                break
        else:
            # All K tokens accepted! Also get the next token from target
            bonus_logits = target_out.logits[:, start_pos + speculation_length, :]
            bonus_token = torch.argmax(bonus_logits, dim=-1, keepdim=True)
            generated_ids = torch.cat(
                [generated_ids, candidate_tokens, bonus_token],
                dim=-1,
            )
            tokens_generated += speculation_length + 1
            total_accepted_tokens += speculation_length
            acceptance_history.append(speculation_length)

        if generated_ids[0, -1].item() == tokenizer.eos_token_id:
            break

    total_time = time.time() - start_time
    text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

    acceptance_rate = total_accepted_tokens / total_draft_tokens if total_draft_tokens > 0 else 0

    return {
        "text": text,
        "tokens_generated": tokens_generated,
        "total_time": total_time,
        "tokens_per_second": tokens_generated / total_time if total_time > 0 else 0,
        "acceptance_rate": acceptance_rate,
        "total_draft_tokens": total_draft_tokens,
        "total_accepted_tokens": total_accepted_tokens,
        "acceptance_history": acceptance_history,
        "draft_time": draft_time,
        "verify_time": verify_time,
    }


def explain_speculative_decoding():
    """Print educational explanation of speculative decoding."""
    print("=" * 65)
    print("  SPECULATIVE DECODING -- How It Works")
    print("=" * 65)
    print("""
  The Problem:
    Large model generation is slow because each token requires
    loading ALL model weights from GPU memory. The GPU does
    very little computation relative to the memory it reads.

  The Insight:
    A small model can generate tokens very quickly.
    The large model can VERIFY multiple tokens in one forward pass
    (nearly the same cost as generating one token).

  The Algorithm:
    1. DRAFT:  Small model generates K candidate tokens [t1..tK]
    2. VERIFY: Large model processes all K tokens at once
    3. ACCEPT: Keep tokens where large model agrees with draft
    4. REJECT: At first disagreement, use large model's token

  Example (K=5):
    Draft model:  [the, cat, sat, on, the]    <- 5 cheap tokens
    Large model:  [the, cat, sat, in, a]      <- verified in 1 pass
    Match?:       [ Y ,  Y ,  Y ,  N , -]
    Accept:       [the, cat, sat]             <- 3 tokens accepted
    + Resample:   [in]                        <- from large model
    Result:       4 tokens from 1 large model forward pass!

  Key Property:
    Output is IDENTICAL to the large model alone.
    Speculative decoding is LOSSLESS -- it only changes speed,
    not quality. The acceptance-rejection sampling guarantees
    the same output distribution.
    """)


def demonstrate_acceptance_rate():
    """Show how acceptance rate varies by text type."""
    print("\n" + "=" * 65)
    print("  ACCEPTANCE RATE BY TEXT TYPE")
    print("=" * 65)
    print("""
  Text Type          | Typical Acceptance | Why
  -------------------|-------------------|-------------------------
  Code completion    | 75-85%            | Highly structured syntax
  Template/form fill | 80-90%            | Very predictable
  Translation        | 70-80%            | Structured patterns
  Wikipedia/factual  | 60-75%            | Moderate predictability
  General chat       | 55-70%            | More variation
  Creative writing   | 40-60%            | Least predictable
  Poetry             | 30-50%            | Very creative choices

  Higher acceptance = more tokens per forward pass = faster generation

  The acceptance rate depends on how well the draft model
  approximates the target model's distribution for the given text.
    """)


def calculate_theoretical_speedup(acceptance_rate: float, k: int, cost_ratio: float):
    """Calculate theoretical speedup from speculative decoding."""
    if acceptance_rate >= 1.0:
        expected_tokens = k + 1
    else:
        expected_tokens = (1 - acceptance_rate ** (k + 1)) / (1 - acceptance_rate)
    speedup = expected_tokens / (1 + k * cost_ratio)
    return expected_tokens, speedup


# ============================================================
# Main execution
# ============================================================
if __name__ == "__main__":
    # Educational overview
    explain_speculative_decoding()
    demonstrate_acceptance_rate()

    # Theoretical analysis
    print("\n" + "=" * 65)
    print("  THEORETICAL SPEEDUP ANALYSIS")
    print("=" * 65)
    print(f"\n  {'Accept Rate':>12} {'K':>4} {'Cost Ratio':>12} {'E[tokens]':>10} {'Speedup':>10}")
    print(f"  {'-'*12} {'-'*4} {'-'*12} {'-'*10} {'-'*10}")

    for alpha in [0.5, 0.6, 0.7, 0.8, 0.9]:
        for k in [3, 5, 8]:
            et, sp = calculate_theoretical_speedup(alpha, k, 0.1)
            print(f"  {alpha:>12.1%} {k:>4} {0.1:>12.2f} {et:>10.2f} {sp:>9.2f}x")

    # Real comparison
    print("\n" + "=" * 65)
    print("  REAL COMPARISON: Standard vs Speculative Decoding")
    print("=" * 65)

    target_model, draft_model, tokenizer = load_models()

    test_prompts = [
        ("Code-like", "def fibonacci(n):\n    \"\"\"Calculate the nth Fibonacci number.\"\"\""),
        ("Factual", "The theory of general relativity, published by Albert Einstein in"),
        ("Creative", "Once upon a midnight dreary, as I pondered weak and weary, over many"),
    ]

    for prompt_type, prompt in test_prompts:
        print(f"\n  --- {prompt_type} Text ---")
        print(f"  Prompt: '{prompt[:50]}...'")

        # Standard generation
        std_result = generate_standard(target_model, tokenizer, prompt, max_new_tokens=40)
        print(f"\n  Standard:    {std_result['tokens_per_second']:.1f} tok/s | "
              f"{std_result['total_time']:.3f}s | {std_result['tokens_generated']} tokens")

        # Speculative decoding
        spec_result = speculative_decode(
            target_model, draft_model, tokenizer, prompt,
            max_new_tokens=40, speculation_length=SPECULATION_LENGTH,
        )
        print(f"  Speculative: {spec_result['tokens_per_second']:.1f} tok/s | "
              f"{spec_result['total_time']:.3f}s | {spec_result['tokens_generated']} tokens")
        print(f"  Acceptance rate: {spec_result['acceptance_rate']:.1%}")
        print(f"  Draft tokens: {spec_result['total_draft_tokens']}, "
              f"Accepted: {spec_result['total_accepted_tokens']}")

        if std_result['total_time'] > 0:
            speedup = std_result['total_time'] / spec_result['total_time']
            print(f"  Speedup: {speedup:.2f}x")

        # Show acceptance pattern
        if spec_result['acceptance_history']:
            hist = spec_result['acceptance_history']
            avg_accepted = sum(hist) / len(hist) if hist else 0
            print(f"  Acceptance per round: {hist[:10]}")
            print(f"  Avg tokens accepted per round: {avg_accepted:.1f}")

    # Clean up
    del target_model, draft_model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # Summary
    print("\n" + "=" * 65)
    print("  KEY INSIGHTS")
    print("=" * 65)
    print("""
  1. Speculative decoding uses a small draft model to propose tokens
  2. The large target model verifies K tokens in ONE forward pass
  3. Output is IDENTICAL to the target model alone (lossless)
  4. Speedup depends on acceptance rate (how often draft matches target)
  5. Structured text (code, templates) gets highest acceptance rates
  6. Creative text gets lower acceptance rates (less predictable)
  7. Optimal K depends on acceptance rate and cost ratio
  8. HuggingFace supports this via `assistant_model` parameter
  9. This is now standard in production LLM serving systems
    """)
