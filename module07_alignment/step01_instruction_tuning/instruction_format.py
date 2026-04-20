"""
Instruction Tuning Format Demo
================================
Shows before/after of instruction tuning, formats datasets in different
instruction templates, and demonstrates how training data is prepared.

This script is educational -- it shows the CONCEPTS of instruction tuning
without requiring a full fine-tuning run.
"""

import json
from typing import Optional

# ============================================================================
# Part 1: The Base Model Problem -- Before vs After Instruction Tuning
# ============================================================================

def show_base_vs_tuned():
    """
    Demonstrate what a base model does vs an instruction-tuned model.
    These are illustrative examples -- we show the TYPICAL behavior.
    """
    print("=" * 70)
    print("PART 1: BASE MODEL vs INSTRUCTION-TUNED MODEL")
    print("=" * 70)

    examples = [
        {
            "user_input": "What is the capital of France?",
            "base_model_output": (
                "What is the capital of Germany?\n"
                "What is the capital of Spain?\n"
                "What is the capital of Italy?\n"
                "These are common geography quiz questions..."
            ),
            "tuned_model_output": (
                "The capital of France is Paris. It is located in "
                "the north-central part of the country along the Seine River."
            ),
        },
        {
            "user_input": "Summarize the following: Machine learning is a subset of AI...",
            "base_model_output": (
                "that focuses on building systems that learn from data. "
                "Deep learning is a subset of machine learning that uses "
                "neural networks with many layers. Natural language processing..."
            ),
            "tuned_model_output": (
                "Machine learning is a branch of artificial intelligence "
                "that enables systems to learn and improve from data "
                "without being explicitly programmed."
            ),
        },
        {
            "user_input": "Write a Python function to reverse a string.",
            "base_model_output": (
                "\n\nWrite a Python function to check if a string is a palindrome.\n"
                "\nWrite a Python function to count vowels in a string.\n"
                "\nThese exercises help practice string manipulation..."
            ),
            "tuned_model_output": (
                "```python\ndef reverse_string(s):\n"
                "    return s[::-1]\n```\n\n"
                "This function uses Python's slice notation with step -1 "
                "to reverse the string efficiently."
            ),
        },
    ]

    for i, ex in enumerate(examples, 1):
        print(f"\n--- Example {i} ---")
        print(f"USER INPUT: {ex['user_input']}")
        print(f"\nBASE MODEL (completes text, doesn't answer):")
        print(f"  {ex['base_model_output']}")
        print(f"\nINSTRUCTION-TUNED MODEL (follows instruction):")
        print(f"  {ex['tuned_model_output']}")
        print()

    print("KEY INSIGHT: The base model treats input as a document to continue.")
    print("The tuned model treats input as an instruction to follow.")
    print("Same knowledge, different INTERFACE.\n")


# ============================================================================
# Part 2: Instruction Format Templates
# ============================================================================

def format_alpaca(instruction: str, input_text: Optional[str] = None,
                  response: Optional[str] = None) -> str:
    """
    Format in Alpaca template (Stanford Alpaca, 2023).

    This is one of the most common instruction formats. It has:
    - A preamble explaining what the model should do
    - ### Instruction: the task description
    - ### Input: (optional) additional context
    - ### Response: where the model's answer goes
    """
    if input_text:
        prompt = (
            "Below is an instruction that describes a task, paired with further "
            "input that provides additional context. Write a response that "
            "appropriately completes the request.\n\n"
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{input_text}\n\n"
            "### Response:\n"
        )
    else:
        prompt = (
            "Below is an instruction that describes a task. Write a response "
            "that appropriately completes the request.\n\n"
            f"### Instruction:\n{instruction}\n\n"
            "### Response:\n"
        )

    if response:
        prompt += response

    return prompt


def format_chatml(system: str, user: str, assistant: Optional[str] = None) -> str:
    """
    Format in ChatML template (OpenAI format, used by many models).

    Special tokens:
    - <|im_start|> marks the beginning of a message
    - <|im_end|> marks the end of a message
    - Role can be: system, user, or assistant
    """
    text = f"<|im_start|>system\n{system}<|im_end|>\n"
    text += f"<|im_start|>user\n{user}<|im_end|>\n"
    text += "<|im_start|>assistant\n"

    if assistant:
        text += f"{assistant}<|im_end|>\n"

    return text


def format_llama2_chat(system: str, user: str,
                        assistant: Optional[str] = None) -> str:
    """
    Format in Llama 2 Chat template (Meta, 2023).

    Special tokens:
    - [INST] and [/INST] wrap user messages
    - <<SYS>> and <</SYS>> wrap system prompts
    - <s> and </s> are BOS/EOS tokens
    """
    text = f"<s>[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{user} [/INST] "

    if assistant:
        text += f"{assistant} </s>"

    return text


def format_llama3_chat(system: str, user: str,
                        assistant: Optional[str] = None) -> str:
    """
    Format in Llama 3 Chat template (Meta, 2024).

    Uses header_id tokens to mark roles. Cleaner than Llama 2 format.
    """
    text = (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n\n"
        f"{system}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )

    if assistant:
        text += f"{assistant}<|eot_id|>"

    return text


def format_gemma_chat(user: str, assistant: Optional[str] = None) -> str:
    """
    Format in Gemma template (Google, 2024).

    Gemma uses <start_of_turn> and <end_of_turn> tokens.
    Note: Gemma doesn't have a system role in its default template.
    """
    text = f"<start_of_turn>user\n{user}<end_of_turn>\n"
    text += "<start_of_turn>model\n"

    if assistant:
        text += f"{assistant}<end_of_turn>\n"

    return text


def show_templates():
    """Show the same instruction formatted in different templates."""
    print("=" * 70)
    print("PART 2: INSTRUCTION FORMAT TEMPLATES")
    print("=" * 70)

    instruction = "Explain what photosynthesis is in simple terms."
    response = "Photosynthesis is how plants make food using sunlight, water, and carbon dioxide."
    system = "You are a helpful assistant."

    # Alpaca format (no system prompt, uses instruction/response)
    print("\n--- ALPACA FORMAT ---")
    alpaca = format_alpaca(instruction, response=response)
    print(alpaca)

    # ChatML format
    print("\n--- CHATML FORMAT ---")
    chatml = format_chatml(system, instruction, response)
    print(chatml)

    # Llama 2 format
    print("\n--- LLAMA 2 CHAT FORMAT ---")
    llama2 = format_llama2_chat(system, instruction, response)
    print(llama2)

    # Llama 3 format
    print("\n--- LLAMA 3 CHAT FORMAT ---")
    llama3 = format_llama3_chat(system, instruction, response)
    print(llama3)

    # Gemma format
    print("\n--- GEMMA FORMAT ---")
    gemma = format_gemma_chat(instruction, response)
    print(gemma)

    # With input (Alpaca)
    print("\n--- ALPACA FORMAT WITH INPUT ---")
    alpaca_input = format_alpaca(
        "Classify the sentiment of this review.",
        input_text="The food was amazing and the service was excellent!",
        response="Positive"
    )
    print(alpaca_input)


# ============================================================================
# Part 3: Sample Instruction Dataset
# ============================================================================

# A small illustrative instruction dataset (similar to what you'd find in Alpaca)
SAMPLE_DATASET = [
    {
        "instruction": "What is the boiling point of water?",
        "input": "",
        "output": "The boiling point of water is 100 degrees Celsius (212 degrees Fahrenheit) at standard atmospheric pressure (1 atm)."
    },
    {
        "instruction": "Translate the following English text to French.",
        "input": "Hello, how are you?",
        "output": "Bonjour, comment allez-vous?"
    },
    {
        "instruction": "Write a haiku about programming.",
        "input": "",
        "output": "Bugs in the midnight\nStack overflow guides my way\nCode compiles at dawn"
    },
    {
        "instruction": "Classify the sentiment of the following review.",
        "input": "The product arrived broken and customer service was unhelpful. Very disappointed.",
        "output": "Negative. The review expresses dissatisfaction with both the product condition and customer service."
    },
    {
        "instruction": "Explain the difference between a list and a tuple in Python.",
        "input": "",
        "output": "Lists are mutable (can be modified after creation) and use square brackets []. Tuples are immutable (cannot be changed) and use parentheses (). Tuples are slightly faster and can be used as dictionary keys."
    },
    {
        "instruction": "Summarize the key points of the following text.",
        "input": "Machine learning is a method of data analysis that automates analytical model building. It is a branch of artificial intelligence based on the idea that systems can learn from data, identify patterns and make decisions with minimal human intervention.",
        "output": "Machine learning automates data analysis by enabling systems to learn from data and identify patterns independently, as a branch of AI that minimizes the need for human intervention."
    },
    {
        "instruction": "What are three benefits of regular exercise?",
        "input": "",
        "output": "1. Improved cardiovascular health and reduced risk of heart disease.\n2. Better mental health through reduced stress, anxiety, and depression.\n3. Stronger muscles and bones, helping prevent osteoporosis and injury."
    },
    {
        "instruction": "Fix the grammar in the following sentence.",
        "input": "Me and him goes to the store yesterday.",
        "output": "He and I went to the store yesterday."
    },
]


def show_dataset_preparation():
    """Show how instruction datasets are prepared for training."""
    print("\n" + "=" * 70)
    print("PART 3: DATASET PREPARATION")
    print("=" * 70)

    print(f"\nSample dataset has {len(SAMPLE_DATASET)} examples.")
    print("\nRaw data format (JSON):")
    print(json.dumps(SAMPLE_DATASET[0], indent=2))

    # Format each example in Alpaca template
    print("\n--- Formatted Training Examples (Alpaca Template) ---")
    for i, example in enumerate(SAMPLE_DATASET[:3]):
        input_text = example["input"] if example["input"] else None
        formatted = format_alpaca(
            example["instruction"],
            input_text=input_text,
            response=example["output"]
        )
        print(f"\n[Example {i+1}]")
        print(formatted)
        print("-" * 40)

    # Show task diversity
    print("\n--- Task Type Diversity ---")
    task_types = [
        ("What is the boiling point...", "Factual QA"),
        ("Translate the following...", "Translation"),
        ("Write a haiku...", "Creative Writing"),
        ("Classify the sentiment...", "Classification"),
        ("Explain the difference...", "Explanation"),
        ("Summarize the key points...", "Summarization"),
        ("What are three benefits...", "List Generation"),
        ("Fix the grammar...", "Text Editing"),
    ]

    print(f"{'Instruction (truncated)':<35} {'Task Type':<20}")
    print("-" * 55)
    for instr, task_type in task_types:
        print(f"{instr:<35} {task_type:<20}")

    print("\nDiversity is key! Models that see many task types generalize better.")


# ============================================================================
# Part 4: Loss Masking -- Only Train on Response Tokens
# ============================================================================

def show_loss_masking():
    """
    Demonstrate how instruction tuning masks the loss.

    During training, we only compute loss on RESPONSE tokens.
    The instruction tokens are context -- we don't penalize the model
    for them because they're given, not generated.
    """
    print("\n" + "=" * 70)
    print("PART 4: LOSS MASKING (Train Only on Response Tokens)")
    print("=" * 70)

    # Simulate tokenization of an Alpaca example
    instruction_part = "### Instruction:\nWhat is photosynthesis?\n\n### Response:\n"
    response_part = "Photosynthesis is how plants convert sunlight into energy."

    full_text = instruction_part + response_part

    # Simple word-level "tokenization" for illustration
    instruction_tokens = instruction_part.split()
    response_tokens = response_part.split()
    all_tokens = instruction_tokens + response_tokens

    print("\nFull training example (tokenized as words for illustration):")
    print()

    # Show tokens with loss mask
    print(f"{'Token':<20} {'Loss Mask':<12} {'Explanation'}")
    print("-" * 60)

    for i, token in enumerate(all_tokens):
        if i < len(instruction_tokens):
            mask = "IGNORE"
            explanation = "Instruction (given)"
        else:
            mask = "COMPUTE"
            explanation = "Response (model must learn)"

        display_token = token[:18]
        print(f"{display_token:<20} {mask:<12} {explanation}")

    print(f"\nTotal tokens: {len(all_tokens)}")
    print(f"Instruction tokens (masked): {len(instruction_tokens)}")
    print(f"Response tokens (trained on): {len(response_tokens)}")
    print(f"Training efficiency: {len(response_tokens)/len(all_tokens)*100:.1f}% of tokens contribute to loss")

    print("\nWhy mask instruction tokens?")
    print("- The model doesn't need to GENERATE instructions, only FOLLOW them")
    print("- Including instruction tokens in loss can confuse the model")
    print("- It would 'waste' gradient updates on predicting known text")


# ============================================================================
# Part 5: Multi-turn Instruction Format
# ============================================================================

def show_multiturn():
    """Show how multi-turn conversations are formatted for training."""
    print("\n" + "=" * 70)
    print("PART 5: MULTI-TURN CONVERSATION FORMAT")
    print("=" * 70)

    conversation = [
        {"role": "system", "content": "You are a helpful math tutor."},
        {"role": "user", "content": "What is a derivative?"},
        {"role": "assistant", "content": "A derivative measures the rate of change of a function. Think of it as the slope at any point on a curve."},
        {"role": "user", "content": "Can you give me an example?"},
        {"role": "assistant", "content": "Sure! If f(x) = x^2, the derivative f'(x) = 2x. At x=3, the slope is 6, meaning the function is increasing at rate 6."},
    ]

    print("\nConversation (structured):")
    for msg in conversation:
        print(f"  [{msg['role'].upper()}]: {msg['content']}")

    # Format in ChatML
    print("\nFormatted in ChatML:")
    chatml_text = ""
    for msg in conversation:
        chatml_text += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
    print(chatml_text)

    # Show loss masking for multi-turn
    print("Loss masking for multi-turn:")
    print("  system message  -> IGNORE (context)")
    print("  user turn 1     -> IGNORE (context)")
    print("  assistant turn 1 -> COMPUTE LOSS (model must learn this)")
    print("  user turn 2     -> IGNORE (context)")
    print("  assistant turn 2 -> COMPUTE LOSS (model must learn this)")
    print()
    print("Only assistant responses contribute to the training loss.")
    print("The model learns to generate helpful responses given conversation history.")


# ============================================================================
# Part 6: Comparing Instruction Quality
# ============================================================================

def show_quality_comparison():
    """Show how data quality affects instruction tuning."""
    print("\n" + "=" * 70)
    print("PART 6: INSTRUCTION DATA QUALITY MATTERS")
    print("=" * 70)

    print("\n--- Low Quality Instruction Data ---")
    low_quality = [
        {
            "instruction": "Tell me about dogs",
            "response": "Dogs are animals."  # Too short, uninformative
        },
        {
            "instruction": "What is 2+2?",
            "response": "The answer is 4. Dogs are great pets and I love pizza."  # Off-topic
        },
        {
            "instruction": "explain quantum physics",
            "response": "its like really small stuff that does weird things"  # Lazy, no grammar
        },
    ]

    for ex in low_quality:
        print(f"  Q: {ex['instruction']}")
        print(f"  A: {ex['response']}")
        print(f"  Problem: ", end="")
        if len(ex['response']) < 20:
            print("Too short and uninformative")
        elif "pizza" in ex['response']:
            print("Goes off-topic")
        else:
            print("Low effort, poor grammar")
        print()

    print("--- High Quality Instruction Data ---")
    high_quality = [
        {
            "instruction": "Explain what dogs are and why they make popular pets.",
            "response": (
                "Dogs (Canis lupus familiaris) are domesticated mammals that have "
                "been companions to humans for over 15,000 years. They make popular "
                "pets because they are social, loyal, and trainable. Dogs come in "
                "over 300 breeds ranging from tiny Chihuahuas to large Great Danes."
            ),
        },
        {
            "instruction": "What is 2+2? Explain your reasoning.",
            "response": (
                "2 + 2 = 4. This is basic arithmetic addition: when you combine "
                "a group of 2 items with another group of 2 items, you get a total "
                "of 4 items."
            ),
        },
        {
            "instruction": "Explain quantum physics in simple terms.",
            "response": (
                "Quantum physics studies the behavior of matter and energy at the "
                "smallest scales (atoms and subatomic particles). At this scale, "
                "particles behave very differently from everyday objects: they can "
                "exist in multiple states simultaneously (superposition), and "
                "measuring them changes their behavior (observer effect). This "
                "isn't just theory -- it's the foundation of technologies like "
                "lasers, transistors, and MRI machines."
            ),
        },
    ]

    for ex in high_quality:
        print(f"  Q: {ex['instruction']}")
        print(f"  A: {ex['response'][:100]}...")
        print()

    print("The LIMA paper showed: 1,000 high-quality examples can beat")
    print("52,000 mediocre examples. Quality > Quantity.\n")

    # Statistics comparison
    print("--- Dataset Comparison ---")
    print(f"{'Metric':<30} {'Low Quality':<15} {'High Quality':<15}")
    print("-" * 60)
    low_avg = sum(len(e['response']) for e in low_quality) / len(low_quality)
    high_avg = sum(len(e['response']) for e in high_quality) / len(high_quality)
    print(f"{'Avg response length (chars)':<30} {low_avg:<15.0f} {high_avg:<15.0f}")
    print(f"{'Stays on topic':<30} {'2/3':<15} {'3/3':<15}")
    print(f"{'Grammatically correct':<30} {'2/3':<15} {'3/3':<15}")
    print(f"{'Informative':<30} {'0/3':<15} {'3/3':<15}")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("INSTRUCTION TUNING FORMAT DEMO")
    print("=" * 70)
    print("This script shows how instruction tuning transforms base models")
    print("into instruction-following assistants.\n")

    show_base_vs_tuned()
    show_templates()
    show_dataset_preparation()
    show_loss_masking()
    show_multiturn()
    show_quality_comparison()

    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
1. Base models complete text. Instruction-tuned models follow instructions.
2. The format template (Alpaca, ChatML, Llama) tells the model where the
   instruction ends and the response begins.
3. During training, only RESPONSE tokens contribute to the loss.
4. Data quality matters more than quantity (LIMA: 1K > 52K).
5. Multi-turn conversations stack user/assistant turns in the same template.
6. Using the WRONG template at inference = garbled output.
""")
