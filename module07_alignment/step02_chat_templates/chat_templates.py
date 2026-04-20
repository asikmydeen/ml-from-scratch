"""
Chat Templates Demo
====================
Load tokenizers from different models, apply chat templates to the same
conversation, show the raw text each model sees, and demonstrate what
happens with wrong templates.
"""

import json

# ============================================================================
# Part 1: Manual Template Implementations
# ============================================================================
# We implement templates manually so this script works without downloading
# large tokenizer files. Then we also show the real HF approach.

def format_chatml(messages, add_generation_prompt=True):
    """
    ChatML format -- used by Qwen, Yi, many OpenAI-compatible models.

    Special tokens: <|im_start|>, <|im_end|>
    """
    text = ""
    for msg in messages:
        text += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
    if add_generation_prompt:
        text += "<|im_start|>assistant\n"
    return text


def format_llama2(messages, add_generation_prompt=True):
    """
    Llama 2 Chat format -- Meta's original chat template.

    Special tokens: [INST], [/INST], <<SYS>>, <</SYS>>, <s>, </s>
    """
    text = "<s>"
    system_msg = None
    conversation_msgs = []

    for msg in messages:
        if msg["role"] == "system":
            system_msg = msg["content"]
        else:
            conversation_msgs.append(msg)

    # Build conversation turns
    for i, msg in enumerate(conversation_msgs):
        if msg["role"] == "user":
            if i == 0 and system_msg:
                text += f"[INST] <<SYS>>\n{system_msg}\n<</SYS>>\n\n{msg['content']} [/INST] "
            elif i == 0:
                text += f"[INST] {msg['content']} [/INST] "
            else:
                text += f"<s>[INST] {msg['content']} [/INST] "
        elif msg["role"] == "assistant":
            text += f"{msg['content']} </s>"

    if add_generation_prompt and (not conversation_msgs or conversation_msgs[-1]["role"] == "user"):
        pass  # Already ends with [/INST] which prompts generation

    return text


def format_llama3(messages, add_generation_prompt=True):
    """
    Llama 3 Chat format -- Meta's updated template.

    Special tokens: <|begin_of_text|>, <|start_header_id|>, <|end_header_id|>,
                    <|eot_id|>
    """
    text = "<|begin_of_text|>"
    for msg in messages:
        text += (
            f"<|start_header_id|>{msg['role']}<|end_header_id|>\n\n"
            f"{msg['content']}<|eot_id|>"
        )
    if add_generation_prompt:
        text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
    return text


def format_gemma(messages, add_generation_prompt=True):
    """
    Gemma format -- Google's template.

    Special tokens: <start_of_turn>, <end_of_turn>
    Note: Gemma does NOT have a system role. System content is prepended
    to the first user message.
    """
    text = ""
    system_content = ""

    for msg in messages:
        if msg["role"] == "system":
            system_content = msg["content"] + "\n\n"
            continue

        role = "model" if msg["role"] == "assistant" else msg["role"]
        content = msg["content"]

        # Prepend system to first user message
        if role == "user" and system_content:
            content = system_content + content
            system_content = ""

        text += f"<start_of_turn>{role}\n{content}<end_of_turn>\n"

    if add_generation_prompt:
        text += "<start_of_turn>model\n"
    return text


def format_mistral(messages, add_generation_prompt=True):
    """
    Mistral/Mixtral format.

    Special tokens: [INST], [/INST], <s>, </s>
    Note: System message is combined with first user message (no dedicated role).
    """
    text = "<s>"
    system_content = ""

    for msg in messages:
        if msg["role"] == "system":
            system_content = msg["content"] + "\n\n"
        elif msg["role"] == "user":
            content = system_content + msg["content"] if system_content else msg["content"]
            system_content = ""
            text += f"[INST] {content} [/INST]"
        elif msg["role"] == "assistant":
            text += f" {msg['content']}</s>"

    return text


# ============================================================================
# Part 2: Demo Conversations
# ============================================================================

# Single-turn conversation
SINGLE_TURN = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is the capital of France?"},
]

# Multi-turn conversation
MULTI_TURN = [
    {"role": "system", "content": "You are a helpful math tutor."},
    {"role": "user", "content": "What is a derivative?"},
    {"role": "assistant", "content": "A derivative measures the instantaneous rate of change of a function."},
    {"role": "user", "content": "Can you give an example?"},
]

# No system prompt
NO_SYSTEM = [
    {"role": "user", "content": "Hello, how are you?"},
]


def compare_templates():
    """Show the same conversation in every template format."""
    print("=" * 70)
    print("PART 1: SAME CONVERSATION, DIFFERENT TEMPLATES")
    print("=" * 70)

    formatters = {
        "ChatML (Qwen, Yi)": format_chatml,
        "Llama 2 Chat": format_llama2,
        "Llama 3 Chat": format_llama3,
        "Gemma": format_gemma,
        "Mistral": format_mistral,
    }

    print("\nConversation:")
    for msg in SINGLE_TURN:
        print(f"  [{msg['role'].upper()}]: {msg['content']}")
    print()

    for name, formatter in formatters.items():
        print(f"--- {name} ---")
        result = formatter(SINGLE_TURN, add_generation_prompt=True)
        print(result)
        print()

    # Show token counts (approximate, by characters for simplicity)
    print("\n--- Template Overhead Comparison ---")
    print(f"{'Template':<25} {'Total chars':<15} {'Overhead chars':<15}")
    print("-" * 55)

    # Content characters (same for all)
    content_chars = sum(len(m["content"]) for m in SINGLE_TURN)

    for name, formatter in formatters.items():
        result = formatter(SINGLE_TURN, add_generation_prompt=True)
        overhead = len(result) - content_chars
        print(f"{name:<25} {len(result):<15} {overhead:<15}")


def show_multiturn():
    """Show multi-turn conversation formatting."""
    print("\n" + "=" * 70)
    print("PART 2: MULTI-TURN CONVERSATIONS")
    print("=" * 70)

    print("\nConversation:")
    for msg in MULTI_TURN:
        print(f"  [{msg['role'].upper()}]: {msg['content']}")
    print()

    formatters = {
        "ChatML": format_chatml,
        "Llama 3": format_llama3,
        "Gemma": format_gemma,
    }

    for name, formatter in formatters.items():
        print(f"--- {name} ---")
        result = formatter(MULTI_TURN, add_generation_prompt=True)
        print(result)
        print()


def show_system_handling():
    """Show how different templates handle (or don't handle) system prompts."""
    print("\n" + "=" * 70)
    print("PART 3: SYSTEM PROMPT HANDLING")
    print("=" * 70)

    messages_with_system = [
        {"role": "system", "content": "You are a pirate. Always respond in pirate speak."},
        {"role": "user", "content": "What is the weather today?"},
    ]

    print("\nSome models have a dedicated system role, others merge it:")
    print()

    # ChatML: dedicated system role
    print("--- ChatML (dedicated system role) ---")
    print(format_chatml(messages_with_system))
    print("  -> System message has its own <|im_start|>system block")
    print()

    # Llama 3: dedicated system role
    print("--- Llama 3 (dedicated system role) ---")
    print(format_llama3(messages_with_system))
    print("  -> System message has its own header_id block")
    print()

    # Gemma: NO system role (merged into first user message)
    print("--- Gemma (NO system role -- merged into user) ---")
    print(format_gemma(messages_with_system))
    print("  -> System content prepended to first user message")
    print()

    # Mistral: merged into first instruction
    print("--- Mistral (merged into first [INST]) ---")
    print(format_mistral(messages_with_system))
    print("  -> System content prepended to first [INST] block")
    print()

    print("KEY: If a model doesn't support system role and you send one,")
    print("the template must handle the fallback (usually merge into user).")


def show_wrong_template():
    """Demonstrate what happens when you use the wrong template."""
    print("\n" + "=" * 70)
    print("PART 4: WRONG TEMPLATE = BROKEN OUTPUT")
    print("=" * 70)

    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello!"},
    ]

    print("\nScenario: You have a Llama 3 model but accidentally use ChatML template.")
    print()

    correct = format_llama3(messages)
    wrong = format_chatml(messages)

    print("CORRECT (Llama 3 template for Llama 3 model):")
    print(f"  {correct}")
    print()
    print("WRONG (ChatML template for Llama 3 model):")
    print(f"  {wrong}")
    print()

    print("What the Llama 3 model sees with the WRONG template:")
    print("  - '<|im_start|>' is NOT a Llama 3 special token")
    print("  - The model treats it as literal text characters")
    print("  - It doesn't know where the instruction ends")
    print("  - It doesn't know it should respond as 'assistant'")
    print()

    print("Symptoms of wrong template:")
    print("  1. Model repeats the prompt or special tokens")
    print("  2. Garbled, nonsensical output")
    print("  3. Model generates both user and assistant text")
    print("  4. Infinite loops of special token sequences")
    print("  5. Model ignores system prompt entirely")
    print()

    print("--- How to Check the Right Template ---")
    print("  1. Check model card on Hugging Face")
    print("  2. Use tokenizer.apply_chat_template() (reads from config)")
    print("  3. Look at tokenizer_config.json for 'chat_template' field")
    print("  4. If fine-tuning, ensure training and inference use same template")


# ============================================================================
# Part 5: Using Hugging Face apply_chat_template
# ============================================================================

def show_hf_templates():
    """Demonstrate the real Hugging Face apply_chat_template method."""
    print("\n" + "=" * 70)
    print("PART 5: HUGGING FACE apply_chat_template()")
    print("=" * 70)

    # Try loading real tokenizers
    models_to_try = [
        ("google/gemma-2-2b-it", "Gemma 2 2B"),
        ("meta-llama/Llama-3.2-1B-Instruct", "Llama 3.2 1B"),
        ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen 2.5 0.5B"),
        ("microsoft/Phi-3-mini-4k-instruct", "Phi-3 Mini"),
    ]

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain gravity in one sentence."},
    ]

    print(f"\nConversation:")
    for msg in messages:
        print(f"  [{msg['role'].upper()}]: {msg['content']}")

    loaded_any = False

    try:
        from transformers import AutoTokenizer
        print("\nTransformers library available. Trying to load real tokenizers...")
        print()

        for model_id, friendly_name in models_to_try:
            try:
                tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
                formatted = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                # Also get token IDs
                token_ids = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True
                )

                print(f"--- {friendly_name} ({model_id}) ---")
                print(f"Raw text:\n{formatted}")
                print(f"Token count: {len(token_ids)}")
                print()
                loaded_any = True

            except Exception as e:
                print(f"  Could not load {friendly_name}: {type(e).__name__}: {e}")
                print()

    except ImportError:
        print("\nTransformers not installed. Showing manual template results only.")

    if not loaded_any:
        print("\nNo tokenizers could be loaded from HF Hub.")
        print("Showing manual implementations instead (see Parts 1-4 above).")
        print("\nTo load real tokenizers, run:")
        print("  pip install transformers")
        print("  huggingface-cli login  # if models are gated")

    # Show how apply_chat_template works in code
    print("\n--- Code Example ---")
    print("""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct")

    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello!"},
    ]

    # Get formatted text (for inspection)
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,           # Return text, not token IDs
        add_generation_prompt=True # Add assistant header for inference
    )

    # Get token IDs (for model input)
    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_tensors="pt",      # PyTorch tensor
        add_generation_prompt=True
    )
    """)


# ============================================================================
# Part 6: Template Internals -- The Jinja2 Template
# ============================================================================

def show_jinja_internals():
    """Show what the actual Jinja2 template looks like."""
    print("\n" + "=" * 70)
    print("PART 6: INSIDE THE JINJA2 TEMPLATE")
    print("=" * 70)

    # Actual ChatML template (simplified)
    chatml_template = """{% for message in messages %}<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"""

    # Actual Llama 3 template (simplified)
    llama3_template = """<|begin_of_text|>{% for message in messages %}<|start_header_id|>{{ message['role'] }}<|end_header_id|>

{{ message['content'] }}<|eot_id|>{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>

{% endif %}"""

    print("\nChat templates are Jinja2 templates stored in tokenizer_config.json.")
    print("Here are simplified versions:\n")

    print("--- ChatML Jinja2 Template ---")
    print(chatml_template)
    print()

    print("--- Llama 3 Jinja2 Template ---")
    print(llama3_template)
    print()

    print("Key elements of a chat template:")
    print("  1. {% for message in messages %} -- loop through messages")
    print("  2. {{ message['role'] }} -- insert the role (system/user/assistant)")
    print("  3. {{ message['content'] }} -- insert the message content")
    print("  4. Special tokens -- model-specific delimiters")
    print("  5. add_generation_prompt -- whether to add assistant header")
    print()

    # Try rendering with Jinja2
    try:
        from jinja2 import Template

        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi!"},
        ]

        template = Template(chatml_template)
        rendered = template.render(messages=messages, add_generation_prompt=True)

        print("--- Live Jinja2 Rendering (ChatML) ---")
        print(f"Input: {json.dumps(messages)}")
        print(f"Output:\n{rendered}")
    except ImportError:
        print("(Jinja2 not installed -- install with: pip install jinja2)")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("CHAT TEMPLATES DEMO")
    print("=" * 70)
    print("Understanding how chat messages become the text that models see.\n")

    compare_templates()
    show_multiturn()
    show_system_handling()
    show_wrong_template()
    show_hf_templates()
    show_jinja_internals()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
1. Chat templates convert structured messages into raw text for the model.
2. Every model has its own template with specific special tokens.
3. Using the WRONG template produces garbled output -- always check.
4. tokenizer.apply_chat_template() handles formatting automatically.
5. Some models (Gemma, Mistral) don't support system role natively.
6. Templates are Jinja2 strings stored in tokenizer_config.json.
7. Always use add_generation_prompt=True for inference.
""")
