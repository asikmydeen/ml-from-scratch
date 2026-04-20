"""
Module 04, Step 06: Gradio Demo
================================

Build interactive ML demos with Gradio:
  1. Simple text generation interface
  2. Sentiment analysis tool
  3. Chat interface
  4. Multi-component layout with Blocks

Launch this script and open http://127.0.0.1:7860 in your browser.
"""

try:
    import gradio as gr
except ImportError:
    print("Gradio not installed. Install it with:")
    print("  pip install gradio")
    print("\nRunning a simplified demo without the web interface...\n")
    gr = None

from transformers import pipeline
import torch
import time

# =====================================================================
# Setup: Load models
# =====================================================================

print("=" * 70)
print("Loading models for the Gradio demo...")
print("=" * 70)

device = 0 if torch.cuda.is_available() else -1

# Load a text generation model (small, for speed)
print("\nLoading text generation model (GPT-2)...")
text_generator = pipeline("text-generation", model="gpt2", device=device)

# Load a sentiment analysis model
print("Loading sentiment analysis model...")
sentiment_analyzer = pipeline("sentiment-analysis", device=device)

# Load a zero-shot classifier
print("Loading zero-shot classification model...")
zero_shot = pipeline("zero-shot-classification", device=device)

print("\nAll models loaded!")

# =====================================================================
# Define the ML functions
# =====================================================================

def generate_text(prompt, max_tokens, temperature):
    """Generate text from a prompt."""
    if not prompt.strip():
        return "Please enter a prompt."

    result = text_generator(
        prompt,
        max_new_tokens=int(max_tokens),
        temperature=float(temperature),
        do_sample=True,
        top_p=0.9,
        num_return_sequences=1,
    )
    return result[0]["generated_text"]


def analyze_sentiment(text):
    """Analyze sentiment of text."""
    if not text.strip():
        return "Please enter some text."

    result = sentiment_analyzer(text)[0]
    label = result["label"]
    score = result["score"]
    return f"{label} (confidence: {score:.3f})"


def classify_text(text, labels):
    """Zero-shot classification."""
    if not text.strip() or not labels.strip():
        return "Please enter text and labels."

    label_list = [l.strip() for l in labels.split(",") if l.strip()]
    if not label_list:
        return "Please enter comma-separated labels."

    result = zero_shot(text, candidate_labels=label_list)

    output = "Classification Results:\n\n"
    for label, score in zip(result["labels"], result["scores"]):
        bar = "#" * int(score * 40)
        output += f"  {label:20s}  {score:.3f}  {bar}\n"
    return output


def chat_respond(message, history):
    """Chat function for ChatInterface.

    Args:
        message: The user's current message
        history: List of [user_msg, assistant_msg] pairs
    """
    # Build context from history (simple approach)
    context = ""
    for user_msg, bot_msg in history[-3:]:  # Last 3 turns for context
        context += f"Human: {user_msg}\nAssistant: {bot_msg}\n"
    context += f"Human: {message}\nAssistant:"

    result = text_generator(
        context,
        max_new_tokens=100,
        temperature=0.7,
        do_sample=True,
        top_p=0.9,
    )

    # Extract just the assistant's response
    full_text = result[0]["generated_text"]
    response = full_text[len(context):].strip()

    # Cut at the next "Human:" if present (model might continue the conversation)
    if "Human:" in response:
        response = response[:response.index("Human:")].strip()

    return response if response else "I'm not sure how to respond to that."


# =====================================================================
# Build the Gradio App
# =====================================================================

if gr is not None:
    print("\n" + "=" * 70)
    print("Building Gradio Interface...")
    print("=" * 70)

    with gr.Blocks(title="ML Demo Suite", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # ML Demo Suite
        A collection of NLP tools powered by Hugging Face models.
        Select a tab below to try different capabilities.
        """)

        # --- Tab 1: Text Generation ---
        with gr.Tab("Text Generation"):
            gr.Markdown("### Generate text from a prompt using GPT-2")

            with gr.Row():
                with gr.Column(scale=2):
                    gen_input = gr.Textbox(
                        label="Prompt",
                        placeholder="Enter your prompt here...",
                        lines=3,
                        value="The future of artificial intelligence is",
                    )
                    with gr.Row():
                        gen_tokens = gr.Slider(
                            minimum=10, maximum=200, value=50, step=10,
                            label="Max New Tokens"
                        )
                        gen_temp = gr.Slider(
                            minimum=0.1, maximum=2.0, value=0.7, step=0.1,
                            label="Temperature"
                        )
                    gen_button = gr.Button("Generate", variant="primary")

                with gr.Column(scale=3):
                    gen_output = gr.Textbox(
                        label="Generated Text",
                        lines=8,
                    )

            gen_button.click(
                fn=generate_text,
                inputs=[gen_input, gen_tokens, gen_temp],
                outputs=gen_output,
            )

            gr.Examples(
                examples=[
                    ["Once upon a time in a magical forest", 80, 0.8],
                    ["The best programming language is", 50, 0.5],
                    ["In the year 2050, humans will", 100, 0.9],
                ],
                inputs=[gen_input, gen_tokens, gen_temp],
            )

        # --- Tab 2: Sentiment Analysis ---
        with gr.Tab("Sentiment Analysis"):
            gr.Markdown("### Analyze the sentiment of any text")

            with gr.Row():
                sent_input = gr.Textbox(
                    label="Text to Analyze",
                    placeholder="Enter text here...",
                    lines=3,
                )
                sent_output = gr.Textbox(label="Sentiment", lines=1)

            sent_button = gr.Button("Analyze", variant="primary")
            sent_button.click(
                fn=analyze_sentiment,
                inputs=sent_input,
                outputs=sent_output,
            )

            gr.Examples(
                examples=[
                    ["This movie was absolutely fantastic! Best I've seen all year."],
                    ["Terrible service. I'm never coming back to this restaurant."],
                    ["It was okay, nothing special but not bad either."],
                ],
                inputs=sent_input,
            )

        # --- Tab 3: Zero-Shot Classification ---
        with gr.Tab("Zero-Shot Classification"):
            gr.Markdown("### Classify text into ANY categories (no training needed)")

            zs_text = gr.Textbox(
                label="Text to Classify",
                placeholder="Enter text...",
                lines=2,
                value="NASA discovered water on Mars",
            )
            zs_labels = gr.Textbox(
                label="Categories (comma-separated)",
                placeholder="science, politics, sports, ...",
                value="science, politics, sports, entertainment, technology",
            )
            zs_output = gr.Textbox(label="Results", lines=8)

            zs_button = gr.Button("Classify", variant="primary")
            zs_button.click(
                fn=classify_text,
                inputs=[zs_text, zs_labels],
                outputs=zs_output,
            )

        # --- Tab 4: Chat ---
        with gr.Tab("Chat"):
            gr.Markdown("### Chat with GPT-2 (simple conversation)")
            gr.Markdown("*Note: GPT-2 is a small model and not instruction-tuned, so responses may be inconsistent.*")

            gr.ChatInterface(
                fn=chat_respond,
                examples=["Tell me about machine learning", "What is Python?", "Write a short poem"],
            )

    # --- Launch ---
    print("\nLaunching Gradio app...")
    print("Open http://127.0.0.1:7860 in your browser\n")

    # Launch the app
    # Set share=True to create a public URL (useful for sharing)
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,  # Set to True for a public URL
    )

else:
    # Fallback: run demos without Gradio web interface
    print("\n" + "=" * 70)
    print("Running demos in console mode (install gradio for web interface)")
    print("=" * 70)

    print("\n--- Text Generation ---")
    prompt = "The future of artificial intelligence is"
    result = generate_text(prompt, 50, 0.7)
    print(f"  Prompt: {prompt}")
    print(f"  Output: {result}")

    print("\n--- Sentiment Analysis ---")
    texts = [
        "This product is amazing! Best purchase ever.",
        "Terrible quality, very disappointed.",
    ]
    for text in texts:
        result = analyze_sentiment(text)
        print(f"  '{text}' -> {result}")

    print("\n--- Zero-Shot Classification ---")
    text = "NASA discovered water on Mars"
    labels = "science, politics, sports"
    result = classify_text(text, labels)
    print(f"  Text: '{text}'")
    print(f"  Labels: {labels}")
    print(f"  {result}")

    print("\n" + "=" * 70)
    print("DONE! Install gradio for the full web interface:")
    print("  pip install gradio")
    print("=" * 70)
