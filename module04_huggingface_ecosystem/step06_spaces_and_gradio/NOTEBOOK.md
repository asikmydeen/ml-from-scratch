# Step 06: Spaces and Gradio

## Prerequisites
- Module 04, Steps 01-04 (Hub, Tokenizers, Datasets, Pipelines)
- Basic understanding of web interfaces
- A trained or pre-trained model to demo

## The Big Idea

You have built a model. It works. Now what? The gap between "model works in a notebook" and "someone else can use it" is enormous -- until Gradio. Gradio is a Python library that lets you create interactive web demos for ML models in just a few lines of code. No HTML, no CSS, no JavaScript, no web frameworks. You define a function, specify the input and output types, and Gradio generates a complete web interface.

Hugging Face Spaces takes this further by providing **free hosting** for Gradio apps. You push your code to a Space (which is just a Git repository on the Hub), and it automatically builds and deploys your app. Anyone with a browser can then use your model without installing anything. This is how most ML demos on the internet work today -- from text generation to image creation to audio processing.

The combination of Gradio for the interface and Spaces for hosting means you can go from a trained model to a publicly accessible demo in under 30 minutes. This is incredibly valuable for sharing research, getting user feedback, building prototypes, and making ML accessible to non-technical stakeholders.

## Key Concepts

### 1. Gradio Interface (Simple API)

The simplest way to create a demo:

```
gr.Interface(
    fn = your_function,     # The ML function to wrap
    inputs = "text",        # Input type
    outputs = "text",       # Output type
)

+-----------------------------------+
|        Your Gradio App            |
|                                   |
|  Input:                           |
|  +---------------------------+    |
|  | [Text input box]          |    |
|  +---------------------------+    |
|                                   |
|  [Submit Button]                  |
|                                   |
|  Output:                          |
|  +---------------------------+    |
|  | [Model response here]     |    |
|  +---------------------------+    |
+-----------------------------------+
```

### 2. Input/Output Components

| Component       | Input Use              | Output Use             |
|----------------|------------------------|------------------------|
| `gr.Textbox`   | Text input             | Text display           |
| `gr.Number`    | Numeric input          | Numeric display        |
| `gr.Slider`    | Range selection        | N/A                    |
| `gr.Dropdown`  | Option selection       | N/A                    |
| `gr.Image`     | Upload image           | Display image          |
| `gr.Audio`     | Upload/record audio    | Play audio             |
| `gr.Chatbot`   | N/A                    | Chat conversation      |
| `gr.Label`     | N/A                    | Classification label   |
| `gr.JSON`      | N/A                    | JSON display           |

### 3. Gradio Blocks (Advanced Layouts)

For more complex UIs, use Blocks:

```python
with gr.Blocks() as demo:
    gr.Markdown("# My ML App")

    with gr.Row():           # Side-by-side columns
        with gr.Column():
            input_text = gr.Textbox(label="Input")
            temperature = gr.Slider(0, 2, value=0.7, label="Temperature")
            submit_btn = gr.Button("Generate")
        with gr.Column():
            output_text = gr.Textbox(label="Output")

    submit_btn.click(fn=generate, inputs=[input_text, temperature], outputs=output_text)
```

### 4. Chat Interface

Gradio has a built-in ChatInterface for conversational models:

```python
def respond(message, history):
    # message: user's current message (str)
    # history: list of [user_msg, bot_msg] pairs
    return "Bot response here"

gr.ChatInterface(fn=respond).launch()
```

This automatically handles conversation history, streaming, and the chat UI.

### 5. Hugging Face Spaces

```
Your Local Code                  Hugging Face Spaces
    |                                  |
    | git push                         |
    |--------------------------------->|
    |                                  |
    |           Auto-build:            |
    |           1. Install deps        |
    |           2. Run app.py          |
    |           3. Serve on HTTPS      |
    |                                  |
    |      https://huggingface.co/     |
    |      spaces/username/appname     |
    |<---------------------------------|
```

Space types:
- **Gradio**: Python ML demos (most common)
- **Streamlit**: Data-focused dashboards
- **Docker**: Full custom applications
- **Static**: HTML/JS only

### 6. Sharing and Deployment

```python
# Local sharing (creates a temporary public URL)
demo.launch(share=True)
# Output: Running on public URL: https://xxxxx.gradio.live

# Local only
demo.launch()  # http://127.0.0.1:7860

# Configure for Spaces
demo.launch(server_name="0.0.0.0", server_port=7860)
```

### 7. Spaces Deployment Workflow

```
1. Create a Space on huggingface.co/new-space
2. Clone the repo: git clone https://huggingface.co/spaces/username/myapp
3. Add files:
     app.py          -- Your Gradio app
     requirements.txt -- Python dependencies
4. Push: git push
5. Wait 2-3 minutes for build
6. App is live!
```

## Code Walkthrough

**Files:**
- `gradio_demo.py` -- Builds a Gradio app that wraps a text-generation model. Includes a simple interface, a chat interface, and demonstrates various components. Shows how to launch locally.

### gradio_demo.py
This script creates a multi-tab Gradio application. Tab 1 is a simple text generation interface. Tab 2 is a sentiment analysis tool. Tab 3 is a chat interface. The script loads small models so it runs quickly, and demonstrates the key Gradio concepts: Interface, Blocks, ChatInterface, and various input/output components. It launches locally so you can interact with it in your browser.

## How to Run

```bash
cd module04_huggingface_ecosystem/step06_spaces_and_gradio/

# Install Gradio if needed
pip install gradio

# Run the demo
python gradio_demo.py
```

Then open http://127.0.0.1:7860 in your browser. To share publicly, the script can be modified to use `share=True`.

## Exercises

1. **Custom Interface**: Build a Gradio app that takes a text input and returns: (a) the number of words, (b) the number of characters, (c) the sentiment (using a pipeline). Display all three outputs.

2. **Image Classifier**: Build a Gradio app using the `image-classification` pipeline. Let users upload an image and see the top-5 predicted labels with confidence scores.

3. **Model Comparison**: Build a Blocks app with two columns. Each column runs a different text-generation model. Users enter one prompt and see both models' outputs side by side.

4. **Deploy to Spaces**: Create a free Hugging Face account, create a new Space, and deploy one of the Gradio demos from this step. Share the URL.

5. **Streaming Output**: Modify the text generation demo to use streaming (yield tokens one at a time instead of returning the full text at once). This makes the interface feel more responsive for long generations.

## Key Takeaway

Gradio bridges the gap between "model works" and "people can use it." With just a few lines of Python, you can create professional-looking web interfaces for any ML model. Combined with Hugging Face Spaces for free hosting, this makes it trivially easy to share your work with the world. The key patterns are: `gr.Interface` for simple demos, `gr.Blocks` for complex layouts, and `gr.ChatInterface` for conversational models. Every ML practitioner should know how to build a Gradio demo -- it is the fastest way to get feedback on your models.
