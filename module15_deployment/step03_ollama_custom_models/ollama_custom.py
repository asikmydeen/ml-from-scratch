"""
Ollama Custom Models — Local Models Made Simple
==================================================

This script demonstrates:
1. Creating custom models via Modelfiles programmatically
2. Querying models via the Ollama Python library and REST API
3. Comparing responses with different temperature/top_p settings
4. Streaming responses token by token
5. Managing models (list, show, delete)
6. Creating specialized assistants with different personas

Requirements:
  - Ollama installed and running: ollama serve
  - Python: pip install ollama requests
  - A base model pulled: ollama pull llama3.2:3b

If Ollama is not running, the script falls back to an educational
simulation that demonstrates all concepts without a live server.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Optional

# ============================================================
# Utility: Check if Ollama is available
# ============================================================

OLLAMA_BASE_URL = "http://localhost:11434"


def check_ollama_available() -> bool:
    """Check if Ollama server is running and reachable."""
    try:
        import requests
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        return resp.status_code == 200
    except Exception:
        return False


def get_available_models() -> list:
    """List models available in the local Ollama instance."""
    try:
        import requests
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        pass
    return []


def pick_base_model(models: list) -> Optional[str]:
    """Pick the best available base model for demos."""
    # Preference order: small models first for speed
    preferences = [
        "llama3.2:3b", "llama3.2:1b", "llama3.1:8b", "llama3:8b",
        "gemma2:2b", "gemma2:9b", "phi3:mini", "mistral:7b",
        "qwen2:1.5b", "qwen2:7b", "tinyllama",
    ]
    for pref in preferences:
        if pref in models:
            return pref
    # Fall back to first available model
    if models:
        return models[0]
    return None


# ============================================================
# Section 1: Creating Custom Models with Modelfiles
# ============================================================

def create_modelfile(
    base_model: str,
    system_prompt: str,
    temperature: float = 0.7,
    top_p: float = 0.9,
    num_predict: int = 256,
    extra_params: Optional[dict] = None,
) -> str:
    """
    Generate a Modelfile string.

    A Modelfile is like a Dockerfile for LLMs. It specifies:
      - FROM: the base model to build on
      - SYSTEM: the system prompt (sets behavior)
      - PARAMETER: generation parameters (temperature, top_p, etc.)

    Returns the Modelfile content as a string.
    """
    lines = []
    lines.append(f"FROM {base_model}")
    lines.append("")

    # System prompt — triple-quoted for multi-line
    lines.append(f'SYSTEM """{system_prompt}"""')
    lines.append("")

    # Parameters
    lines.append(f"PARAMETER temperature {temperature}")
    lines.append(f"PARAMETER top_p {top_p}")
    lines.append(f"PARAMETER num_predict {num_predict}")

    if extra_params:
        for key, value in extra_params.items():
            lines.append(f"PARAMETER {key} {value}")

    return "\n".join(lines)


def create_custom_model_via_cli(model_name: str, modelfile_content: str) -> bool:
    """
    Create a custom Ollama model using the CLI.

    This writes a temporary Modelfile and runs:
      ollama create <model_name> -f <Modelfile>
    """
    # Write Modelfile to a temp file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".modelfile", delete=False) as f:
        f.write(modelfile_content)
        modelfile_path = f.name

    try:
        result = subprocess.run(
            ["ollama", "create", model_name, "-f", modelfile_path],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode == 0:
            print(f"    Created model: {model_name}")
            return True
        else:
            print(f"    Failed to create {model_name}: {result.stderr.strip()}")
            return False
    except FileNotFoundError:
        print("    ollama CLI not found")
        return False
    except subprocess.TimeoutExpired:
        print("    Timeout creating model")
        return False
    finally:
        os.unlink(modelfile_path)


def create_custom_model_via_api(model_name: str, modelfile_content: str) -> bool:
    """
    Create a custom model using the Ollama REST API.

    POST /api/create
    {
      "name": "model-name",
      "modelfile": "FROM llama3.2:3b\nSYSTEM ..."
    }
    """
    try:
        import requests
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/create",
            json={"name": model_name, "modelfile": modelfile_content},
            timeout=120,
            stream=True,  # The create endpoint streams progress
        )
        # Read the streamed progress
        for line in resp.iter_lines():
            if line:
                data = json.loads(line)
                status = data.get("status", "")
                if "error" in data:
                    print(f"    Error: {data['error']}")
                    return False
        print(f"    Created model: {model_name}")
        return True
    except Exception as e:
        print(f"    API error: {e}")
        return False


# ============================================================
# Section 2: Querying Models
# ============================================================

def query_with_python_library(model_name: str, prompt: str, stream: bool = False) -> str:
    """
    Query a model using the official ollama Python library.

    The library provides a clean interface:
      ollama.chat(model=..., messages=[...])
      ollama.generate(model=..., prompt=...)
    """
    try:
        import ollama

        if stream:
            # Streaming: tokens arrive one by one
            response_text = ""
            for chunk in ollama.chat(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                stream=True,
            ):
                token = chunk["message"]["content"]
                response_text += token
                print(token, end="", flush=True)
            print()
            return response_text
        else:
            # Non-streaming: complete response at once
            response = ollama.chat(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
            )
            return response["message"]["content"]

    except ImportError:
        print("    ollama library not installed. Install: pip install ollama")
        return ""
    except Exception as e:
        print(f"    Error: {e}")
        return ""


def query_with_rest_api(model_name: str, prompt: str, stream: bool = False) -> str:
    """
    Query a model using the Ollama REST API directly.

    POST /api/chat
    {
      "model": "model-name",
      "messages": [{"role": "user", "content": "..."}],
      "stream": false
    }

    This approach works from any language — no library needed.
    """
    import requests

    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "stream": stream,
    }

    if stream:
        response_text = ""
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            stream=True,
            timeout=120,
        )
        for line in resp.iter_lines():
            if line:
                data = json.loads(line)
                token = data.get("message", {}).get("content", "")
                response_text += token
                print(token, end="", flush=True)
        print()
        return response_text
    else:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=120,
        )
        data = resp.json()
        return data.get("message", {}).get("content", "")


# ============================================================
# Section 3: Comparing Temperature and Top-p
# ============================================================

def compare_temperatures(model_name: str, prompt: str, temperatures: list) -> dict:
    """
    Generate responses at different temperatures and compare.

    Temperature controls randomness:
      0.0 = deterministic (always pick the most likely token)
      0.3 = focused (slight variation)
      0.7 = balanced (default)
      1.0 = creative (more variation)
      1.5 = wild (may lose coherence)
    """
    results = {}
    try:
        import ollama

        for temp in temperatures:
            response = ollama.chat(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": temp, "num_predict": 100},
            )
            text = response["message"]["content"]
            results[temp] = text
    except ImportError:
        # Fall back to REST API
        import requests
        for temp in temperatures:
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": temp, "num_predict": 100},
            }
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json=payload,
                timeout=120,
            )
            data = resp.json()
            results[temp] = data.get("message", {}).get("content", "")

    return results


def compare_top_p(model_name: str, prompt: str, top_p_values: list) -> dict:
    """
    Generate responses at different top_p values and compare.

    Top-p (nucleus sampling) controls the cumulative probability cutoff:
      0.1 = very conservative (only top 10% probability mass)
      0.5 = moderate
      0.9 = broad (default, includes most likely tokens)
      1.0 = no filtering (consider all tokens)
    """
    results = {}
    try:
        import ollama

        for tp in top_p_values:
            response = ollama.chat(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                options={"top_p": tp, "temperature": 0.8, "num_predict": 100},
            )
            results[tp] = response["message"]["content"]
    except ImportError:
        import requests
        for tp in top_p_values:
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"top_p": tp, "temperature": 0.8, "num_predict": 100},
            }
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json=payload,
                timeout=120,
            )
            data = resp.json()
            results[tp] = data.get("message", {}).get("content", "")

    return results


# ============================================================
# Section 4: Model Management
# ============================================================

def show_model_info(model_name: str) -> dict:
    """Show detailed information about a model."""
    try:
        import requests
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/show",
            json={"name": model_name},
            timeout=10,
        )
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return {}


def delete_model(model_name: str) -> bool:
    """Delete a custom model from Ollama."""
    try:
        import requests
        resp = requests.delete(
            f"{OLLAMA_BASE_URL}/api/delete",
            json={"name": model_name},
            timeout=10,
        )
        return resp.status_code == 200
    except Exception:
        return False


# ============================================================
# Section 5: Specialized Assistants
# ============================================================

ASSISTANT_CONFIGS = {
    "python-expert": {
        "system_prompt": (
            "You are a senior Python developer with 15 years of experience. "
            "You help with Python programming questions only. You always provide "
            "clear code examples with comments. You explain the reasoning behind "
            "your code choices. You suggest best practices and mention common pitfalls. "
            "Keep responses focused and practical."
        ),
        "temperature": 0.2,
        "top_p": 0.9,
        "description": "Focused Python coding assistant (low temperature for precision)",
    },
    "creative-writer": {
        "system_prompt": (
            "You are a creative writing assistant with a vivid imagination. "
            "You help craft stories, poems, and creative content. You use rich "
            "descriptive language, varied sentence structures, and unexpected "
            "metaphors. You never judge creative ideas and always build upon "
            "the user's concepts with enthusiasm."
        ),
        "temperature": 0.9,
        "top_p": 0.95,
        "description": "Creative writing assistant (high temperature for creativity)",
    },
    "science-tutor": {
        "system_prompt": (
            "You are a patient science tutor who explains complex concepts simply. "
            "You use analogies, examples from everyday life, and step-by-step "
            "explanations. You ask clarifying questions when the topic is broad. "
            "You always verify accuracy and mention when something is simplified. "
            "Focus on building intuition rather than memorizing facts."
        ),
        "temperature": 0.4,
        "top_p": 0.9,
        "description": "Science tutor (moderate temperature for clarity)",
    },
}


# ============================================================
# Section 6: Simulation Mode (when Ollama is not available)
# ============================================================

def run_simulation():
    """
    Run an educational simulation of all Ollama concepts.
    This demonstrates the API patterns without requiring a live Ollama server.
    """
    print("=" * 60)
    print("  OLLAMA CUSTOM MODELS -- Simulation Mode")
    print("=" * 60)
    print()
    print("  Ollama server not detected at localhost:11434.")
    print("  Running in simulation mode to demonstrate concepts.")
    print("  To use live models: ollama serve & ollama pull llama3.2:3b")
    print()

    # Demo 1: Modelfile creation
    print("  " + "-" * 56)
    print("  Demo 1: Creating Modelfiles")
    print("  " + "-" * 56)

    for name, config in ASSISTANT_CONFIGS.items():
        modelfile = create_modelfile(
            base_model="llama3.2:3b",
            system_prompt=config["system_prompt"],
            temperature=config["temperature"],
            top_p=config["top_p"],
        )
        print(f"\n  --- Modelfile for '{name}' ---")
        print(f"  Description: {config['description']}")
        print(f"  Temperature: {config['temperature']}")
        print(f"  Top-p: {config['top_p']}")
        print()
        for line in modelfile.split("\n"):
            print(f"    {line}")
        print()

    # Demo 2: REST API format
    print("  " + "-" * 56)
    print("  Demo 2: Ollama REST API Examples")
    print("  " + "-" * 56)

    print()
    print("  --- Chat Completion Request ---")
    chat_request = {
        "model": "python-expert",
        "messages": [
            {"role": "user", "content": "How do I read a CSV file in Python?"}
        ],
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 200},
    }
    print(f"  POST {OLLAMA_BASE_URL}/api/chat")
    print(f"  {json.dumps(chat_request, indent=4)}")

    print()
    print("  --- Expected Response ---")
    chat_response = {
        "model": "python-expert",
        "created_at": "2024-01-15T10:30:00Z",
        "message": {
            "role": "assistant",
            "content": "To read a CSV file in Python, use the built-in csv module or pandas:\n\n```python\nimport pandas as pd\ndf = pd.read_csv('data.csv')\nprint(df.head())\n```",
        },
        "done": True,
        "total_duration": 1_500_000_000,
        "load_duration": 50_000_000,
        "prompt_eval_count": 15,
        "eval_count": 45,
    }
    print(f"  {json.dumps(chat_response, indent=4)}")

    print()
    print("  --- Generate Request (simpler, no chat format) ---")
    gen_request = {
        "model": "llama3.2:3b",
        "prompt": "Why is the sky blue?",
        "stream": False,
    }
    print(f"  POST {OLLAMA_BASE_URL}/api/generate")
    print(f"  {json.dumps(gen_request, indent=4)}")

    print()
    print("  --- Embedding Request ---")
    emb_request = {
        "model": "llama3.2:3b",
        "prompt": "Machine learning is fascinating",
    }
    print(f"  POST {OLLAMA_BASE_URL}/api/embeddings")
    print(f"  {json.dumps(emb_request, indent=4)}")

    # Demo 3: Temperature comparison (simulated)
    print()
    print("  " + "-" * 56)
    print("  Demo 3: Temperature Comparison (Simulated)")
    print("  " + "-" * 56)
    print()
    print("  Prompt: 'Write a one-sentence description of machine learning.'")
    print()

    simulated_temps = {
        0.0: "Machine learning is a subset of artificial intelligence that enables computers to learn from data without being explicitly programmed.",
        0.3: "Machine learning is a branch of AI where algorithms improve through experience, learning patterns from data to make predictions.",
        0.7: "Machine learning gives computers the ability to discover hidden patterns in data, transforming raw information into intelligent predictions.",
        1.0: "Machine learning is like teaching a curious child to recognize cats by showing it thousands of pictures until patterns click into place.",
        1.5: "Machine learning: where silicon dreams meet statistical alchemy, brewing predictions from the primordial soup of ones and zeros.",
    }

    for temp, text in simulated_temps.items():
        print(f"  Temperature {temp}:")
        print(f"    {text}")
        print()

    print("  Observation: As temperature increases, responses become more")
    print("  creative and varied. At 0.0, responses are deterministic.")
    print("  At 1.5, they may become incoherent or overly metaphorical.")

    # Demo 4: Top-p comparison (simulated)
    print()
    print("  " + "-" * 56)
    print("  Demo 4: Top-p (Nucleus Sampling) Comparison (Simulated)")
    print("  " + "-" * 56)
    print()
    print("  Prompt: 'Complete this sentence: The best way to learn is...'")
    print("  (All at temperature=0.8)")
    print()

    simulated_top_p = {
        0.1: "...by doing. Practice is the most effective way to retain knowledge.",
        0.5: "...by building projects that solve real problems you care about.",
        0.9: "...by combining hands-on practice with deliberate reflection on mistakes.",
        1.0: "...by immersing yourself in challenging situations that push beyond comfort zones.",
    }

    for tp, text in simulated_top_p.items():
        print(f"  Top-p {tp}:")
        print(f"    {text}")
        print()

    print("  Observation: Lower top_p restricts the model to higher-probability")
    print("  tokens, producing safer but less diverse responses.")

    # Demo 5: Streaming format
    print()
    print("  " + "-" * 56)
    print("  Demo 5: Streaming Response Format")
    print("  " + "-" * 56)
    print()
    print("  When stream=true, the server sends one JSON object per token:")
    print()

    tokens = ["Machine", " learning", " is", " a", " subset", " of", " AI", "."]
    for i, token in enumerate(tokens):
        chunk = {
            "model": "llama3.2:3b",
            "created_at": "2024-01-15T10:30:00Z",
            "message": {"role": "assistant", "content": token},
            "done": i == len(tokens) - 1,
        }
        print(f"  {json.dumps(chunk)}")

    # Demo 6: Model management commands
    print()
    print("  " + "-" * 56)
    print("  Demo 6: Model Management Commands")
    print("  " + "-" * 56)
    print()
    print("  CLI Commands:")
    print("    ollama pull llama3.2:3b          # Download a model")
    print("    ollama list                       # List all models")
    print("    ollama show llama3.2:3b           # Show model details")
    print("    ollama create my-model -f Model   # Create custom model")
    print("    ollama run my-model 'Hello'       # Interactive chat")
    print("    ollama cp model1 model2           # Copy/rename")
    print("    ollama rm my-model                # Delete model")
    print()
    print("  REST API Equivalents:")
    print(f"    GET  {OLLAMA_BASE_URL}/api/tags           # List models")
    print(f"    POST {OLLAMA_BASE_URL}/api/show           # Show model")
    print(f"    POST {OLLAMA_BASE_URL}/api/create         # Create model")
    print(f"    DELETE {OLLAMA_BASE_URL}/api/delete        # Delete model")
    print(f"    POST {OLLAMA_BASE_URL}/api/pull           # Pull model")
    print()
    print("  Python Library:")
    print("    import ollama")
    print("    ollama.list()                     # List models")
    print("    ollama.show('llama3.2:3b')        # Show details")
    print("    ollama.chat(model=..., messages=...)  # Chat")
    print("    ollama.generate(model=..., prompt=...)  # Generate")

    # Demo 7: Python library usage
    print()
    print("  " + "-" * 56)
    print("  Demo 7: Python Library Patterns")
    print("  " + "-" * 56)
    print()
    print("  --- Basic Chat ---")
    print("    import ollama")
    print("    response = ollama.chat(")
    print("        model='python-expert',")
    print("        messages=[{'role': 'user', 'content': 'How to sort a list?'}],")
    print("    )")
    print("    print(response['message']['content'])")
    print()
    print("  --- Streaming Chat ---")
    print("    for chunk in ollama.chat(")
    print("        model='python-expert',")
    print("        messages=[{'role': 'user', 'content': 'Explain decorators'}],")
    print("        stream=True,")
    print("    ):")
    print("        print(chunk['message']['content'], end='', flush=True)")
    print()
    print("  --- Multi-turn Conversation ---")
    print("    messages = []")
    print("    messages.append({'role': 'user', 'content': 'What is a closure?'})")
    print("    response = ollama.chat(model='python-expert', messages=messages)")
    print("    messages.append(response['message'])")
    print("    messages.append({'role': 'user', 'content': 'Give me an example'})")
    print("    response = ollama.chat(model='python-expert', messages=messages)")
    print()
    print("  --- With Custom Options ---")
    print("    response = ollama.chat(")
    print("        model='llama3.2:3b',")
    print("        messages=[{'role': 'user', 'content': 'Hello'}],")
    print("        options={")
    print("            'temperature': 0.3,")
    print("            'top_p': 0.9,")
    print("            'num_predict': 200,")
    print("            'seed': 42,  # Reproducible output")
    print("        },")
    print("    )")

    # Summary
    print()
    print("=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    print("""
  Ollama makes local LLM serving simple:

  1. MODELFILES: Dockerfile-like config for custom models
     - FROM sets the base model
     - SYSTEM sets the persona/behavior
     - PARAMETER controls generation (temperature, top_p, etc.)

  2. CUSTOM MODELS: Wrap any base model with a persona
     - Code assistant (temp=0.2, focused)
     - Creative writer (temp=0.9, imaginative)
     - Science tutor (temp=0.4, clear)

  3. THREE WAYS TO INTERACT:
     - CLI: ollama run model-name "prompt"
     - REST API: POST /api/chat (works from any language)
     - Python library: ollama.chat(model=..., messages=...)

  4. TEMPERATURE/TOP-P: Control output diversity
     - Temperature: 0=deterministic, 1=creative, >1=chaotic
     - Top-p: lower=safer, higher=more diverse

  5. STREAMING: Token-by-token delivery for real-time UX

  To run with live models:
    ollama serve
    ollama pull llama3.2:3b
    python ollama_custom.py
    """)


# ============================================================
# Section 7: Live Mode (Ollama is running)
# ============================================================

def run_live(base_model: str):
    """Run the full demo with a live Ollama server."""
    print("=" * 60)
    print("  OLLAMA CUSTOM MODELS -- Live Mode")
    print("=" * 60)
    print(f"\n  Base model: {base_model}")
    print()

    created_models = []

    try:
        # Step 1: Create custom models
        print("  " + "-" * 56)
        print("  Step 1: Creating Custom Models via Modelfiles")
        print("  " + "-" * 56)
        print()

        for name, config in ASSISTANT_CONFIGS.items():
            modelfile = create_modelfile(
                base_model=base_model,
                system_prompt=config["system_prompt"],
                temperature=config["temperature"],
                top_p=config["top_p"],
            )
            print(f"  Creating '{name}' ({config['description']})...")
            print(f"  Modelfile:")
            for line in modelfile.split("\n")[:6]:
                print(f"    {line}")
            print(f"    ...")

            # Try API first, fall back to CLI
            success = create_custom_model_via_api(name, modelfile)
            if not success:
                success = create_custom_model_via_cli(name, modelfile)

            if success:
                created_models.append(name)
            print()

        # Step 2: Query each model with the same prompt
        print("  " + "-" * 56)
        print("  Step 2: Comparing Model Responses")
        print("  " + "-" * 56)
        print()

        test_prompt = "Explain what a neural network is in 2-3 sentences."
        print(f"  Prompt: '{test_prompt}'")
        print()

        for name in created_models:
            print(f"  --- {name} ---")
            start = time.time()
            response = query_with_python_library(name, test_prompt)
            if not response:
                response = query_with_rest_api(name, test_prompt)
            elapsed = time.time() - start
            print(f"  Response ({elapsed:.1f}s): {response[:200]}")
            print()

        # Step 3: Temperature comparison
        print("  " + "-" * 56)
        print("  Step 3: Temperature Sweep")
        print("  " + "-" * 56)
        print()

        temp_prompt = "Write a one-sentence description of machine learning."
        temperatures = [0.0, 0.3, 0.7, 1.0, 1.5]
        print(f"  Prompt: '{temp_prompt}'")
        print()

        temp_results = compare_temperatures(base_model, temp_prompt, temperatures)
        for temp, text in temp_results.items():
            print(f"  Temperature {temp}:")
            print(f"    {text[:150]}")
            print()

        # Step 4: Streaming demo
        print("  " + "-" * 56)
        print("  Step 4: Streaming Response")
        print("  " + "-" * 56)
        print()

        stream_prompt = "Count from 1 to 5 with a brief description of each number."
        print(f"  Prompt: '{stream_prompt}'")
        print("  Streaming: ", end="", flush=True)
        start = time.time()
        response = query_with_python_library(base_model, stream_prompt, stream=True)
        if not response:
            response = query_with_rest_api(base_model, stream_prompt, stream=True)
        elapsed = time.time() - start
        print(f"  ({elapsed:.1f}s total)")
        print()

        # Step 5: Model info
        print("  " + "-" * 56)
        print("  Step 5: Model Information")
        print("  " + "-" * 56)
        print()

        models = get_available_models()
        print(f"  Available models ({len(models)}):")
        for m in models:
            print(f"    - {m}")
        print()

        if created_models:
            info = show_model_info(created_models[0])
            if info:
                print(f"  Details for '{created_models[0]}':")
                # Show select fields
                if "modelfile" in info:
                    mf_lines = info["modelfile"].split("\n")[:8]
                    for line in mf_lines:
                        print(f"    {line}")
                if "parameters" in info:
                    print(f"    Parameters: {info['parameters'][:100]}")
                if "details" in info:
                    details = info["details"]
                    print(f"    Family: {details.get('family', 'N/A')}")
                    print(f"    Parameter size: {details.get('parameter_size', 'N/A')}")
                    print(f"    Quantization: {details.get('quantization_level', 'N/A')}")
            print()

    finally:
        # Step 6: Cleanup
        print("  " + "-" * 56)
        print("  Step 6: Cleanup")
        print("  " + "-" * 56)
        print()

        for name in created_models:
            success = delete_model(name)
            status = "deleted" if success else "failed to delete"
            print(f"    {name}: {status}")

        print()

    # Summary
    print("=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    print(f"""
  Demonstrated with base model: {base_model}

  1. Created {len(created_models)} custom models via Modelfiles
  2. Compared responses from different personas
  3. Swept temperature from 0.0 to 1.5
  4. Streamed tokens in real-time
  5. Retrieved model information
  6. Cleaned up custom models

  Custom models share the base model weights — they only
  add a system prompt and parameter overrides. This means
  creating a new persona is instant and uses no extra disk space.
    """)


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    ollama_available = check_ollama_available()

    if ollama_available:
        models = get_available_models()
        base = pick_base_model(models)

        if base:
            print(f"Ollama detected with base model: {base}")
            run_live(base)
        else:
            print("Ollama running but no models found.")
            print("Pull a model first: ollama pull llama3.2:3b")
            print("Falling back to simulation mode.\n")
            run_simulation()
    else:
        run_simulation()
