# ML From Scratch — Complete AI/ML Learning Curriculum

**Goal:** Learn AI/ML end-to-end by building everything from scratch, then prove it by building your own GPT from zero.

**Hardware:** NVIDIA L40S (46GB VRAM) | 30GB RAM | CUDA 12.3
**Software:** Python 3.12 | PyTorch 2.9 | Transformers 4.57 | Ollama 0.17 | Rust/Cargo (for Module 19)

---

## How to Use This Repo

Each module is a folder. Inside each module, topics are organized as numbered steps:

```
module01_foundations/
  step01_why_gradients/
    NOTEBOOK.md          <-- Read this first (theory + explanation)
    why_gradients.py     <-- Run this (hands-on code)
```

**For each step:**
1. Read `NOTEBOOK.md` — understand the concept, theory, and intuition
2. Run the `.py` file(s) — see it work, study the output
3. Try the exercises at the end of the notebook
4. Move to the next step

**Running any step:**
```bash
cd ~/learning/ml-from-scratch/<module>/<step>/
python <script>.py
```

**The capstone (Module 19) is different** — it's a full Rust project that builds a GPT from scratch. See [Build Your Own GPT](#capstone-build-your-own-gpt) below.

---

## Curriculum Overview

| Part | Modules | Focus |
|---|---|---|
| **Part 1: Build From Scratch** | 01-03 | Math foundations, autograd, transformers, training |
| **Part 2: The Ecosystem** | 04-06 | HuggingFace, fine-tuning (LoRA/QLoRA), quantization |
| **Part 3: Alignment & Data** | 07-09 | RLHF/DPO, RAG pipelines, embeddings & search |
| **Part 4: Applications** | 10-12 | Prompt engineering, AI agents, modern architectures |
| **Part 5: Production** | 13-15 | Evaluation, inference optimization, deployment |
| **Part 6: Frontiers** | 16-18 | Computer vision, diffusion models, safety & ethics |
| **Capstone** | 19 | Build your own GPT from scratch in Rust |

---

## Part 1: Build From Scratch

### Module 01: Foundations — "What IS a neural network?"
*Build everything from raw math. No frameworks.*

| Step | Topic | Status | Key Concept |
|---|---|---|---|
| 01 | [Why Gradients](module01_foundations/step01_why_gradients/NOTEBOOK.md) | Done | Gradient descent — follow the slope downhill |
| 02 | [Autograd Engine](module01_foundations/step02_autograd_engine/NOTEBOOK.md) | Done | Automatic differentiation — chain rule, computation graphs |
| 03 | [Neural Network](module01_foundations/step03_neural_network/NOTEBOOK.md) | Done | Neuron, Layer, MLP — the complete training loop |
| 04 | [Tensors & NumPy](module01_foundations/step04_tensors_and_numpy/NOTEBOOK.md) | - | From scalars to matrices, vectorized operations |
| 05 | [MNIST From Scratch](module01_foundations/step05_mnist_from_scratch/NOTEBOOK.md) | - | Real dataset, NumPy MLP, handwritten digit recognition |
| 06 | [PyTorch Fundamentals](module01_foundations/step06_pytorch_fundamentals/NOTEBOOK.md) | - | Map scratch code to torch.nn, GPU acceleration |

### Module 02: Transformers — "How do LLMs work?"
*Build the architecture that powers ChatGPT, Gemma, Llama, Claude.*

| Step | Topic | Status | Key Concept |
|---|---|---|---|
| 01 | [Word Embeddings](module02_transformers/step01_word_embeddings/NOTEBOOK.md) | - | How text becomes numbers, dense representations |
| 02 | [Positional Encoding](module02_transformers/step02_positional_encoding/NOTEBOOK.md) | - | Sinusoidal, learned, RoPE — encoding word order |
| 03 | [Self-Attention](module02_transformers/step03_self_attention/NOTEBOOK.md) | - | Q/K/V, dot-product attention, causal masking |
| 04 | [Multi-Head Attention](module02_transformers/step04_multihead_attention/NOTEBOOK.md) | - | Parallel attention heads, why multiple perspectives help |
| 05 | [Transformer Block](module02_transformers/step05_transformer_block/NOTEBOOK.md) | - | LayerNorm, FFN, residual connections — the full block |
| 06 | [Build Mini-GPT](module02_transformers/step06_build_mini_gpt/NOTEBOOK.md) | - | Stack blocks, train on Shakespeare, generate text |

### Module 03: Training at Scale — "How are real models trained?"
*Tokenization, optimization, and distributed training.*

| Step | Topic | Status | Key Concept |
|---|---|---|---|
| 01 | [Tokenization (BPE)](module03_training_at_scale/step01_tokenization_bpe/NOTEBOOK.md) | - | Build BPE from scratch, compare tokenizers |
| 02 | [Optimizers: SGD to Adam](module03_training_at_scale/step02_optimizers_sgd_to_adam/NOTEBOOK.md) | - | Momentum, RMSprop, Adam, AdamW |
| 03 | [Learning Rate Schedules](module03_training_at_scale/step03_learning_rate_schedules/NOTEBOOK.md) | - | Warmup, cosine decay, OneCycle |
| 04 | [Mixed Precision Training](module03_training_at_scale/step04_mixed_precision_training/NOTEBOOK.md) | - | fp16/bf16, tensor cores, AMP, loss scaling |
| 05 | [Gradient Accumulation](module03_training_at_scale/step05_gradient_accumulation/NOTEBOOK.md) | - | Simulate large batches on limited hardware |
| 06 | [Distributed Training](module03_training_at_scale/step06_distributed_training/NOTEBOOK.md) | - | DDP, FSDP, DeepSpeed ZeRO, pipeline parallelism |

---

## Part 2: The Ecosystem

### Module 04: HuggingFace Ecosystem — "The toolbox everyone uses"
*Hub, tokenizers, datasets, pipelines, Trainer API.*

| Step | Topic | Status | Key Concept |
|---|---|---|---|
| 01 | [Hub & Models](module04_huggingface_ecosystem/step01_hub_and_models/NOTEBOOK.md) | - | Browse, download, load models from the Hub |
| 02 | [Tokenizers Library](module04_huggingface_ecosystem/step02_tokenizers_library/NOTEBOOK.md) | - | Fast tokenizers, encoding, padding, attention masks |
| 03 | [Datasets Library](module04_huggingface_ecosystem/step03_datasets_library/NOTEBOOK.md) | - | Load, stream, transform, create datasets |
| 04 | [Pipelines](module04_huggingface_ecosystem/step04_pipelines/NOTEBOOK.md) | - | High-level API for inference across tasks |
| 05 | [Trainer API](module04_huggingface_ecosystem/step05_trainer_api/NOTEBOOK.md) | - | Training loop abstraction, callbacks, logging |
| 06 | [Spaces & Gradio](module04_huggingface_ecosystem/step06_spaces_and_gradio/NOTEBOOK.md) | - | Build and deploy ML demos instantly |

### Module 05: Fine-Tuning — "Make models do what YOU want"
*Transfer learning, LoRA, QLoRA, adapter merging.*

| Step | Topic | Status | Key Concept |
|---|---|---|---|
| 01 | [Transfer Learning](module05_finetuning/step01_transfer_learning/NOTEBOOK.md) | - | Why pre-trained models transfer to new tasks |
| 02 | [Supervised Fine-Tuning](module05_finetuning/step02_supervised_finetuning/NOTEBOOK.md) | - | SFT on instruction data, loss masking, TRL |
| 03 | [LoRA Theory](module05_finetuning/step03_lora_theory/NOTEBOOK.md) | - | Low-rank decomposition math, 96% parameter savings |
| 04 | [LoRA Practice](module05_finetuning/step04_lora_practice/NOTEBOOK.md) | - | PEFT library, apply LoRA to Gemma 2B |
| 05 | [QLoRA](module05_finetuning/step05_qlora/NOTEBOOK.md) | - | 4-bit base + LoRA adapters, fine-tune on consumer GPU |
| 06 | [Merge & Export](module05_finetuning/step06_merge_and_export/NOTEBOOK.md) | - | Merge adapters, export to GGUF, deploy to Ollama |

### Module 06: Quantization — "Make models smaller and faster"
*Number formats, post-training quantization, GPTQ, AWQ, GGUF.*

| Step | Topic | Status | Key Concept |
|---|---|---|---|
| 01 | [Number Formats](module06_quantization/step01_number_formats/NOTEBOOK.md) | - | fp32/fp16/bf16/int8/int4 at the bit level |
| 02 | [Quantization From Scratch](module06_quantization/step02_quantization_from_scratch/NOTEBOOK.md) | - | Build int8 quantizer in NumPy, measure error |
| 03 | [bitsandbytes](module06_quantization/step03_bitsandbytes/NOTEBOOK.md) | - | LLM.int8(), NF4, double quantization |
| 04 | [GPTQ](module06_quantization/step04_gptq/NOTEBOOK.md) | - | Hessian-based weight quantization with calibration |
| 05 | [AWQ](module06_quantization/step05_awq/NOTEBOOK.md) | - | Activation-aware quantization, protect important weights |
| 06 | [GGUF & llama.cpp](module06_quantization/step06_gguf_and_llamacpp/NOTEBOOK.md) | - | CPU-friendly format, Ollama integration |

---

## Part 3: Alignment & Data

### Module 07: Alignment — "From next-token predictor to helpful assistant"
*Instruction tuning, RLHF, DPO, Constitutional AI.*

| Step | Topic | Status | Key Concept |
|---|---|---|---|
| 01 | [Instruction Tuning](module07_alignment/step01_instruction_tuning/NOTEBOOK.md) | - | SFT on instruction-response pairs |
| 02 | [Chat Templates](module07_alignment/step02_chat_templates/NOTEBOOK.md) | - | System/user/assistant roles, Jinja2 templates |
| 03 | [Reward Models](module07_alignment/step03_reward_models/NOTEBOOK.md) | - | Scoring responses, Bradley-Terry model |
| 04 | [RLHF](module07_alignment/step04_rlhf/NOTEBOOK.md) | - | PPO optimization against reward model |
| 05 | [DPO](module07_alignment/step05_dpo/NOTEBOOK.md) | - | Direct preference optimization — simpler than RLHF |
| 06 | [Constitutional AI](module07_alignment/step06_constitutional_ai/NOTEBOOK.md) | - | Self-critique with principles, RLAIF |

### Module 08: RAG — "Give models access to your data"
*Retrieval Augmented Generation end-to-end.*

| Step | Topic | Status | Key Concept |
|---|---|---|---|
| 01 | [What is RAG](module08_rag/step01_what_is_rag/NOTEBOOK.md) | - | Retrieve → Augment → Generate, vs fine-tuning |
| 02 | [Text Chunking](module08_rag/step02_text_chunking/NOTEBOOK.md) | - | Splitting documents for embedding |
| 03 | [Embeddings for Retrieval](module08_rag/step03_embeddings_for_retrieval/NOTEBOOK.md) | - | Sentence transformers, cosine similarity |
| 04 | [Vector Databases](module08_rag/step04_vector_databases/NOTEBOOK.md) | - | FAISS, ChromaDB, ANN search |
| 05 | [Retrieval Pipeline](module08_rag/step05_retrieval_pipeline/NOTEBOOK.md) | - | Full RAG pipeline from documents to answers |
| 06 | [Advanced RAG](module08_rag/step06_advanced_rag/NOTEBOOK.md) | - | HyDE, reranking, query expansion, graph RAG |
| 07 | [Evaluation (RAGAS)](module08_rag/step07_evaluation_ragas/NOTEBOOK.md) | - | Measuring retrieval and generation quality |

### Module 09: Embeddings & Search — "Understanding vector representations"
*Word2Vec, sentence embeddings, similarity search, vector DBs.*

| Step | Topic | Status | Key Concept |
|---|---|---|---|
| 01 | [Word2Vec From Scratch](module09_embeddings_and_search/step01_word2vec_from_scratch/NOTEBOOK.md) | - | Skip-gram, negative sampling, word analogies |
| 02 | [Sentence Embeddings](module09_embeddings_and_search/step02_sentence_embeddings/NOTEBOOK.md) | - | SBERT, contrastive learning, MTEB benchmark |
| 03 | [Similarity Search](module09_embeddings_and_search/step03_similarity_search/NOTEBOOK.md) | - | ANN algorithms: HNSW, IVF, PQ |
| 04 | [Vector Databases Deep Dive](module09_embeddings_and_search/step04_vector_databases_deep/NOTEBOOK.md) | - | FAISS, ChromaDB, Qdrant, hybrid search |
| 05 | [Semantic Search App](module09_embeddings_and_search/step05_semantic_search_app/NOTEBOOK.md) | - | Build a complete search application |

---

## Part 4: Applications

### Module 10: Prompt Engineering — "Get the best from any model"
*Patterns, few-shot, chain-of-thought, structured outputs.*

| Step | Topic | Status | Key Concept |
|---|---|---|---|
| 01 | [Basics & Patterns](module10_prompt_engineering/step01_basics_and_patterns/NOTEBOOK.md) | - | 8+ prompting patterns that work |
| 02 | [Few-Shot Learning](module10_prompt_engineering/step02_few_shot_learning/NOTEBOOK.md) | - | Teaching models by example in the prompt |
| 03 | [Chain of Thought](module10_prompt_engineering/step03_chain_of_thought/NOTEBOOK.md) | - | Step-by-step reasoning, self-consistency |
| 04 | [Structured Outputs](module10_prompt_engineering/step04_structured_outputs/NOTEBOOK.md) | - | JSON mode, function calling, grammar-constrained |
| 05 | [System Prompts](module10_prompt_engineering/step05_system_prompts/NOTEBOOK.md) | - | Persona design, rules, prompt security |

### Module 11: Agents & Tools — "LLMs that take actions"
*Function calling, ReAct, multi-agent systems.*

| Step | Topic | Status | Key Concept |
|---|---|---|---|
| 01 | [What Are Agents](module11_agents_and_tools/step01_what_are_agents/NOTEBOOK.md) | - | Observe-think-act loop, agents vs chatbots |
| 02 | [Function Calling](module11_agents_and_tools/step02_function_calling/NOTEBOOK.md) | - | Structured tool invocation, JSON Schema |
| 03 | [Tool Use](module11_agents_and_tools/step03_tool_use/NOTEBOOK.md) | - | Code execution, web, files, APIs, MCP |
| 04 | [ReAct Pattern](module11_agents_and_tools/step04_react_pattern/NOTEBOOK.md) | - | Reasoning + Acting interleaved |
| 05 | [Multi-Agent Systems](module11_agents_and_tools/step05_multi_agent_systems/NOTEBOOK.md) | - | Specialized agents collaborating |
| 06 | [Build an Agent](module11_agents_and_tools/step06_build_an_agent/NOTEBOOK.md) | - | Full agent with planning, memory, tools |

### Module 12: Modern Architectures — "What's new in AI"
*MoE, SSMs, ViT, multimodal, small models.*

| Step | Topic | Status | Key Concept |
|---|---|---|---|
| 01 | [Model Landscape](module12_modern_architectures/step01_model_landscape/NOTEBOOK.md) | - | GPT, Claude, Gemma, Llama, Mistral, Phi, Qwen |
| 02 | [Mixture of Experts](module12_modern_architectures/step02_mixture_of_experts/NOTEBOOK.md) | - | Sparse activation, routing, Mixtral |
| 03 | [State Space Models](module12_modern_architectures/step03_state_space_models/NOTEBOOK.md) | - | Mamba, linear-time alternatives to attention |
| 04 | [Vision Transformers](module12_modern_architectures/step04_vision_transformers/NOTEBOOK.md) | - | ViT, image patches as tokens |
| 05 | [Multimodal Models](module12_modern_architectures/step05_multimodal_models/NOTEBOOK.md) | - | CLIP, LLaVA, PaliGemma, vision-language |
| 06 | [Small Language Models](module12_modern_architectures/step06_small_language_models/NOTEBOOK.md) | - | Phi, Gemma 2B, distillation, efficiency |

---

## Part 5: Production

### Module 13: Evaluation — "How do you know if it's good?"
*Perplexity, benchmarks, human eval, red teaming.*

| Step | Topic | Status | Key Concept |
|---|---|---|---|
| 01 | [Perplexity & Loss](module13_evaluation/step01_perplexity_and_loss/NOTEBOOK.md) | - | Measuring model quality numerically |
| 02 | [Benchmarks Overview](module13_evaluation/step02_benchmarks_overview/NOTEBOOK.md) | - | MMLU, GSM8K, HumanEval, Chatbot Arena |
| 03 | [Human Evaluation](module13_evaluation/step03_human_evaluation/NOTEBOOK.md) | - | LLM-as-judge, pairwise comparison, ELO |
| 04 | [Automated Evaluation](module13_evaluation/step04_automated_evaluation/NOTEBOOK.md) | - | BLEU, ROUGE, BERTScore, eval harness |
| 05 | [Red Teaming](module13_evaluation/step05_red_teaming/NOTEBOOK.md) | - | Adversarial testing, jailbreaks, bias probing |

### Module 14: Inference Optimization — "Make it fast"
*KV cache, speculative decoding, Flash Attention, vLLM.*

| Step | Topic | Status | Key Concept |
|---|---|---|---|
| 01 | [KV Cache](module14_inference_optimization/step01_kv_cache/NOTEBOOK.md) | - | Cache key/value vectors, avoid recomputation |
| 02 | [Speculative Decoding](module14_inference_optimization/step02_speculative_decoding/NOTEBOOK.md) | - | Draft model proposes, large model verifies |
| 03 | [Continuous Batching](module14_inference_optimization/step03_continuous_batching/NOTEBOOK.md) | - | Dynamic request scheduling for throughput |
| 04 | [Flash Attention](module14_inference_optimization/step04_flash_attention/NOTEBOOK.md) | - | IO-aware attention, O(n) memory |
| 05 | [vLLM](module14_inference_optimization/step05_vllm/NOTEBOOK.md) | - | PagedAttention, production serving |
| 06 | [TensorRT & ONNX](module14_inference_optimization/step06_tensorrt_and_onnx/NOTEBOOK.md) | - | Model compilation and graph optimization |

### Module 15: Deployment — "Ship it to production"
*Serving, APIs, Docker, monitoring, cost optimization.*

| Step | Topic | Status | Key Concept |
|---|---|---|---|
| 01 | [Model Serving Basics](module15_deployment/step01_model_serving_basics/NOTEBOOK.md) | - | FastAPI, streaming, health checks |
| 02 | [API Design](module15_deployment/step02_api_design/NOTEBOOK.md) | - | OpenAI-compatible endpoints, Pydantic |
| 03 | [Ollama Custom Models](module15_deployment/step03_ollama_custom_models/NOTEBOOK.md) | - | Modelfiles, custom system prompts |
| 04 | [Docker Deployment](module15_deployment/step04_docker_deployment/NOTEBOOK.md) | - | GPU containers, multi-stage builds |
| 05 | [Monitoring](module15_deployment/step05_monitoring/NOTEBOOK.md) | - | Prometheus, latency, GPU metrics |
| 06 | [Cost Optimization](module15_deployment/step06_cost_optimization/NOTEBOOK.md) | - | Quantization, caching, routing, scaling |

---

## Part 6: Frontiers

### Module 16: Computer Vision — "Teaching machines to see"
*CNNs, image classification, object detection, VLMs.*

| Step | Topic | Status | Key Concept |
|---|---|---|---|
| 01 | [CNN From Scratch](module16_computer_vision/step01_cnn_from_scratch/NOTEBOOK.md) | - | Convolution, filters, pooling, feature maps |
| 02 | [Image Classification](module16_computer_vision/step02_image_classification/NOTEBOOK.md) | - | ResNet, EfficientNet, transfer learning |
| 03 | [Object Detection](module16_computer_vision/step03_object_detection/NOTEBOOK.md) | - | YOLO, bounding boxes, mAP |
| 04 | [Image Generation Basics](module16_computer_vision/step04_image_generation_basics/NOTEBOOK.md) | - | GANs, VAEs, latent space |
| 05 | [Vision-Language Models](module16_computer_vision/step05_vision_language_models/NOTEBOOK.md) | - | CLIP, zero-shot classification, image search |

### Module 17: Diffusion Models — "Generating images from noise"
*DDPM, Stable Diffusion, ControlNet, image generation.*

| Step | Topic | Status | Key Concept |
|---|---|---|---|
| 01 | [Noise & Denoising](module17_diffusion_models/step01_noise_and_denoising/NOTEBOOK.md) | - | Forward/reverse diffusion process |
| 02 | [DDPM From Scratch](module17_diffusion_models/step02_ddpm_from_scratch/NOTEBOOK.md) | - | U-Net denoiser, noise prediction, sampling |
| 03 | [Stable Diffusion](module17_diffusion_models/step03_stable_diffusion/NOTEBOOK.md) | - | Latent diffusion, CLIP conditioning, schedulers |
| 04 | [ControlNet & Adapters](module17_diffusion_models/step04_controlnet_and_adapters/NOTEBOOK.md) | - | Spatial control, IP-Adapter, DreamBooth |
| 05 | [Image Generation Practice](module17_diffusion_models/step05_image_generation_practice/NOTEBOOK.md) | - | Prompt engineering, inpainting, img2img |

### Module 18: Safety & Ethics — "Building AI responsibly"
*Alignment, bias, hallucinations, regulation.*

| Step | Topic | Status | Key Concept |
|---|---|---|---|
| 01 | [AI Safety Fundamentals](module18_safety_and_ethics/step01_ai_safety_fundamentals/NOTEBOOK.md) | - | Alignment problem, capability vs safety |
| 02 | [Bias & Fairness](module18_safety_and_ethics/step02_bias_and_fairness/NOTEBOOK.md) | - | Measuring and mitigating bias |
| 03 | [Hallucinations](module18_safety_and_ethics/step03_hallucinations/NOTEBOOK.md) | - | Detection, mitigation, RAG as a solution |
| 04 | [Responsible Deployment](module18_safety_and_ethics/step04_responsible_deployment/NOTEBOOK.md) | - | Model cards, content filtering, PII |
| 05 | [Regulations](module18_safety_and_ethics/step05_regulations/NOTEBOOK.md) | - | EU AI Act, NIST framework, licensing |

---

## Capstone: Build Your Own GPT

### Module 19: GPT Forge — "Prove you understand by building it"

*Everything from Modules 01-18 comes together. Build, train, and run a real GPT language model from scratch in Rust.*

This is not a toy. GPT Forge implements the same Llama-style architecture used by Meta's Llama, Google's Gemma, Mistral, and Qwen — just at a smaller scale you can train on a single GPU.

**What you build:**

| Component | File | Curriculum Connection |
|---|---|---|
| Token embeddings | `src/model/embedding.rs` | Module 02 Step 01 — word embeddings |
| RoPE positions | `src/model/attention.rs` | Module 02 Step 02 — positional encoding (upgraded from learned to rotary) |
| Causal self-attention | `src/model/attention.rs` | Module 02 Steps 03-04 — Q/K/V, multi-head, causal mask |
| RMSNorm | `src/model/block.rs` | Module 02 Step 05 — normalization (upgraded from LayerNorm) |
| SwiGLU FFN | `src/model/block.rs` | Module 02 Step 05 — feed-forward (upgraded from GELU) |
| Transformer block | `src/model/block.rs` | Module 02 Step 05 — pre-norm residual connections |
| Full GPT model | `src/model/gpt.rs` | Module 02 Step 06 — stacked blocks + weight tying |
| BPE tokenizer | `src/data/` | Module 03 Step 01 — byte-pair encoding |
| AdamW optimizer | `src/training/optimizer.rs` | Module 03 Step 02 — decoupled weight decay |
| Cosine LR schedule | `src/training/scheduler.rs` | Module 03 Step 03 — warmup + cosine decay |
| BF16 mixed precision | `src/training/trainer.rs` | Module 03 Step 04 — half-precision training |
| Gradient accumulation | `src/training/trainer.rs` | Module 03 Step 05 — simulate large batches |
| Sampling (temp/top-k/top-p) | `src/model/generate.rs` | Module 14 — inference strategies |

**Three ways to learn from GPT Forge:**

#### 1. Interactive Teach Mode (start here)

Walks through the entire architecture step by step using real tensors. You see actual numbers flowing through every layer — embeddings, attention scores, normalized values, logits, probabilities.

```bash
cd ~/learning/ml-from-scratch/module19_build_your_gpt/gpt-forge
./target/release/gpt-forge --teach
```

12 interactive steps covering: tokenization → embedding → RoPE → RMSNorm → attention → SwiGLU → transformer block → full forward pass → sampling → training loop → weight tying → complete picture.

#### 2. Read the Code + NOTEBOOK.md

Every source file has detailed comments explaining the math and the "why." The [NOTEBOOK.md](module19_build_your_gpt/NOTEBOOK.md) maps every component back to its curriculum module, includes architecture diagrams, comparison tables (GPT-2 vs Llama), and 8 hands-on exercises.

```text
module19_build_your_gpt/
  NOTEBOOK.md              <-- Start here: maps everything to the curriculum
  gpt-forge/
    src/
      model/
        embedding.rs       <-- Token + positional embeddings
        attention.rs       <-- RoPE + causal self-attention
        block.rs           <-- RMSNorm, SwiGLU, transformer block
        gpt.rs             <-- Full model: embed → blocks → norm → lm_head
        generate.rs        <-- Temperature, top-k, top-p sampling
      training/
        trainer.rs         <-- Training loop with grad accum + bf16
        optimizer.rs       <-- AdamW
        scheduler.rs       <-- Cosine LR with warmup
      data/
        mod.rs             <-- Dataset download, tokenization, data loading
      teach.rs             <-- Interactive teaching walkthrough
      cli.rs               <-- Interactive CLI with GPU detection
      config.rs            <-- Model configs (50M to 2B parameters)
    configs/
      learning_small.toml  <-- 125M model, ~30 min training on L40S
```

#### 3. Train a Real Model

Train a 125M parameter model on the Glaive Function Calling dataset. Watch loss drop in real time, then generate text from your trained model.

```bash
# Train (~30 minutes on L40S)
./target/release/gpt-forge --config configs/learning_small.toml

# Generate text from your trained model
./target/release/gpt-forge --generate --checkpoint output/learning_small/checkpoints/best.safetensors \
  --prompt "USER: What's the weather in Tokyo?" --temperature 0.8

# Or use the interactive menu
./target/release/gpt-forge
```

**GPT-2 vs Our Model (Llama-style):**

| Feature | GPT-2 (2019) | GPT Forge / Llama (2023+) | Why it changed |
|---|---|---|---|
| Position encoding | Learned absolute | RoPE (rotary) | Better generalization, no extra params |
| Normalization | Post-norm LayerNorm | Pre-norm RMSNorm | More stable training, 15% faster |
| FFN activation | GELU | SwiGLU (gated) | Better quality at same param count |
| Output head | Separate lm_head | Weight-tied with embeddings | Saves millions of parameters |
| Bias terms | Yes (all layers) | No bias | Slight quality improvement |

---

## Stats

| Metric | Count |
|---|---|
| **Modules** | 19 |
| **Steps** | 103 + capstone |
| **Code files** | ~170+ |
| **Notebooks** | 104 |
| **Languages** | Python (Modules 01-18), Rust (Module 19) |

## Environment Setup

```bash
# Python (Modules 01-18):
# Already installed: torch 2.9, transformers 4.57, numpy 2.4, ollama 0.17

# Additional packages you may need (install as you go):
pip install datasets peft trl bitsandbytes accelerate
pip install sentence-transformers faiss-cpu chromadb
pip install gradio fastapi uvicorn
pip install auto-gptq autoawq
pip install diffusers

# Rust (Module 19 — GPT Forge):
# Install Rust: https://rustup.rs
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
cd ~/learning/ml-from-scratch/module19_build_your_gpt/gpt-forge
cargo build --release  # First build takes ~2 minutes

# GPU check:
nvidia-smi
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"
```

## Recommended Learning Path

**Beginners (new to ML):** Modules 01 → 02 → 03 → 04 → 10 → 05 → 06 → 08 → rest → **19** (capstone)

**Know ML, new to LLMs:** Modules 02 → 04 → 05 → 06 → 07 → 08 → 10 → 11 → 14 → **19**

**Want to deploy now:** Modules 04 → 06 → 14 → 15 → 08

**Research-oriented:** Modules 01 → 02 → 03 → 12 → 07 → 13 → **19**

**Just want to see a GPT built:** Module **19** teach mode (`gpt-forge --teach`) — works standalone, references the other modules for deeper dives

---

## Progress Log

| Date | What we covered |
|---|---|
| 2026-04-13 | Module 01, Steps 01-03: Gradients, autograd engine, neural network from scratch |
| 2026-04-13 | Created complete 18-module curriculum (103 steps) |
| 2026-04-20 | Module 19: GPT Forge capstone — full GPT in Rust with interactive teach mode |
