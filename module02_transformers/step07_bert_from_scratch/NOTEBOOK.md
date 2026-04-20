# Step 07: BERT from Scratch

## Prerequisites
- Completed Steps 01-06 (embeddings, positional encoding, attention, multi-head attention, transformer block, mini-GPT)
- Understanding of masked self-attention from Step 06

## The Big Idea

In Step 06, we built **GPT** — a **decoder** that reads text left-to-right. It can only see previous tokens when predicting the next one. This is great for *generating* text.

But what if you want to *understand* text? To classify a sentence, answer a question, or detect sentiment — you need to see the **whole sentence at once**, not just left-to-right.

**BERT** (Bidirectional Encoder Representations from Transformers) is the other half of the transformer story. It's an **encoder** that sees **all tokens simultaneously**. Instead of predicting the next word, it predicts **masked** words — words you deliberately hide.

```
GPT (decoder):    "The cat sat on the ___"  → only sees left context
BERT (encoder):   "The cat [MASK] on the mat" → sees everything EXCEPT the mask
```

This bidirectional context makes BERT far better at understanding language.

## Key Concepts

### 1. Encoder vs Decoder

```
GPT (Decoder)                    BERT (Encoder)
-----------                      -----------
Causal mask (triangle)           No mask (sees everything)
Left-to-right only               Bidirectional
Predicts next token              Predicts masked tokens
Good at: generation              Good at: understanding
Autoregressive                   Not autoregressive

Attention pattern for "The cat sat":

GPT:                    BERT:
     The cat sat             The cat sat
The [  1   0   0  ]    The [  1   1   1  ]
cat [  1   1   0  ]    cat [  1   1   1  ]
sat [  1   1   1  ]    sat [  1   1   1  ]
```

The key difference is ONE line of code: whether you apply a causal mask or not.

### 2. Masked Language Modeling (MLM)

BERT's training objective: randomly mask 15% of tokens, predict what they were.

```
Input:  "The cat [MASK] on the [MASK]"
Target: "The cat  sat  on the  mat"
```

The 15% of selected tokens get:
- **80%** replaced with `[MASK]` token
- **10%** replaced with a random token
- **10%** kept unchanged

Why not 100% `[MASK]`? Because `[MASK]` never appears during fine-tuning, so the model needs to handle normal tokens too.

### 3. Next Sentence Prediction (NSP)

BERT also learns whether sentence B follows sentence A:

```
[CLS] The cat sat on the mat [SEP] It was a nice day [SEP]  → IsNext
[CLS] The cat sat on the mat [SEP] Stocks rose today  [SEP]  → NotNext
```

Later research (RoBERTa) showed NSP isn't very useful. But it's part of the original BERT.

### 4. BERT Architecture

```
BERT-base:  12 layers, 768 hidden,  12 heads, 110M parameters
BERT-large: 24 layers, 1024 hidden, 16 heads, 340M parameters
```

### 5. Special Tokens

| Token | Purpose |
|---|---|
| `[CLS]` | First token, its hidden state used for classification tasks |
| `[SEP]` | Separates sentence A from sentence B |
| `[MASK]` | Placeholder for masked tokens during training |
| `[PAD]` | Padding for batch processing |

### 6. Three Embeddings Added Together

```
Token Embedding:    [The] [cat] [MASK] [on] [the] [mat]
                      +     +     +     +    +     +
Position Embedding:  [0]   [1]   [2]   [3]  [4]   [5]
                      +     +     +     +    +     +
Segment Embedding:   [A]   [A]   [A]   [B]  [B]   [B]
                      =     =     =     =    =     =
Final Embedding:    Combined vector for each position
```

Segment embeddings tell BERT which sentence each token belongs to.

### 7. Fine-tuning for Downstream Tasks

Pre-trained BERT + a small task-specific head:

| Task | How to use BERT |
|---|---|
| Classification | [CLS] hidden state → Linear → class |
| NER (Named Entities) | Each token hidden state → Linear → entity tag |
| Question Answering | Token hidden states → predict start/end positions |
| Sentiment | [CLS] hidden state → Linear → positive/negative |

### 8. BERT Variants

| Model | Key Change |
|---|---|
| **RoBERTa** | No NSP, more data, longer training, dynamic masking |
| **ALBERT** | Shared parameters across layers (smaller model) |
| **DistilBERT** | Knowledge distillation (60% size, 97% performance) |
| **DeBERTa** | Disentangled attention (separate content and position) |
| **ELECTRA** | Replaced token detection instead of MLM (more efficient) |

## Code Walkthrough

**File:** `bert_from_scratch.py`

1. **BERT Embeddings**: token + position + segment embeddings, LayerNorm
2. **Bidirectional Attention**: multi-head attention with NO causal mask
3. **Transformer Block**: attention → residual + norm → FFN → residual + norm
4. **Full BERT Model**: stacked blocks + [CLS] pooler
5. **MLM Head**: predict masked tokens
6. **Masking Strategy**: 80/10/10 rule implementation
7. **Training Demo**: MLM on toy corpus, loss decreasing
8. **BERT vs GPT**: side-by-side attention pattern comparison

## How to Run

```bash
cd ~/learning/ml-from-scratch/module02_transformers/step07_bert_from_scratch
python bert_from_scratch.py
```

Requires: PyTorch (`pip install torch`)

## Exercises

### Exercise 1: Add Next Sentence Prediction
Add an NSP head to the model: take [CLS] hidden state → Linear(hidden, 2) → predict IsNext/NotNext. Train it alongside MLM.

### Exercise 2: Fine-tune for Classification
After pre-training, freeze the BERT layers and add a classification head. Use the [CLS] token to classify sentences as positive/negative.

### Exercise 3: Compare Masking Rates
Try masking 5%, 15%, 30%, 50% of tokens. How does it affect training loss? Why did BERT authors choose 15%?

### Exercise 4: Dynamic vs Static Masking
Original BERT masks once during preprocessing (static). RoBERTa masks differently each epoch (dynamic). Implement both and compare.

### Exercise 5: Attention Visualization
Print the attention weights for a sentence. Which tokens attend to which? Does BERT learn meaningful patterns even on toy data?

## Key Takeaway

BERT and GPT are two sides of the same transformer coin. GPT masks the future (causal, good for generation). BERT sees everything (bidirectional, good for understanding). The ONLY code difference is whether you apply a causal mask. Together they represent the two fundamental paradigms of modern NLP.

## BERT vs GPT Comparison

| | BERT | GPT |
|---|---|---|
| Type | Encoder | Decoder |
| Attention | Bidirectional (all tokens) | Causal (left-to-right) |
| Training | Masked Language Modeling | Next Token Prediction |
| Best for | Understanding, classification | Generation, completion |
| Architecture | Transformer encoder blocks | Transformer decoder blocks |
| Key insight | Context from both sides | Autoregressive generation |
