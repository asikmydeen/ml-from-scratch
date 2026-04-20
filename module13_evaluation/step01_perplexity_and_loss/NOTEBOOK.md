# Step 01: Perplexity and Loss — Measuring Model Quality

## Prerequisites
- Understanding of language model basics (predicting next tokens)
- Familiarity with probability and logarithms
- Basic PyTorch usage (loading models, running inference)
- Understanding of cross-entropy loss from training modules

## The Big Idea

When you train a language model, the loss function tells you how well the model is learning. But what does a loss of 2.3 actually *mean*? Perplexity translates that abstract number into something intuitive: it tells you how many tokens the model is effectively choosing between at each step. A perplexity of 10 means the model is, on average, as uncertain as if it were picking uniformly from 10 options at every position. Lower perplexity means the model is more confident and accurate in its predictions.

Perplexity is the single most important intrinsic metric for language models. It is computed as the exponent of the average negative log-likelihood: PPL = exp(NLL). During training, you minimize cross-entropy loss, and perplexity is simply e raised to that loss. A model with cross-entropy loss of 3.0 has perplexity of e^3 = 20.1, meaning it is "choosing between" about 20 tokens on average. State-of-the-art large language models achieve perplexity in the range of 5-15 on standard benchmarks like WikiText.

However, perplexity has important limitations. It measures prediction quality on existing text, not the helpfulness, safety, or creativity of generated text. A model could have excellent perplexity on Wikipedia but generate unhelpful chatbot responses. Additionally, perplexity comparisons are only fair when models use the same tokenizer — a model with a larger vocabulary might appear to have higher perplexity simply because it has more tokens to choose from. Despite these limitations, perplexity remains the foundation of language model evaluation and the first number every researcher checks.

## Key Concepts

### 1. Cross-Entropy Loss (Training Loss)

Cross-entropy measures how well a predicted probability distribution matches the true distribution. For language modeling, the "true distribution" is a one-hot vector (the actual next token), and the predicted distribution is the model's softmax output.

```
Loss = -log(P(correct_token))

For a sequence: Loss = -(1/N) * sum(log(P(token_i | token_1...token_{i-1})))
```

Where N is the number of tokens and P is the model's predicted probability.

| Model Output P(correct) | Loss (-log P) | Interpretation          |
|--------------------------|---------------|-------------------------|
| 0.90                     | 0.105         | Very confident, correct  |
| 0.50                     | 0.693         | Coin flip                |
| 0.10                     | 2.303         | Mostly wrong             |
| 0.01                     | 4.605         | Almost clueless          |

### 2. Perplexity — The Intuitive Metric

Perplexity is the exponential of the average cross-entropy loss:

```
PPL = exp(average_cross_entropy_loss)

     = exp(-(1/N) * sum(log P(token_i | context)))
```

Intuition: "How many tokens is the model equally confused between?"

```
Loss  ->  Perplexity  ->  Interpretation
0.0       1.0             Perfect prediction (knows exact next token)
1.0       2.7             Choosing between ~3 tokens
2.0       7.4             Choosing between ~7 tokens
3.0       20.1            Choosing between ~20 tokens
4.0       54.6            Choosing between ~55 tokens
5.0       148.4           Nearly random guessing for small vocab
```

### 3. Bits-Per-Character (BPC) and Bits-Per-Byte (BPB)

An alternative to perplexity that normalizes by characters instead of tokens:

```
BPC = cross_entropy_loss / ln(2) / chars_per_token

     (converts nats to bits, then normalizes by character count)
```

BPC is tokenizer-independent, making it fairer for cross-model comparisons. A BPC of 1.0 means the model needs 1 bit of information per character on average. English text has an estimated entropy of about 1.0-1.5 BPC, so a model achieving BPC near 1.0 is approaching the theoretical limit.

### 4. Why Lower Perplexity = Better Model

```
Model A: PPL = 8   -> "I'm choosing between ~8 tokens"   -> More certain
Model B: PPL = 25  -> "I'm choosing between ~25 tokens"  -> Less certain

On the sentence "The cat sat on the ___":
  Model A: P("mat") = 0.35, P("floor") = 0.20, P("chair") = 0.15 ...
  Model B: P("mat") = 0.08, P("floor") = 0.07, P("chair") = 0.06 ...

Model A concentrates probability on likely completions.
Model B spreads probability more uniformly = higher perplexity.
```

### 5. Comparing Perplexity Across Models

For fair comparison, you need:

```
FAIR comparison:
  - Same test dataset (e.g., WikiText-103 test set)
  - Same tokenizer (or use BPC instead)
  - Same context length handling (sliding window vs truncation)

UNFAIR comparison (common mistake):
  - Different tokenizers (GPT-2 BPE vs LLaMA SentencePiece)
    -> Different token counts -> different denominators
  - Different datasets
  - Different stride/window strategies
```

### 6. Perplexity Across Domains

A model's perplexity varies dramatically by domain:

```
Domain          | Typical PPL | Why
----------------|-------------|------------------------------------
Wikipedia       | 8-15        | Formal, predictable structure
News articles   | 10-20       | Structured but diverse topics
Code (Python)   | 5-12        | Highly structured, repetitive
Poetry          | 25-60       | Creative, unusual word choices
Legal text      | 15-30       | Specialized vocabulary, long sentences
Chat/dialogue   | 20-50       | Informal, unpredictable
Random text     | vocab_size  | Maximum perplexity = vocabulary size
```

Fine-tuning on a domain dramatically reduces perplexity on that domain (but may increase it on others — catastrophic forgetting).

### 7. Limitations of Perplexity

Perplexity does NOT capture:
- **Helpfulness**: A model can predict text well but give bad advice
- **Safety**: Low perplexity on toxic text is not desirable
- **Factual accuracy**: Confident and wrong = low perplexity, bad model
- **Instruction following**: Perplexity measures text prediction, not task completion
- **Creativity**: Very predictable text (low PPL) might be boring
- **Long-range coherence**: PPL is averaged per-token, missing global structure

This is why we need benchmarks, human evaluation, and other metrics (covered in later steps).

## Code Walkthrough

**Files:**
- `perplexity.py` — Computes perplexity of models on different text domains (Wikipedia, code, poetry). Compares two models head-to-head. Demonstrates how fine-tuning reduces perplexity on a target domain. Includes bits-per-character computation and visualization of per-token losses.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module13_evaluation/step01_perplexity_and_loss/
python perplexity.py
```

Expected runtime: 3-5 minutes (downloads models on first run).

## Exercises

1. **Domain Sensitivity**: Add a new text domain (e.g., medical text, legal text, or song lyrics) and measure perplexity. Which domains are hardest for the model? Why?

2. **Model Size vs Perplexity**: Compare perplexity of GPT-2 small (124M) vs GPT-2 medium (355M) on the same text. How much does doubling parameters help?

3. **Context Length Effect**: Measure perplexity using different context window sizes (128, 256, 512, 1024 tokens). How does more context improve predictions?

4. **Temperature and Perplexity**: Perplexity assumes the model's raw logits. What happens if you artificially sharpen (temperature < 1) or flatten (temperature > 1) the distribution before computing perplexity?

5. **Your Own Text**: Write a paragraph of text and compute the model's perplexity on it. Then write a very predictable paragraph ("The dog is a dog. The cat is a cat.") and compute perplexity. Verify that predictable text has lower perplexity.

## Key Takeaway

Perplexity is the foundational metric for language models — it tells you how uncertain the model is when predicting the next token, expressed as "the number of equally likely choices." Lower is better, but perplexity only measures prediction quality on existing text, not whether the model is helpful, safe, or creative. Always pair perplexity with task-specific evaluations to get the full picture of model quality.
