# Step 01: Transfer Learning

## Prerequisites
- Module 01 (Neural network basics, backpropagation)
- Module 02 (Transformer architecture)
- Module 04 (Hugging Face ecosystem basics)
- Understanding what pre-trained models are

## The Big Idea

Imagine you already know English fluently and want to learn Spanish. You do not start from scratch -- you already understand grammar concepts, sentence structure, punctuation, and the idea that words have meanings. You **transfer** that knowledge and just learn the Spanish-specific parts. This is exactly what transfer learning does for neural networks.

A model pre-trained on billions of words of text has already learned rich representations of language: syntax, semantics, common sense, world knowledge. Instead of training a new model from scratch (which costs millions of dollars), you take this pre-trained model and **fine-tune** it on your specific task with a small dataset. The model already knows what language is; it just needs to learn your specific task (classify sentiment, answer questions, generate code, etc.).

The key insight is that early layers of a neural network learn general features (what words mean, how sentences are structured), while later layers learn task-specific features. During transfer learning, you can **freeze** the early layers (keep them fixed) and only train the later layers, or you can fine-tune the entire model with a small learning rate. This is dramatically cheaper and faster than training from scratch, and often achieves better results because the pre-trained representations are so good.

## Key Concepts

### 1. Pre-training vs Fine-tuning

```
Pre-training (expensive, done once):
+------------------------------------------+
| Train on MASSIVE general data             |
| (Wikipedia, books, web crawl)             |
| Cost: $1M - $100M+ in compute            |
| Time: Weeks to months on 1000s of GPUs   |
| Result: General language understanding    |
+------------------------------------------+
            |
            | Download pre-trained weights
            v
Fine-tuning (cheap, done many times):
+------------------------------------------+
| Train on YOUR specific data               |
| (1K - 100K examples of your task)         |
| Cost: $1 - $100 in compute               |
| Time: Minutes to hours on 1 GPU          |
| Result: Model tailored to your task       |
+------------------------------------------+
```

### 2. Frozen vs Unfrozen Layers

```
Full Model:
+---------------------+
| Classification Head  |  <-- Always trained (new, random weights)
+---------------------+
| Layer 12 (top)      |  <-- Fine-tune (learn task-specific features)
| Layer 11            |  <-- Fine-tune
| Layer 10            |  <-- Fine-tune
| ...                 |  <-- Option: freeze or fine-tune
| Layer 2             |  <-- Often frozen (general features)
| Layer 1 (bottom)    |  <-- Often frozen (basic features)
+---------------------+
| Embedding Layer     |  <-- Usually frozen
+---------------------+

Strategy 1 - Feature Extraction:
  Freeze ALL pre-trained layers, train only the classification head.
  Fast, works with very small data.

Strategy 2 - Full Fine-tuning:
  Train ALL layers (with small learning rate).
  Better accuracy, but slower and needs more data.

Strategy 3 - Gradual Unfreezing:
  1. Train head only
  2. Unfreeze top layers, train with small lr
  3. Unfreeze more layers, train with even smaller lr
  Best of both worlds, but more complex.
```

### 3. Why Transfer Learning Works

```
What pre-trained layers learn:

Layer 1-2:   Basic patterns (common words, subwords)
             "the", "is", "ing", "tion"

Layer 3-5:   Syntax (grammar, word order)
             subject-verb agreement, phrase structure

Layer 6-8:   Semantics (meaning, relationships)
             "king" is to "queen" as "man" is to "woman"

Layer 9-11:  Discourse (context, reasoning)
             coreference, entailment, sentiment

Layer 12:    Task-specific (fine-tuned for your task)
             positive vs negative, answer extraction, etc.
```

These layers are useful for MANY tasks. That is why transfer learning works -- the general knowledge transfers.

### 4. When to Fine-tune vs Use Prompting

| Approach     | Data Needed | Quality       | Cost    | Use When                        |
|-------------|-------------|---------------|---------|----------------------------------|
| Zero-shot   | 0           | Variable      | Free    | Quick test, simple tasks         |
| Few-shot    | 5-50        | Good          | Free    | When prompting works well enough |
| Fine-tuning | 1K-100K     | Excellent     | Low     | Need high accuracy, specific task|
| Pre-training| Billions    | Foundation    | Very High| Building a new base model       |

### 5. The Transfer Learning Progression

```
Step 1: Load pre-trained model
  model = AutoModel.from_pretrained("bert-base-uncased")

Step 2: Add task-specific head
  classifier = nn.Linear(hidden_size, num_classes)

Step 3: Freeze base layers
  for param in model.parameters():
      param.requires_grad = False

Step 4: Train classification head (few epochs)
  Only head parameters update.

Step 5: Unfreeze and fine-tune all (optional)
  for param in model.parameters():
      param.requires_grad = True
  Use a SMALLER learning rate (1e-5 vs 1e-3).
```

### 6. Learning Rate Guidelines

| Stage                  | Learning Rate | Why                                     |
|-----------------------|---------------|------------------------------------------|
| Head only (frozen)    | 1e-3 to 1e-2 | New random weights, needs big updates    |
| Full fine-tuning      | 1e-5 to 5e-5 | Small updates to not destroy pre-trained knowledge |
| Gradual unfreezing    | Decreasing    | Top layers adapt more, bottom layers less|

### 7. Catastrophic Forgetting

The biggest risk of fine-tuning: the model forgets what it learned during pre-training.

```
Pre-trained knowledge              After aggressive fine-tuning
+-------------------+              +-------------------+
| Grammar      [OK] |              | Grammar      [??] |
| Vocabulary   [OK] |    ---->     | Vocabulary   [OK] |
| World knowledge[OK]|              | World knowledge[??]|
| Reasoning    [OK] |              | Reasoning    [??] |
| YOUR TASK    [??] |              | YOUR TASK    [OK] |
+-------------------+              +-------------------+

Prevention:
  - Use small learning rates (1e-5, not 1e-3)
  - Train for few epochs (2-5, not 50)
  - Use learning rate warmup
  - Consider freezing early layers
```

## Code Walkthrough

**Files:**
- `transfer_learning_demo.py` -- Demonstrates the complete transfer learning workflow: load a pre-trained DistilBERT, freeze its base layers, add a classification head, train only the head on a small dataset, then unfreeze and fine-tune the whole model. Compares accuracy at each stage.

### transfer_learning_demo.py
This script is a hands-on demonstration of the three stages of transfer learning. First, it trains only a classification head on frozen BERT features (feature extraction). Then it unfreezes the entire model and fine-tunes with a small learning rate. At each stage, it reports accuracy and training time, so you can see the tradeoffs. The script uses a small subset of IMDB reviews to keep training fast.

## How to Run

```bash
cd module05_finetuning/step01_transfer_learning/
python transfer_learning_demo.py
```

Training takes 5-15 minutes depending on your hardware.

## Exercises

1. **Freeze Experiment**: Train with different numbers of frozen layers (0, 3, 6, 9, all 12). Plot accuracy vs number of frozen layers. Is there a sweet spot?

2. **Learning Rate Impact**: Fine-tune with learning rates 1e-3, 1e-4, 1e-5, 1e-6. Which works best? At what rate does catastrophic forgetting become visible?

3. **Data Efficiency**: Fine-tune with 100, 500, 1000, 5000, and 25000 examples. Plot the learning curve. How much data do you need for good accuracy?

4. **Feature Extraction Comparison**: Extract hidden states from a frozen BERT and train a simple logistic regression on top. Compare with the neural network classification head. Which works better?

5. **Model Size vs Fine-tuning**: Compare fine-tuning DistilBERT (66M), BERT-base (110M), and BERT-large (340M) on the same dataset. Does the bigger model always win?

## Key Takeaway

Transfer learning is the reason modern ML is accessible. Instead of spending millions training from scratch, you download a pre-trained model and adapt it to your task with a small dataset and a few hours of compute. The key technique is to freeze early layers (which capture general knowledge) and train later layers (which learn task-specific features). Start with feature extraction (frozen base, train head only), then optionally fine-tune the whole model with a small learning rate. This progression gives you the best balance of speed, accuracy, and avoiding catastrophic forgetting.
