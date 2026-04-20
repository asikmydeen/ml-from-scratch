"""
Word2Vec from Scratch
======================
Implement Skip-gram with negative sampling from scratch in PyTorch.
Train on a text corpus. Show word analogies working.
Visualize embeddings with t-SNE.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import Counter
import random
import time

# ============================================================================
# Part 1: Text Preprocessing
# ============================================================================

# Training corpus -- simple sentences about technology and science
CORPUS = """
machine learning is a subset of artificial intelligence
deep learning uses neural networks with many layers
neural networks are inspired by biological neurons
natural language processing helps computers understand text
computer vision enables machines to see and interpret images
reinforcement learning teaches agents through rewards
supervised learning uses labeled data for training
unsupervised learning finds patterns in unlabeled data
transfer learning reuses pretrained models for new tasks
the transformer architecture revolutionized language models
attention mechanisms allow models to focus on relevant parts
word embeddings represent words as dense vectors
convolutional networks excel at image recognition tasks
recurrent networks process sequential data like text
gradient descent optimizes model parameters iteratively
backpropagation computes gradients through the network
overfitting occurs when models memorize training data
regularization prevents models from overfitting
dropout randomly deactivates neurons during training
batch normalization stabilizes the training process
learning rate controls the step size during optimization
loss function measures how wrong the model predictions are
activation functions introduce nonlinearity into networks
the relu activation is the most popular choice
softmax converts logits into probability distributions
cross entropy loss is used for classification tasks
mean squared error is used for regression tasks
stochastic gradient descent updates weights using mini batches
adam optimizer combines momentum with adaptive learning rates
data augmentation artificially increases training data size
python is the most popular language for machine learning
pytorch and tensorflow are popular deep learning frameworks
gpu acceleration makes training deep networks much faster
large language models can generate human like text
fine tuning adapts pretrained models to specific tasks
embeddings capture semantic relationships between words
similar words have similar embedding vectors
the skip gram model predicts context from center words
negative sampling makes training word vectors efficient
cosine similarity measures the angle between two vectors
""".strip()


def tokenize(text: str):
    """Simple whitespace tokenizer."""
    return text.lower().replace('\n', ' ').split()


def build_vocab(tokens, min_count=1):
    """Build vocabulary from tokens."""
    counts = Counter(tokens)
    # Filter by min count and sort by frequency
    vocab_words = [w for w, c in counts.most_common() if c >= min_count]

    word2idx = {w: i for i, w in enumerate(vocab_words)}
    idx2word = {i: w for w, i in word2idx.items()}

    return word2idx, idx2word, counts


def subsample_frequent(tokens, counts, total, threshold=1e-3):
    """
    Subsample frequent words (Mikolov et al., 2013).
    Probability of keeping a word: P(w) = sqrt(t / f(w))
    where f(w) is the word frequency and t is a threshold.
    """
    keep_probs = {}
    for word in counts:
        freq = counts[word] / total
        keep_prob = min(1.0, (threshold / freq) ** 0.5)
        keep_probs[word] = keep_prob

    subsampled = [t for t in tokens if random.random() < keep_probs.get(t, 1.0)]
    return subsampled


def demo_preprocessing():
    """Show preprocessing steps."""
    print("=" * 70)
    print("PART 1: TEXT PREPROCESSING")
    print("=" * 70)

    tokens = tokenize(CORPUS)
    word2idx, idx2word, counts = build_vocab(tokens)

    print(f"\n  Total tokens: {len(tokens)}")
    print(f"  Vocabulary size: {len(word2idx)}")

    print(f"\n  Top 15 words by frequency:")
    for word, count in counts.most_common(15):
        print(f"    {word:<20} {count:>4}")

    # Show subsampling effect
    subsampled = subsample_frequent(tokens, counts, len(tokens))
    print(f"\n  After subsampling: {len(subsampled)} tokens (was {len(tokens)})")
    print(f"  Removed {len(tokens) - len(subsampled)} frequent word occurrences")

    return tokens, word2idx, idx2word, counts


# ============================================================================
# Part 2: Training Data Generation (Skip-gram)
# ============================================================================

def generate_skipgram_pairs(tokens, word2idx, window_size=2):
    """
    Generate (center, context) pairs for skip-gram.

    For each word, look at a window around it and create pairs:
      "neural networks are inspired by" with center="are", window=2:
        -> (are, neural), (are, networks), (are, inspired), (are, by)
    """
    pairs = []
    indexed = [word2idx[t] for t in tokens if t in word2idx]

    for i, center_idx in enumerate(indexed):
        # Random window size (1 to window_size) -- as in original paper
        actual_window = random.randint(1, window_size)

        for j in range(max(0, i - actual_window), min(len(indexed), i + actual_window + 1)):
            if i != j:
                pairs.append((center_idx, indexed[j]))

    return pairs


def get_noise_distribution(counts, word2idx, power=0.75):
    """
    Compute noise distribution for negative sampling.
    P(w) = count(w)^0.75 / sum(count(w)^0.75)

    The 0.75 power smooths the distribution -- gives rare words
    slightly higher probability than their raw frequency.
    """
    freqs = np.zeros(len(word2idx))
    for word, idx in word2idx.items():
        freqs[idx] = counts.get(word, 0) ** power

    freqs = freqs / freqs.sum()
    return freqs


def demo_skipgram_pairs(tokens, word2idx, idx2word):
    """Show skip-gram pair generation."""
    print("\n" + "=" * 70)
    print("PART 2: SKIP-GRAM TRAINING PAIRS")
    print("=" * 70)

    pairs = generate_skipgram_pairs(tokens, word2idx, window_size=2)
    print(f"\n  Total skip-gram pairs: {len(pairs)}")

    # Show some examples
    print(f"\n  Sample pairs (center -> context):")
    random.seed(42)
    sample_indices = random.sample(range(len(pairs)), min(10, len(pairs)))
    for i in sample_indices:
        center, context = pairs[i]
        print(f"    {idx2word[center]:<20} -> {idx2word[context]}")

    # Show noise distribution
    noise_dist = get_noise_distribution(counts=Counter(tokens), word2idx=word2idx)
    print(f"\n  Noise distribution (top 10):")
    top_noise = np.argsort(noise_dist)[::-1][:10]
    for idx in top_noise:
        print(f"    {idx2word[idx]:<20} P={noise_dist[idx]:.4f}")

    return pairs, noise_dist


# ============================================================================
# Part 3: Skip-gram Model with Negative Sampling
# ============================================================================

class SkipGramNegSampling(nn.Module):
    """
    Skip-gram with Negative Sampling (SGNS).

    Architecture:
        center_word -> embedding_in  (W matrix)
        context_word -> embedding_out (W' matrix)

    Training objective: maximize log-sigmoid of dot product for
    positive pairs, minimize for negative pairs.

                center_embedding
                      |
               dot product with
              /       |       \\
        context+   noise1   noise2   (positive + negatives)
           |         |         |
         sigmoid   sigmoid   sigmoid
           |         |         |
        maximize  minimize  minimize
    """

    def __init__(self, vocab_size: int, embedding_dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        # Two embedding matrices (as in the original paper)
        # in_embeddings: for center words
        # out_embeddings: for context words
        self.in_embeddings = nn.Embedding(vocab_size, embedding_dim)
        self.out_embeddings = nn.Embedding(vocab_size, embedding_dim)

        # Initialize with small random values
        init_range = 0.5 / embedding_dim
        self.in_embeddings.weight.data.uniform_(-init_range, init_range)
        self.out_embeddings.weight.data.uniform_(-init_range, init_range)

    def forward(self, center_ids, context_ids, negative_ids):
        """
        Compute the negative sampling loss.

        Args:
            center_ids: (batch_size,) center word indices
            context_ids: (batch_size,) positive context word indices
            negative_ids: (batch_size, num_negatives) negative sample indices

        Returns:
            loss: scalar loss value
        """
        # Get embeddings
        center_emb = self.in_embeddings(center_ids)       # (batch, dim)
        context_emb = self.out_embeddings(context_ids)     # (batch, dim)
        negative_emb = self.out_embeddings(negative_ids)   # (batch, neg, dim)

        # Positive score: dot product of center and context
        # (batch, dim) * (batch, dim) -> (batch,) after sum
        pos_score = torch.sum(center_emb * context_emb, dim=1)
        pos_loss = -torch.nn.functional.logsigmoid(pos_score)

        # Negative scores: dot product of center and each negative
        # (batch, 1, dim) * (batch, neg, dim) -> (batch, neg) after sum
        neg_score = torch.bmm(negative_emb, center_emb.unsqueeze(2)).squeeze(2)
        neg_loss = -torch.nn.functional.logsigmoid(-neg_score).sum(dim=1)

        # Total loss: average over batch
        loss = (pos_loss + neg_loss).mean()
        return loss

    def get_embeddings(self):
        """Return the learned word embeddings (from in_embeddings)."""
        return self.in_embeddings.weight.data.cpu().numpy()


def demo_model():
    """Show the model architecture."""
    print("\n" + "=" * 70)
    print("PART 3: SKIP-GRAM MODEL ARCHITECTURE")
    print("=" * 70)

    vocab_size = 100
    embedding_dim = 50

    model = SkipGramNegSampling(vocab_size, embedding_dim)

    print(f"\n  Vocabulary size: {vocab_size}")
    print(f"  Embedding dimension: {embedding_dim}")
    print(f"  Parameters:")

    total_params = 0
    for name, param in model.named_parameters():
        print(f"    {name}: {param.shape} ({param.numel():,} params)")
        total_params += param.numel()
    print(f"    Total: {total_params:,} parameters")

    print(f"\n  Model structure:")
    print(f"    in_embeddings:  center words  -> {embedding_dim}D vectors")
    print(f"    out_embeddings: context words  -> {embedding_dim}D vectors")
    print(f"    Final embeddings: in_embeddings (or average of both)")

    # Show a forward pass
    center = torch.tensor([0, 1, 2])
    context = torch.tensor([3, 4, 5])
    negatives = torch.tensor([[6, 7], [8, 9], [10, 11]])

    loss = model(center, context, negatives)
    print(f"\n  Sample forward pass:")
    print(f"    Batch size: 3, Negatives: 2")
    print(f"    Loss: {loss.item():.4f}")


# ============================================================================
# Part 4: Training Loop
# ============================================================================

def train_word2vec(tokens, word2idx, idx2word, counts,
                   embedding_dim=64, num_negatives=5,
                   window_size=3, num_epochs=30,
                   batch_size=256, learning_rate=0.003):
    """Train the Skip-gram model."""
    print("\n" + "=" * 70)
    print("PART 4: TRAINING WORD2VEC")
    print("=" * 70)

    vocab_size = len(word2idx)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")
    print(f"  Vocab size: {vocab_size}")
    print(f"  Embedding dim: {embedding_dim}")
    print(f"  Negatives: {num_negatives}")
    print(f"  Window size: {window_size}")
    print(f"  Epochs: {num_epochs}")

    # Create model
    model = SkipGramNegSampling(vocab_size, embedding_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Noise distribution for negative sampling
    noise_dist = get_noise_distribution(counts, word2idx)
    noise_dist_tensor = torch.tensor(noise_dist, dtype=torch.float32).to(device)

    # Generate training pairs
    print(f"\n  Generating skip-gram pairs...")
    pairs = generate_skipgram_pairs(tokens, word2idx, window_size)
    print(f"  Training pairs: {len(pairs):,}")

    # Training
    print(f"\n  Training:")
    loss_history = []

    for epoch in range(num_epochs):
        random.shuffle(pairs)
        total_loss = 0.0
        num_batches = 0

        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            if len(batch) < 2:
                continue

            centers = torch.tensor([p[0] for p in batch], dtype=torch.long).to(device)
            contexts = torch.tensor([p[1] for p in batch], dtype=torch.long).to(device)

            # Sample negatives from noise distribution
            negatives = torch.multinomial(
                noise_dist_tensor,
                num_samples=len(batch) * num_negatives,
                replacement=True
            ).view(len(batch), num_negatives).to(device)

            # Forward + backward
            optimizer.zero_grad()
            loss = model(centers, contexts, negatives)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        loss_history.append(avg_loss)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"    Epoch {epoch+1:>3}/{num_epochs}: loss = {avg_loss:.4f}")

    # ASCII loss curve
    print(f"\n  Loss curve:")
    max_loss = max(loss_history)
    min_loss = min(loss_history)
    height = 8
    width = min(40, num_epochs)
    step = max(1, num_epochs // width)

    for row in range(height):
        threshold = max_loss - (row / (height - 1)) * (max_loss - min_loss)
        line = f"    {threshold:6.3f} |"
        for col in range(0, num_epochs, step):
            if loss_history[col] >= threshold:
                line += "#"
            else:
                line += " "
        print(line)
    print(f"           +{'-' * (num_epochs // step)}")
    print(f"            Epochs (1 to {num_epochs})")

    return model, loss_history


# ============================================================================
# Part 5: Word Similarity and Analogies
# ============================================================================

def cosine_similarity_np(a, b):
    """Cosine similarity between two vectors."""
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def find_similar(word, embeddings, word2idx, idx2word, top_k=5):
    """Find most similar words to a given word."""
    if word not in word2idx:
        return []

    word_emb = embeddings[word2idx[word]]
    similarities = []

    for other_word, other_idx in word2idx.items():
        if other_word == word:
            continue
        sim = cosine_similarity_np(word_emb, embeddings[other_idx])
        similarities.append((other_word, sim))

    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_k]


def word_analogy(a, b, c, embeddings, word2idx, idx2word, top_k=3):
    """
    Solve word analogy: a is to b as c is to ?
    Uses vector arithmetic: result = b - a + c
    Example: king - man + woman = queen
    """
    if a not in word2idx or b not in word2idx or c not in word2idx:
        return []

    # Vector arithmetic
    result_vec = embeddings[word2idx[b]] - embeddings[word2idx[a]] + embeddings[word2idx[c]]

    # Normalize
    norm = np.linalg.norm(result_vec)
    if norm > 0:
        result_vec = result_vec / norm

    # Find closest words (excluding input words)
    exclude = {a, b, c}
    similarities = []

    for word, idx in word2idx.items():
        if word in exclude:
            continue
        emb = embeddings[idx]
        emb_norm = np.linalg.norm(emb)
        if emb_norm > 0:
            sim = np.dot(result_vec, emb / emb_norm)
        else:
            sim = 0.0
        similarities.append((word, sim))

    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_k]


def demo_similarity_analogies(model, word2idx, idx2word):
    """Demonstrate word similarity and analogies."""
    print("\n" + "=" * 70)
    print("PART 5: WORD SIMILARITY AND ANALOGIES")
    print("=" * 70)

    embeddings = model.get_embeddings()

    # Normalize embeddings
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1
    embeddings = embeddings / norms

    # Word similarity
    test_words = ["learning", "neural", "networks", "data", "training", "language", "models"]

    print("\n  Most similar words:")
    for word in test_words:
        if word in word2idx:
            similar = find_similar(word, embeddings, word2idx, idx2word, top_k=5)
            sim_str = ", ".join([f"{w} ({s:.3f})" for w, s in similar[:5]])
            print(f"    {word:<15} -> {sim_str}")

    # Word analogies
    print("\n  Word analogies (a:b :: c:?):")
    analogy_tests = [
        ("supervised", "labeled", "unsupervised"),    # unlabeled
        ("learning", "data", "vision"),                # images
        ("neural", "networks", "convolutional"),       # networks/image
        ("training", "learning", "optimization"),      # gradient
        ("text", "language", "images"),                 # vision
    ]

    for a, b, c in analogy_tests:
        if a in word2idx and b in word2idx and c in word2idx:
            results = word_analogy(a, b, c, embeddings, word2idx, idx2word, top_k=3)
            result_str = ", ".join([f"{w} ({s:.3f})" for w, s in results])
            print(f"    {a}:{b} :: {c}:? -> {result_str}")
        else:
            missing = [w for w in [a, b, c] if w not in word2idx]
            print(f"    {a}:{b} :: {c}:? -> (words not in vocab: {missing})")

    # Similarity matrix for selected words
    print("\n  Similarity matrix:")
    matrix_words = ["learning", "neural", "networks", "data", "images", "language"]
    matrix_words = [w for w in matrix_words if w in word2idx]

    if len(matrix_words) >= 3:
        print(f"    {'':>12}", end="")
        for w in matrix_words:
            print(f"{w:>10}", end="")
        print()

        for w1 in matrix_words:
            print(f"    {w1:>12}", end="")
            for w2 in matrix_words:
                sim = cosine_similarity_np(
                    embeddings[word2idx[w1]],
                    embeddings[word2idx[w2]]
                )
                print(f"{sim:>10.3f}", end="")
            print()

    return embeddings


# ============================================================================
# Part 6: Visualization with t-SNE
# ============================================================================

def visualize_embeddings(embeddings, word2idx, idx2word, num_words=50):
    """Visualize embeddings using t-SNE (prints ASCII scatter plot)."""
    print("\n" + "=" * 70)
    print("PART 6: EMBEDDING VISUALIZATION (t-SNE)")
    print("=" * 70)

    # Select top words
    vocab_size = len(word2idx)
    num_words = min(num_words, vocab_size)

    # Use first num_words (sorted by frequency)
    selected_indices = list(range(num_words))
    selected_embeddings = embeddings[selected_indices]
    selected_words = [idx2word[i] for i in selected_indices]

    try:
        from sklearn.manifold import TSNE

        print(f"\n  Running t-SNE on {num_words} words...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(10, num_words - 1))
        coords_2d = tsne.fit_transform(selected_embeddings)
        print("  Done.")

    except ImportError:
        print("\n  scikit-learn not available. Using random projection for demo.")
        # Simple random projection to 2D
        np.random.seed(42)
        projection = np.random.randn(embeddings.shape[1], 2)
        projection = projection / np.linalg.norm(projection, axis=0)
        coords_2d = np.dot(selected_embeddings, projection)

    # ASCII scatter plot
    print(f"\n  2D embedding visualization ({num_words} words):")

    # Normalize coordinates to grid
    width = 70
    height = 25

    x_min, x_max = coords_2d[:, 0].min(), coords_2d[:, 0].max()
    y_min, y_max = coords_2d[:, 1].min(), coords_2d[:, 1].max()

    x_range = x_max - x_min if x_max != x_min else 1
    y_range = y_max - y_min if y_max != y_min else 1

    grid_x = ((coords_2d[:, 0] - x_min) / x_range * (width - 1)).astype(int)
    grid_y = ((coords_2d[:, 1] - y_min) / y_range * (height - 1)).astype(int)

    # Create grid
    grid = [[' ' for _ in range(width)] for _ in range(height)]
    word_positions = {}

    for i in range(num_words):
        gx, gy = grid_x[i], grid_y[i]
        word = selected_words[i]
        # Only place if cell is empty (avoid overlap)
        if grid[gy][gx] == ' ':
            grid[gy][gx] = '*'
            word_positions[(gy, gx)] = word

    # Print grid
    print(f"    +{'-' * width}+")
    for row in range(height - 1, -1, -1):
        line = ''.join(grid[row])
        print(f"    |{line}|")
    print(f"    +{'-' * width}+")

    # Show word clusters
    print(f"\n  Word positions (sample):")
    shown = 0
    for (gy, gx), word in sorted(word_positions.items()):
        if shown < 20:
            print(f"    ({gx:>3}, {gy:>3}) {word}")
            shown += 1

    # Group nearby words
    print(f"\n  Nearby word clusters (Euclidean distance in 2D):")
    from itertools import combinations

    close_pairs = []
    for i, j in combinations(range(num_words), 2):
        dist = np.linalg.norm(coords_2d[i] - coords_2d[j])
        close_pairs.append((dist, selected_words[i], selected_words[j]))

    close_pairs.sort()
    print(f"  Closest pairs:")
    for dist, w1, w2 in close_pairs[:10]:
        print(f"    {w1:<15} <-> {w2:<15} (dist: {dist:.3f})")


# ============================================================================
# Part 7: Embedding Quality Evaluation
# ============================================================================

def evaluate_embeddings(embeddings, word2idx, idx2word):
    """Evaluate embedding quality with intrinsic tests."""
    print("\n" + "=" * 70)
    print("PART 7: EMBEDDING QUALITY EVALUATION")
    print("=" * 70)

    # Test 1: Semantic grouping
    print("\n  Test 1: Semantic grouping")
    groups = {
        "learning_types": ["supervised", "unsupervised", "reinforcement", "transfer"],
        "architectures": ["neural", "convolutional", "recurrent", "transformer"],
        "training": ["training", "optimization", "gradient", "backpropagation"],
        "applications": ["language", "vision", "images", "text"],
    }

    for group_name, words in groups.items():
        available = [w for w in words if w in word2idx]
        if len(available) >= 2:
            # Compute average within-group similarity
            sims = []
            for i in range(len(available)):
                for j in range(i + 1, len(available)):
                    sim = cosine_similarity_np(
                        embeddings[word2idx[available[i]]],
                        embeddings[word2idx[available[j]]]
                    )
                    sims.append(sim)
            avg_sim = np.mean(sims) if sims else 0
            print(f"    {group_name:<20} avg similarity: {avg_sim:.3f}  ({', '.join(available)})")

    # Test 2: Nearest neighbor accuracy
    print("\n  Test 2: Expected nearest neighbors")
    expected_neighbors = [
        ("neural", "networks"),
        ("machine", "learning"),
        ("deep", "learning"),
        ("gradient", "descent"),
        ("training", "data"),
    ]

    correct = 0
    total = 0
    for word, expected in expected_neighbors:
        if word in word2idx and expected in word2idx:
            similar = find_similar(word, embeddings, word2idx, idx2word, top_k=5)
            top_words = [w for w, _ in similar]
            found = expected in top_words
            correct += int(found)
            total += 1
            status = "PASS" if found else "FAIL"
            print(f"    {word} -> {expected}?  [{status}]  Top 5: {', '.join(top_words[:5])}")

    if total > 0:
        print(f"\n    Nearest neighbor accuracy: {correct}/{total} ({100*correct/total:.0f}%)")

    # Test 3: Embedding statistics
    print(f"\n  Test 3: Embedding statistics")
    norms = np.linalg.norm(embeddings, axis=1)
    print(f"    Norm - mean: {norms.mean():.3f}, std: {norms.std():.3f}")
    print(f"    Norm - min: {norms.min():.3f}, max: {norms.max():.3f}")

    # Average similarity (should be near 0 for good embeddings)
    random_pairs = [(random.randint(0, len(word2idx)-1), random.randint(0, len(word2idx)-1))
                    for _ in range(100)]
    avg_random_sim = np.mean([
        cosine_similarity_np(embeddings[i], embeddings[j])
        for i, j in random_pairs if i != j
    ])
    print(f"    Average random pair similarity: {avg_random_sim:.3f} (should be ~0)")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("WORD2VEC FROM SCRATCH")
    print("=" * 70)
    print("Skip-gram with negative sampling, implemented in PyTorch.\n")

    # Part 1: Preprocessing
    tokens, word2idx, idx2word, counts = demo_preprocessing()

    # Part 2: Skip-gram pairs
    pairs, noise_dist = demo_skipgram_pairs(tokens, word2idx, idx2word)

    # Part 3: Model architecture
    demo_model()

    # Part 4: Training
    model, loss_history = train_word2vec(
        tokens, word2idx, idx2word, counts,
        embedding_dim=64,
        num_negatives=5,
        window_size=3,
        num_epochs=30,
        batch_size=256,
        learning_rate=0.003,
    )

    # Part 5: Similarity and analogies
    embeddings = demo_similarity_analogies(model, word2idx, idx2word)

    # Part 6: Visualization
    visualize_embeddings(embeddings, word2idx, idx2word, num_words=40)

    # Part 7: Evaluation
    evaluate_embeddings(embeddings, word2idx, idx2word)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
1. Word2Vec learns word embeddings from co-occurrence patterns.
2. Skip-gram predicts context words from center words.
3. Negative sampling makes training efficient (O(k) vs O(V)).
4. The learned vectors capture semantic relationships.
5. Vector arithmetic enables word analogies: king - man + woman = queen.
6. Small corpus = limited quality; scale corpus for better embeddings.
7. Modern models (BERT, GPT) use contextual embeddings that improve on Word2Vec.
""")
