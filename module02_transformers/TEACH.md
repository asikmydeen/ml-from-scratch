# Module 02: Transformers — Teaching Guide & Podcast Script

> **Your audience**: Anyone who completed Module 01 (Foundations). They understand gradient descent, backpropagation, neural networks, tensors, and PyTorch basics.
> **Your goal**: By the end, they should understand how GPT and BERT work — not vaguely, but well enough to build one from scratch.
> **Time**: ~60 minutes if teaching live, or 7 podcast episodes of ~8 minutes each.

---

## The Coffee Shop Pitch (2 minutes)

*Use this when someone asks "So how does ChatGPT actually work?"*

> You know how when you read a sentence, your brain doesn't just process words left to right like a typewriter? You jump around. When you read "The cat sat on the mat because it was tired," your brain instantly connects "it" back to "cat" — skipping over everything in between.
>
> That is basically what a **transformer** does. It is a machine that reads a whole sentence at once and figures out which words are important to which other words. The trick is called **attention** — every word gets to "look at" every other word and decide: "Are you relevant to me?"
>
> Here is the full recipe for something like ChatGPT:
>
> 1. Turn words into lists of numbers (embeddings) so the computer can work with them.
> 2. Stamp each word with its position in the sentence, because otherwise "dog bites man" and "man bites dog" look identical.
> 3. Let every word ask every other word "Are you relevant to me?" and gather information accordingly (attention).
> 4. Do this with multiple "perspectives" at once, because language has many types of relationships happening simultaneously (multi-head attention).
> 5. Wrap that in a repeating block with a few stabilization tricks, and stack 12-96 of those blocks on top of each other.
> 6. Train the whole thing by asking it to predict the next word in billions of sentences.
>
> That is it. No magic. No consciousness. Just words looking at other words, stacked deep, trained long.

---

## Episode 1: Words Become Numbers (Step 01 — Word Embeddings)

### The Story

In Module 01, our inputs were already numbers — pixel values, test scores, simple data points. But language is made of words. And computers do not understand words. So the very first question in all of language AI is: how do you turn "cat" into something a neural network can process?

The naive approach is to give every word an arbitrary number. Cat = 1, dog = 2, airplane = 3. But that is terrible — it implies dog is somehow "between" cat and airplane. A slightly better approach is one-hot encoding: each word gets a vector with a 1 in its slot and 0s everywhere else. But with 50,000 words, you get 50,000-dimensional vectors that are almost entirely zeros. And "cat" is just as different from "dog" as from "quantum_mechanics."

The real solution: **word embeddings**. Each word gets a small, dense list of numbers — maybe 128 numbers — that capture what the word *means*. These numbers are not hand-coded. They are **learned** by the neural network. After training, "cat" and "dog" end up with similar numbers because they appear in similar contexts. "Cat" and "airplane" end up far apart.

### The Key Ideas to Teach

**Idea 1: An embedding is just a lookup table**

> Imagine a massive spreadsheet. Each row is a word in the English language — 50,000 rows. Each row has 128 columns filled with numbers. When the model sees the word "cat," it goes to row 4,217 (or wherever "cat" is) and grabs that row of 128 numbers. That IS the embedding.
>
> In PyTorch, this is literally `nn.Embedding(50000, 128)` — a table with 50,000 rows and 128 columns. Looking up a word is just selecting a row. Nothing fancier than a spreadsheet lookup.

**Idea 2: Similar words end up with similar numbers**

> Think of it like GPS coordinates for meaning. "Cat" and "dog" are both animals, so they end up at nearby coordinates — maybe cat is at (0.2, -0.4, 0.7) and dog is at (0.3, -0.3, 0.6). "Airplane" is in a completely different neighborhood: (-0.8, 0.2, -0.1).
>
> Nobody programs this. The network discovers it because words that appear in similar sentences ("The ___ sat on the mat" could be cat or dog, but probably not airplane) develop similar coordinates. This is called the distributional hypothesis: words that hang out in similar contexts have similar meanings.

**Idea 3: You can do math on meanings**

> This is the coolest part. Once words are numbers, you can do arithmetic on them. Famously: king - man + woman = queen. Take the "king" coordinates, subtract the "man" direction, add the "woman" direction, and the closest word to where you land is "queen."
>
> Or: Paris - France + Italy = Rome. The model learned that the relationship between Paris and France is "capital of," and it can apply that same relationship to Italy.
>
> Nobody told the model about capitals or gender. It figured out these relationships because they helped it predict context words better during training.

**Idea 4: Dimension = how much nuance you can capture**

> Why 128 numbers instead of 10 or 10,000? More dimensions means more room to capture subtle differences. With 10 dimensions, you might only distinguish "animal vs vehicle vs food." With 128, you can capture "domestic pet vs wild animal vs farm animal" and "small vs large" and "commonly feared vs commonly loved." BERT uses 768 dimensions. GPT-3 uses 12,288. More nuance needs more numbers.

### If Someone Asks...

**"How is this different from a dictionary?"**
> A dictionary gives you a definition in words. An embedding gives you a position in a mathematical space. The advantage is that positions let you compute — you can measure distance (how similar are two words?), do arithmetic (king - man + woman), and feed the result directly into a neural network. You cannot do math on dictionary definitions.

**"Do the individual numbers mean anything?"**
> Not in a human-interpretable way. Dimension 47 does not mean "animal-ness." The meaning is in the pattern of all 128 numbers together, like how the meaning of a GPS coordinate is in the combination of latitude and longitude, not in either number alone. Researchers have found some dimensions that roughly correspond to concepts, but mostly they are abstract features the network invented.

**"What about words the model has never seen?"**
> Modern models do not actually embed whole words — they embed "tokens," which are pieces of words. The word "unhappiness" might become ["un", "happi", "ness"]. This way, the model can handle any word, even made-up ones, by combining pieces it knows. But the idea is identical: each token gets an embedding vector.

### Teaching Tip
Show the cosine similarity demo. Print the similarity between "cat" and "dog" (high), "cat" and "car" (low), "cat" and "kitten" (very high). Then show the vector arithmetic: king - man + woman. Even with a small training corpus, the clustering is visible and makes the concept click instantly.

### Transition
> "Great — so now every word is a list of numbers that captures its meaning. But here is a problem: the sentence 'dog bites man' and 'man bites dog' have the exact same words with the exact same embeddings. How does the model know the difference? It needs to know where each word IS. That is positional encoding."

---

## Episode 2: Where Are You in the Sentence? (Step 02 — Positional Encoding)

### The Story

Here is a weird fact about transformers: they process all words at the same time, in parallel. That is what makes them fast. But it also means they have no sense of order. They see a bag of words, not a sequence.

Compare this to how you read aloud: word by word, left to right. A recurrent neural network (RNN) works this way — it processes one word at a time, so position is baked in. But transformers threw that away for speed. And now they need a fix.

The fix is surprisingly elegant: just add a position signal to each word's embedding. Before the word enters the network, stamp it with "I am word number 3 in this sentence." Now "dog" at position 0 is different from "dog" at position 5, even though the word embedding is the same.

### The Key Ideas to Teach

**Idea 1: Without position, word order is invisible**

> Imagine someone hands you a bag of Scrabble tiles: D, O, G, B, I, T, E, S, M, A, N. Can you tell if the sentence is "dog bites man" or "man bites dog"? No — it is the same set of letters. That is exactly the problem transformers face without positional encoding. They see a set of word vectors, not a sequence.

**Idea 2: Sinusoidal encoding — a unique fingerprint for each position**

> The original transformer paper came up with a clever trick. For each position in the sentence, generate a pattern using sine and cosine waves at different frequencies. Think of it like a clock with many hands spinning at different speeds.
>
> The slow hand (low frequency) barely moves between nearby positions — it tracks "roughly where in the sentence." The fast hand (high frequency) spins rapidly, distinguishing adjacent positions. Together, all the hands create a unique combination for every possible position — like a musical chord where each position sounds different.
>
> This is completely computed — no learning needed. Zero extra parameters. And because sine and cosine are smooth continuous functions, the model can potentially handle sentences longer than anything it saw during training.

**Idea 3: Modern approach — RoPE (rotation)**

> Most modern models like Llama and Gemma use a different trick called Rotary Position Embedding. Instead of adding a position signal to the word vector, they *rotate* the vector by an angle that depends on its position.
>
> Think of it this way: imagine each word vector is an arrow on a compass. RoPE says "if you are word number 3, rotate your arrow 30 degrees. If you are word number 7, rotate it 70 degrees." Now when two words compare themselves (during attention), the angle between their arrows tells the model how far apart they are. Word 3 and word 5 always have the same angular difference regardless of where they appear in the sentence.
>
> The key property: attention between two words depends only on their *relative* distance, not their absolute positions. This is more natural — "the word right before me" is the same relationship whether you are at position 10 or position 1,000.

**Idea 4: How it is injected**

> For sinusoidal encoding and learned position embeddings: just add the position vector to the word embedding. The word "cat" at position 3 becomes: embedding("cat") + position(3). Simple element-wise addition.
>
> For RoPE: the rotation is applied later, inside the attention mechanism, to the query and key vectors. Same goal, different injection point.

### If Someone Asks...

**"Why not just concatenate position instead of adding it?"**
> You could, but adding is simpler and works just as well. Adding lets the model learn to separate position from meaning in the same dimensions — it shares the representational space. Concatenation would double the dimension, which increases computation. In practice, addition works great.

**"Can the model handle really long documents?"**
> This is actually one of the big challenges in the field. Sinusoidal encoding theoretically generalizes to any length, but the model may not have learned patterns at those lengths. RoPE handles long sequences better because it encodes relative position. Still, there is a hard limit on the sequence length the model can process at once — the "context window." Extending this is an active area of research.

**"Does position matter more for some words than others?"**
> The model figures this out through training. Function words like "the" or "is" might rely heavily on position (they mean different things in different sentence positions). Content words like "cat" might rely more on the embedding. The model learns to use the combined signal appropriately.

### Teaching Tip
Visualize the sinusoidal encoding patterns. Show how position 0 and position 1 have slightly different patterns, while position 0 and position 100 have very different patterns. The visual makes the "unique fingerprint" idea tangible. If you can show the pattern as a heatmap, even better — it looks like a barcode, and every position has a distinct barcode.

### Transition
> "Now every word knows what it means (embedding) and where it sits (position). But here is the real question: how does a model figure out that 'it' in 'The cat sat on the mat because it was tired' refers to 'cat'? How does one word know to look at another word? That is attention — the single most important idea in modern AI."

---

## Episode 3: The Attention Mechanism (Step 03 — Self-Attention)

### The Story

This is the big one. If you understand attention, you understand transformers. Everything before this was setup. Everything after builds on this. Self-attention is the beating heart of GPT, BERT, Claude, and every large language model.

The idea: every word in a sentence should be able to "look at" every other word and gather relevant information. When you process the word "it" in "The cat sat on the mat because it was tired," you need to look back at "cat" to know what "it" refers to. When you process "tired," you need to connect it to "cat" to know who is tired. Attention makes this possible.

### The Key Ideas to Teach

**Idea 1: The library analogy**

> Imagine you walk into a library with a question (your Query). Each book on the shelf has a label (its Key) and contents (its Value).
>
> You compare your question to every label. Most labels do not match — those books score low. A few labels match well — those score high. Then you pull information from the matching books, weighted by how well they matched. A perfect match means you take a lot from that book. A partial match means you take a little. No match means you ignore it.
>
> In self-attention, every word is simultaneously a visitor (it has a Query) AND a book (it has a Key and Value). Every word asks "who is relevant to me?" and every word answers "here is what I contain."

**Idea 2: Query, Key, Value — the three roles**

> Each word's embedding gets transformed into three different vectors using three different weight matrices:
>
> - **Query**: "What am I looking for?" — This is the word's question.
> - **Key**: "What do I have to offer?" — This is the word's label.
> - **Value**: "Here is my actual information." — This is the content the word carries.
>
> The Query and Key are used to compute a match score. The Value is the actual information that gets passed along. Think of the Query as "I need a subject noun," the Key as "I am a noun," and the Value as the actual meaning content of that noun.
>
> All three are computed from the same input embedding, just through different learned projections. The network learns what kinds of questions to ask, what kinds of labels to create, and what information to carry.

**Idea 3: The score-weight-aggregate pipeline**

> Step 1: Score. Compare every Query to every Key using a dot product. High dot product means the query and key point in similar directions — they match. This gives you a grid of scores: how much does word 1 care about word 2? How much does word 3 care about word 1? Every pair gets a score.
>
> Step 2: Normalize. Run softmax on each row of scores so they sum to 1. Now they are weights — percentages of attention. Word "it" might give 60% attention to "cat," 20% to "tired," and small amounts to everything else.
>
> Step 3: Aggregate. For each word, take a weighted average of all the Value vectors, using the attention weights. Word "it" gets an output that is mostly the Value of "cat" (because it attended there the most), mixed with small amounts from other words.
>
> That is the entire mechanism. Score, normalize, aggregate.

**Idea 4: Scaling — why divide by the square root**

> There is one detail people always ask about. Before the softmax, the scores are divided by the square root of the dimension. Why?
>
> Think of it this way: if you have longer vectors, their dot products naturally produce bigger numbers. A dot product of two 64-dimensional vectors will tend to be larger than one between two 8-dimensional vectors, just because there are more terms being added up. Big numbers make softmax extreme — it pushes almost everything to 0 or 1, with no middle ground.
>
> Dividing by the square root of the dimension brings the numbers back to a reasonable range, so softmax can produce nuanced weights (60% here, 30% there, 10% elsewhere) instead of all-or-nothing weights (100% here, 0% everywhere else).

**Idea 5: Causal masking — no peeking at the future**

> In a language model like GPT, when predicting the next word, you cannot look ahead. You must predict word 5 using only words 1-4, not word 6.
>
> This is enforced with a mask. Before softmax, all scores for future positions are set to negative infinity. Negative infinity through softmax becomes zero — meaning zero attention to future words. The mask looks like a staircase: word 1 sees only itself, word 2 sees words 1-2, word 3 sees words 1-3, and so on.
>
> Without this mask, the model would cheat during training by looking at the answer it is supposed to predict.

### If Someone Asks...

**"Why not just use a fixed attention pattern?"**
> Because the right pattern depends on the content. In "The cat sat" versus "The policy sat," the word "sat" should attend differently — "cat" is a normal subject, but "policy" sitting is metaphorical and might need different context. Learned attention adapts to each input. A fixed pattern would be one-size-fits-all and miss these nuances.

**"Is this really how humans pay attention?"**
> Not exactly, but the analogy is useful. Human attention is selective — you focus on one or two things. Self-attention is more like attending to everything at once with varying intensity. It is closer to how you might skim a page, noticing some words strongly and others peripherally, rather than the focused-spotlight kind of attention.

**"Why three separate projections (Q, K, V)? Why not just use the embedding directly?"**
> If you used the raw embedding for everything, the word would be asking about itself, advertising itself, and carrying information in the same way. Separate projections let the model create specialized versions: "As a query, I am looking for nouns" is different from "As a key, I advertise that I am a verb." The three projections let the model learn different roles for the same word.

**"What is the attention formula people always cite?"**
> `softmax(Q times K-transpose divided by square root of d) times V.` That is the entire mechanism in one line. Q times K-transpose gives the scores. Divide by square root of d for scaling. Softmax normalizes to weights. Multiply by V to get the weighted output. Every transformer uses this exact formula.

### Teaching Tip
Show the attention weight matrix. Run the code on "The cat sat on the mat because it was tired" and print which words "it" attends to. When students see that "it" gives high weight to "cat," the concept clicks. If you can show this as a heatmap grid, even better — the bright spots in the matrix ARE the model's understanding of which words relate to which.

### Transition
> "One attention head gives us one way of relating words. But language has many simultaneous relationships — syntax, meaning, coreference, modification. Trying to capture all of that with a single attention pattern is like trying to capture a symphony with one microphone. You need multiple perspectives. That is multi-head attention."

---

## Episode 4: Multiple Perspectives at Once (Step 04 — Multi-Head Attention)

### The Story

A single attention head is powerful, but it has a fundamental limitation: it learns ONE way of relating words. Maybe it learns that pronouns attend to their referents. Or maybe it learns that verbs attend to their subjects. But it cannot do both at the same time — it produces one set of attention weights, one pattern.

Language is layered. In a single sentence, there are syntactic relationships (subject-verb-object), semantic relationships (who did what to whom), positional relationships (this word is near that one), and referential relationships (this pronoun means that noun) — all simultaneously. A single attention head has to pick one.

Multi-head attention runs multiple attention heads in parallel, each with its own Q/K/V projections. Each head can learn a different "perspective" on the sentence. One head might track syntax, another tracks coreference, another focuses on nearby words. After they all compute their outputs, the results are stitched together.

### The Key Ideas to Teach

**Idea 1: The committee analogy**

> Imagine you are a CEO reading a business report. You could read it yourself and form one opinion. Or you could send it to a committee of specialists: a finance expert focuses on the numbers, a legal expert focuses on compliance language, an HR expert focuses on people-related content, and a strategy expert focuses on market positioning.
>
> Each expert reads the same report but pays attention to different things. Afterward, you combine their insights into a comprehensive understanding.
>
> Multi-head attention works the same way. Each "head" is a specialist that reads the same sentence but attends to different relationships. Head 1 might learn "which word is the subject of which verb?" Head 2 might learn "which adjective modifies which noun?" Head 3 might learn "which pronoun refers to which entity?"

**Idea 2: Same cost, more power**

> Here is the elegant trick: we do not multiply the computation by the number of heads. We SPLIT it.
>
> If the model dimension is 512 and we use 8 heads, each head works with 64 dimensions (512 divided by 8). Each head does its own Q/K/V projections in this smaller space, computes attention, and produces a 64-dimensional output. Then we concatenate all 8 outputs to get back to 512 dimensions and apply one final projection.
>
> Total parameters: roughly the same as a single attention head using the full 512 dimensions. But the 8-head version is significantly more powerful because it captures 8 different relationship patterns instead of 1.

**Idea 3: What heads actually learn**

> Researchers have peeked inside trained transformers to see what different heads do. The findings are fascinating:
>
> - Some heads are "positional" — they mostly attend to the previous word or the next word.
> - Some heads are "syntactic" — they connect subjects to verbs, even across long distances.
> - Some heads are "rare word" detectors — they pay extra attention to unusual or important words.
> - Some heads attend to the beginning of the sentence (useful for classification).
>
> Nobody programs this specialization. It emerges from training, the same way word embedding relationships emerge from training. The network discovers that having specialized heads helps it predict the next word better.

**Idea 4: The reshape trick**

> In practice, nobody loops over heads one at a time. That would be slow. Instead, we do one big matrix multiplication that computes all heads at once, then reshape the result to separate the heads.
>
> Think of it as: instead of 8 small spreadsheets (one per head), we use one big spreadsheet and then slice it into 8 sections. Same data, same result, but the big spreadsheet operation is much faster on a GPU because it is one operation instead of 8.

### If Someone Asks...

**"How many heads is the right number?"**
> It depends on the model size. BERT uses 12 heads with 768 dimensions (64 per head). GPT-3 uses 96 heads with 12,288 dimensions (128 per head). The per-head dimension should not be too small — below 32 or so, each head does not have enough room to learn anything useful. 64 is a common sweet spot.

**"Can you remove heads after training?"**
> Yes, and researchers have done this. It turns out many heads are redundant — you can prune a significant fraction without much quality loss. This is called "head pruning" and it is one way to make models smaller and faster. But during training, having extra heads gives the optimizer more paths to find good solutions.

**"Does each head see the same input?"**
> Yes — every head receives the same input embeddings. The difference is in the weight matrices: each head has its own W_Q, W_K, and W_V, so it transforms the input differently. Same input, different lenses.

### Teaching Tip
If you can visualize attention patterns, show the same sentence through different heads. Head 1 might show a diagonal pattern (attending to nearby words). Head 2 might show columns (every word attends to one important word). Head 3 might show something completely different. The visual diversity makes the "multiple perspectives" concept concrete.

### Transition
> "We now have a powerful attention mechanism with multiple heads. But attention alone is not enough. We need a few more ingredients to make a complete, stackable building block: a feed-forward network to process the information each word gathered, residual connections so gradients can flow through deep stacks, and layer normalization to keep things stable. Put them all together and you get the transformer block — the Lego brick that all of modern AI is built from."

---

## Episode 5: The Building Block (Step 05 — The Transformer Block)

### The Story

At this point you have the most important piece — multi-head attention. But if you just stacked attention layers on top of each other, two things would go wrong. First, the numbers would explode or collapse after a few layers. Second, the gradients would vanish during training, making it impossible to update the early layers.

The transformer block solves both problems by wrapping attention in a clean, repeatable structure. Think of it as a shipping container for computation — standardized, stackable, and self-contained. Every transformer model — GPT-2 (12 blocks), GPT-3 (96 blocks), Llama 3 (80 blocks) — is just a stack of these identical blocks.

### The Key Ideas to Teach

**Idea 1: The transformer block has four parts**

> Picture an assembly line with four stations:
>
> **Station 1: Layer Normalization** — Standardize the incoming values so they are in a healthy range. Like adjusting the brightness and contrast of a photo before editing it. Without this, values would drift higher and higher (or lower and lower) with each block.
>
> **Station 2: Multi-Head Attention** — Each word looks at every other word and gathers relevant information. This is the part you already understand from Episodes 3-4.
>
> **Station 3: Layer Normalization + Feed-Forward Network** — Each word processes the information it just gathered through a small two-layer neural network. This acts like a memory bank — the first layer asks "do I recognize this pattern?" and the second layer outputs stored knowledge. Research suggests this is where factual knowledge lives ("Paris is the capital of France").
>
> **Station 4: Residual Connections** — After each of the two main operations (attention and feed-forward), the original input is added back to the output. This is the crucial trick that makes deep stacking possible.

**Idea 2: Residual connections — the highway for gradients**

> This is deceptively simple but critically important. After each operation, you add the original input back:
>
> `output = input + operation(input)`
>
> Instead of just: `output = operation(input)`
>
> Why? Imagine a 96-layer network. A gradient at the bottom has to pass through all 96 layers to reach the top. If each layer slightly shrinks the gradient (even by 1%), after 96 layers the gradient is practically zero. The early layers never learn.
>
> The residual connection creates a shortcut — a highway that bypasses the layer entirely. Gradients can flow straight through the addition, untouched. Even if the layer's own gradient is small, the shortcut carries the signal through.
>
> It is like a river with side channels. The main river (the residual) always flows. Each dam (each layer) can divert and process some of the water, but the main flow continues regardless. Without the main channel, the river would dry up after a few dams.

**Idea 3: Layer normalization — keeping the numbers sane**

> Every time values pass through a layer, they can drift — getting bigger, smaller, or more variable. Layer normalization resets them at each block: subtract the mean, divide by the standard deviation, then apply a learnable scale and shift.
>
> Think of it like recalibrating a scale before each measurement. If the scale slowly drifts, your measurements become unreliable. Recalibrating at each step keeps things accurate.
>
> Modern models put the normalization *before* each sublayer (pre-norm), not after (post-norm). This was a practical discovery — pre-norm trains more stably and is what GPT-2, Llama, and most current models use.

**Idea 4: The feed-forward network — the knowledge bank**

> After attention gathers context, each word passes through a two-layer neural network: expand to 4x the dimension, apply a nonlinearity, then compress back. This is applied to each word independently — no cross-word interaction.
>
> Why expand and compress? The expansion creates a large intermediate space where the model can activate different "memory cells." Researchers have found that specific neurons in this layer correspond to specific facts. Neuron 4,217 might fire when the input looks like a "capital city" pattern, and the output projection retrieves "Paris" or "Berlin" accordingly.
>
> Attention is how words talk to each other. The FFN is how each word consults its internal knowledge base.

**Idea 5: Same shape in, same shape out — stackability**

> The most important engineering property: the input and output of a transformer block have exactly the same dimensions. A batch of 32 sequences, each 100 words long, each word a 512-dimensional vector goes in — and the exact same shape comes out.
>
> This means you can stack blocks like Lego bricks. Feed the output of block 1 into block 2, block 2 into block 3, all the way to block 96. No adapters, no reshaping. This modular design is why the architecture scales so well.

### If Someone Asks...

**"Why does the feed-forward network expand to 4x and then shrink back?"**
> The expansion creates a larger "workspace." More dimensions mean more patterns the model can match and more knowledge it can store. The compression brings it back to the standard size for the next block. The 4x ratio is a convention from the original transformer paper — it is not magic, and some models use different ratios (Llama 2 uses roughly 2.7x). But 4x is the most common.

**"What happens if I remove the residual connections?"**
> The model becomes nearly impossible to train beyond a few layers. This is a fun experiment to run — pass random data through 12 blocks without residuals and watch the output either explode to infinity or collapse to zero. Add residuals back and the output stays perfectly stable. That one line of code (`output = input + layer(input)`) is the difference between trainable and untrainable.

**"How much of the model's parameters are in attention vs the feed-forward network?"**
> Roughly two-thirds of each block's parameters are in the feed-forward network. For GPT-2 with d_model=768 and d_ff=3072: attention has about 2.4 million parameters per block, while the FFN has about 4.7 million. The FFN is the bigger component. This makes sense — it is the knowledge storage, and knowledge takes space.

### Teaching Tip
The best demo is a before-and-after experiment. Pass random data through 12 stacked blocks. First, show it WITH residual connections and normalization — output values stay in a nice range. Then remove residuals — values explode. Then remove normalization — values drift. Students can see exactly why each component matters, not just hear about it.

### Transition
> "We have the complete building block. Now let us do something with it — let us build a working language model. We will stack these blocks, train on Shakespeare's text, and generate new text. This is not a toy — it is the exact same architecture as ChatGPT, just smaller. That is Episode 6: building a mini GPT."

---

## Episode 6: Building Mini GPT (Step 06 — Build a Mini GPT)

### The Story

This is the payoff episode. Every concept from Episodes 1-5 connects into a working system that generates text. We are building a GPT — a Generative Pre-trained Transformer. Character-level, trained on Shakespeare, about 800,000 parameters. Small enough to train on a laptop in minutes. But it is the REAL architecture. The same structure as GPT-4, just a million times smaller.

### The Key Ideas to Teach

**Idea 1: The full pipeline**

> Here is the complete journey of a piece of text through a GPT:
>
> 1. Characters go in: "To be or n"
> 2. Each character gets converted to a number (token ID): [52, 79, 1, 66, ...]
> 3. Each token ID gets looked up in the embedding table to get a vector (Episode 1)
> 4. A position signal is added to each vector (Episode 2)
> 5. The vectors pass through a stack of transformer blocks, where attention and feed-forward networks process them (Episodes 3-5)
> 6. The final vectors are projected to a probability distribution over all possible next characters
> 7. We sample from that distribution: "o" (predicting "not")
>
> That is the entire forward pass of a language model. Input text, output probability of the next character.

**Idea 2: Next-token prediction — the only training signal**

> The training is shockingly simple: given some text, predict the next character at every position. That is the ONLY thing the model learns to do.
>
> If the input is "To be or no," the targets are "o be or not" — just shifted by one. At every position, the model predicts what comes next, compares to the actual answer, and adjusts its weights to be more accurate.
>
> From this one simple objective — predict the next character — the model learns spelling (which letters follow which), word boundaries (spaces tend to come after certain patterns), grammar (subjects tend to precede verbs), and even some meaning (characters that form emotional words tend to appear in emotional contexts).
>
> This is why language models are so remarkable. The training signal is trivially simple, but what the model must learn to do it well is incredibly deep.

**Idea 3: Temperature — the creativity dial**

> When generating text, the model outputs a probability for each possible next character. You could always pick the most likely one (greedy), but that produces boring, repetitive text. Instead, you sample randomly from the distribution.
>
> Temperature controls how random the sampling is. Think of it as a confidence dial:
>
> - Low temperature (0.1): The model is very conservative. It picks the most likely character almost every time. Output is predictable and repetitive but grammatically safe.
> - Temperature 1.0: Balanced. The model follows the learned probabilities naturally. Good mix of coherence and variety.
> - High temperature (2.0): The model takes risks. It gives more chance to unlikely characters. Output is creative but can go off the rails.
>
> It is like asking someone to tell a story. At low temperature, they stick to cliches. At medium, they are creative but coherent. At high temperature, they are improvising jazz — exciting but occasionally nonsensical.

**Idea 4: Watching the model learn**

> The most satisfying part is watching the generated text improve during training:
>
> - Step 0 (random weights): "kJf 8x!Qm..." — pure noise.
> - Step 1,000: "the and the..." — it learned that spaces exist and "the" is common.
> - Step 5,000: "the lord of his..." — it learned word boundaries and common words.
> - Step 10,000+: "KING: What shall I do?" — it learned character names, colons, and dialogue structure.
>
> Each stage represents the model internalizing a deeper pattern. First character frequencies, then letter combinations, then words, then sentence structure. Same data, same training objective — the model just gets progressively better at predicting the next character.

**Idea 5: This is the same thing, just smaller**

> Our model has about 800,000 parameters. GPT-2 has 117 million. GPT-3 has 175 billion. GPT-4 is rumored to have over a trillion. The architecture is IDENTICAL — embeddings, position encoding, stacked transformer blocks, output projection, next-token prediction. What changes is:
>
> - More layers (4 vs 96)
> - Bigger dimensions (128 vs 12,288)
> - Bigger vocabulary (65 characters vs 100,000 tokens)
> - More training data (1 MB of Shakespeare vs terabytes of internet text)
> - More compute (your laptop vs thousands of GPUs for months)
>
> Scale changes capability dramatically, but the fundamental architecture you just built IS the one powering the most capable AI systems in the world.

### If Someone Asks...

**"If it is just predicting the next character, how does it know anything?"**
> It does not "know" in the human sense. It has learned statistical patterns. When it produces "KING: What shall I" — it is not thinking about royalty. It has learned that after "KING:" there tend to be speech patterns, and "What shall I" is a high-probability sequence in that context. The knowledge is implicit in the weights, not explicit like a database.

**"Why character-level instead of word-level?"**
> For simplicity. Character-level means we only have ~65 possible tokens (letters, punctuation, spaces), so our model stays tiny. Real models use "subword" tokenization — breaking words into pieces like "un" + "happi" + "ness." This gives a vocabulary of 30,000-100,000 tokens, which is a better balance between vocabulary size and sequence length. But the architecture is identical regardless of what you tokenize.

**"How long does it take to train a real GPT?"**
> GPT-3 reportedly took months on thousands of GPUs. The estimated compute cost was several million dollars. GPT-4 was significantly more. Our mini GPT trains in minutes on a laptop. The ratio of scale is astounding — but the fundamental algorithm is the same predict-compare-adjust loop from Module 01.

**"Could I train this on my own data?"**
> Absolutely. Swap out the Shakespeare text file for any text you want — a book, your emails, code, recipe collections. The model will learn the patterns of whatever text you feed it. Train on Python code and it will generate Python-like code. Train on legal documents and it will generate legal-sounding text. The architecture does not care about content — it just learns patterns.

### Teaching Tip
The money shot is the generated text. Run training and show the output evolving from random noise to recognizable English to Shakespeare-ish dialogue. Show the same prompt at different training stages. Then let them play with temperature — low temperature for safe outputs, high temperature for wild ones. This interactive generation is what makes everything click: "I built this. I understand every piece. And it is generating text."

### Transition
> "We just built the GPT side of transformers — a model that reads left to right and generates text. But there is another side. What if you want to understand text instead of generate it? What if you want to classify a sentence, answer a question, or detect sentiment? For that, you need to see the whole sentence at once, not just left to right. That is BERT — and the difference from GPT is surprisingly small."

---

## Episode 7: The Other Side of the Coin (Step 07 — BERT from Scratch)

### The Story

GPT is a decoder — it reads left to right, predicting the next word. It is great at generating text. But for understanding tasks (Is this email spam? What is the sentiment of this review? Which entity does this name refer to?), you want something that can see the WHOLE sentence, not just the words before the current position.

BERT is the answer. It is an encoder — it sees all words at once, in both directions. And the surprising thing is that the architectural difference from GPT is tiny. One line of code. Remove the causal mask, and your GPT becomes something very BERT-like. The real difference is in how it is trained.

### The Key Ideas to Teach

**Idea 1: The editor vs the author**

> GPT is like an author writing a novel. They write one word at a time, left to right, never peeking ahead. Each word follows from everything before it. The author is great at producing flowing text.
>
> BERT is like an editor reviewing a manuscript. They can see the whole page at once. They look at a word and understand it from context on BOTH sides — what came before AND what comes after. The editor is great at understanding meaning but terrible at writing new text from scratch.
>
> Both read the same language. Both use the same attention mechanism. The only difference is what they can see at each step.

**Idea 2: One line of code makes the difference**

> In GPT, we apply a causal mask — a triangle that prevents each word from seeing future words. In BERT, we remove that mask. That is literally the code change:
>
> GPT attention:  Every word sees only the words before it (lower-triangular mask)
> BERT attention: Every word sees ALL words (no mask)
>
> In GPT, when processing "sat" in "The cat sat on the mat," "sat" can only see "The cat." In BERT, "sat" sees all six words. This bidirectional context is incredibly powerful for understanding — you know both that the cat did the sitting AND what it sat on.

**Idea 3: Masked Language Modeling — the training game**

> GPT trains by predicting the next word. BERT plays a different game: hide-and-seek.
>
> Take a sentence. Randomly cover up 15% of the words with a [MASK] token. Ask the model to guess the hidden words.
>
> "The cat [MASK] on the mat" — what is the hidden word? "sat" is a great guess. "slept" would also work. "Flew" would be weird. The model learns that only certain words make sense in each context.
>
> This is called Masked Language Modeling (MLM). By learning to fill in blanks using context from BOTH sides, the model develops deep understanding of language.
>
> One subtlety: of the 15% selected tokens, only 80% actually become [MASK]. 10% get replaced with a random word, and 10% stay unchanged. This prevents the model from only learning to handle the [MASK] token, since [MASK] never appears in real downstream tasks.

**Idea 4: The [CLS] token — a summary handle**

> BERT adds a special token called [CLS] at the beginning of every sentence. After passing through all the transformer blocks, the [CLS] token's output vector is treated as a summary of the entire sentence.
>
> Think of it like a reporter at a conference. The reporter (CLS) listens to every speaker (every word in the sentence) through attention, gathering information. By the end, the reporter's notes (the CLS output vector) are a summary of the whole event.
>
> For classification tasks, you take this summary vector and feed it into a small classifier: "[CLS] output vector goes into a linear layer that predicts positive or negative." The BERT layers stay frozen (or are fine-tuned slightly), and only the small classification head is trained from scratch.

**Idea 5: Pre-train once, fine-tune many times**

> BERT is first pre-trained on massive amounts of text using MLM — learning to fill in blanks. This gives it general language understanding.
>
> Then, for each specific task, you fine-tune it: add a small task-specific head (like a classification layer), and train for a few epochs on task-specific data. This is wildly efficient — the pre-trained model already understands language, so it just needs a little nudge to adapt to your specific task.
>
> Same pre-trained BERT, different heads:
> - Sentiment analysis: [CLS] vector goes to positive/negative classifier
> - Named entity recognition: each token's output goes to an entity-type classifier
> - Question answering: token outputs predict where the answer starts and ends in a passage
>
> This "pre-train, then fine-tune" paradigm changed the field. Instead of training from scratch for each task, you leverage the language understanding that BERT already has.

### If Someone Asks...

**"Which is better, BERT or GPT?"**
> Neither — they are good at different things. BERT is better at understanding tasks (classification, information extraction, question answering). GPT is better at generation tasks (writing text, completing prompts, conversation). Modern systems often combine ideas from both: encoder-decoder models like T5, or decoder-only models that are fine-tuned on instructions (like ChatGPT, which is GPT fine-tuned for conversation).

**"Why can't BERT generate text?"**
> It technically can, but badly. BERT sees the whole sentence, so it has no concept of "write the next word given only the previous ones." You could iteratively mask positions and fill them in, but the quality is much worse than GPT because BERT was not trained for sequential generation. It is like asking an editor to write a novel by filling in blanks one at a time — they can do it, but it is not their strength.

**"Is BERT still used?"**
> BERT itself has been largely superseded by newer models, but its ideas are everywhere. RoBERTa (a better-trained BERT), DeBERTa (disentangled attention BERT), and encoder-decoder models like T5 all descended from BERT. Any time you use a model for classification, named entity recognition, or information extraction, you are likely using a BERT-family model.

**"What about models that can both generate and understand?"**
> Those exist too. Encoder-decoder models like T5 and BART have a BERT-like encoder for understanding and a GPT-like decoder for generation. More recently, decoder-only models (GPT-style) have been shown to also do well on understanding tasks when they are large enough and fine-tuned appropriately. The field is converging, but the encoder/decoder distinction is still useful for understanding the architectural choices.

### Teaching Tip
Show the attention patterns side by side: GPT (triangular — each word sees only previous words) vs BERT (full — every word sees every word). That visual difference is the entire architectural distinction. Then show the MLM training in action — mask some words, show the model's predictions for the masked positions. Students will see that BERT "understands" context when it correctly predicts the hidden words.

---

## The Dinner Party Version (30 seconds)

*When someone at dinner asks "How does ChatGPT work?" and you have 30 seconds:*

> Every word gets converted into a list of numbers that represents its meaning. Then each word gets to "look at" every other word in the sentence and gather relevant information — that is called attention. This happens through multiple "lenses" at once, in a repeating block that gets stacked many times.
>
> The model learns by reading billions of sentences and trying to predict the next word. It starts out guessing randomly and gradually gets better, adjusting millions of settings along the way. After enough training, it becomes eerily good at producing the next likely word given everything before it. That is all it does — predict the next word, one word at a time. But when you do that well enough, it looks like understanding.

---

## The Job Interview Version (2 minutes)

*When an interviewer asks "Walk me through the transformer architecture":*

> A transformer processes a sequence in three stages: embedding, contextual processing through stacked blocks, and output projection.
>
> First, tokens are converted to dense vectors via a learned embedding table, and position information is injected — either through sinusoidal encoding, learned embeddings, or rotary position embeddings like RoPE.
>
> The core of the architecture is the transformer block, which is repeated N times. Each block has two sub-layers with residual connections and layer normalization:
>
> 1. **Multi-head self-attention**: Each token generates query, key, and value vectors through linear projections. Attention scores are computed as scaled dot products between queries and keys, normalized with softmax, and used to weight the values. Multiple heads run in parallel — each with its own projections — and outputs are concatenated and projected back to the model dimension. For autoregressive models, a causal mask prevents attending to future tokens.
>
> 2. **Position-wise feed-forward network**: A two-layer MLP — expand to 4x the model dimension with a nonlinearity (GELU or SiLU), then compress back. This acts as a learned knowledge store.
>
> Residual connections around each sub-layer enable training deep stacks (96+ layers), and layer normalization stabilizes activations.
>
> The two main variants: GPT-style decoders use causal masking and next-token prediction, making them natural text generators. BERT-style encoders see all tokens bidirectionally and are trained with masked language modeling, making them strong for understanding tasks. The core block is identical; the difference is masking strategy and training objective.

---

## Common Misconceptions to Address

| What people think | What is actually true |
|---|---|
| "Attention is like human attention" | Human attention is focused; self-attention attends to everything simultaneously with varying weights. It is more like peripheral vision than a spotlight. |
| "Each dimension of an embedding has a specific meaning" | Dimensions are abstract learned features. No single dimension means "animal-ness." The meaning is in the pattern across all dimensions. |
| "More attention heads = better" | More heads at the cost of smaller per-head dimensions eventually hurts. The per-head dimension matters. And many heads end up redundant after training. |
| "Transformers understand language" | They learn statistical patterns extremely well. Whether that constitutes "understanding" is a philosophical question. They can certainly perform tasks that require language understanding. |
| "BERT is outdated" | BERT-the-specific-model is older, but the encoder architecture and pre-train/fine-tune paradigm it introduced are used constantly in production for classification, NER, and retrieval tasks. |
| "GPT and BERT are completely different architectures" | They use the same transformer block. The only difference is causal masking (GPT) vs full attention (BERT) and the training objective. One line of code. |
| "The transformer was invented by Google for chatbots" | It was invented for machine translation (the original paper is "Attention Is All You Need"). Chatbots came much later. |
| "Position encoding is a minor detail" | Without it, the model literally cannot distinguish word order. "Dog bites man" and "man bites dog" become identical. It is foundational. |

---

## Module 02 Recap — What to Remember

After this module, you should be able to explain:

1. **Word embeddings** turn words into vectors where similar words are nearby. They are a learned lookup table — the foundation of all language models.
2. **Positional encoding** injects word-order information, because transformers process all words in parallel and have no inherent sense of sequence.
3. **Self-attention** lets every word look at every other word, computing relevance scores (query-key dot products) and gathering information (weighted sum of values). The formula: softmax(QK-transpose / sqrt(d)) times V.
4. **Multi-head attention** runs multiple attention patterns in parallel, each learning a different type of relationship. Same computational cost, much more expressive.
5. **The transformer block** wraps attention + feed-forward network + residual connections + layer normalization into a stackable unit. Stack N of these and you have a transformer.
6. **GPT** is a stack of transformer blocks with causal masking, trained to predict the next token. It generates text.
7. **BERT** is a stack of transformer blocks without causal masking, trained to predict masked tokens. It understands text.

Each concept builds on the previous. Embeddings feed into attention. Attention lives inside the transformer block. Blocks stack to form GPT or BERT. The entire architecture is one continuous idea.

---

## Transitions to Next Module

> "You now understand the complete transformer architecture — from how words become numbers to how GPT generates text and BERT understands it. But we built these models small and trained on tiny datasets. What happens when you scale up? When you go from 800,000 parameters to 175 billion? When you train on the entire internet instead of a Shakespeare file? And how do you take a pre-trained model and make it useful for specific tasks — following instructions, having conversations, writing code? That is the territory of fine-tuning, alignment, and scaling laws. The architecture you just learned IS the architecture of the frontier models. The next question is: how do you make it smart?"
