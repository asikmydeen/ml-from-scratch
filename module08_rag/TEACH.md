# Module 08: RAG -- Teaching Guide & Podcast Script

> **Your audience**: Anyone who understands language models (Modules 01-06) and alignment (Module 07) and wants to build real applications that answer questions from actual documents.
> **Your goal**: By the end, they should understand how to build, optimize, and evaluate a complete RAG pipeline -- not just the concept, but every component.
> **Time**: ~55 minutes if teaching live, or 7 podcast episodes of ~8 minutes each.

---

## The Coffee Shop Pitch (2 minutes)

*Use this when someone asks "How do you get ChatGPT to answer questions about my company's documents?"*

> Language models have a dirty secret: they make stuff up. Confidently. Ask about your Q3 revenue and the model will invent a number that sounds plausible. Ask about an event from last week and it'll hallucinate details because its training data stopped months ago.
>
> RAG fixes this by giving the model an open-book exam. Before the model answers, you search your documents for relevant passages and paste them into the prompt. "Here's the context -- now answer based on THIS." The model reads the passages and generates an answer grounded in real information.
>
> The pipeline has three letters and three steps. **R** for Retrieve -- search your documents for chunks related to the question. **A** for Augment -- paste those chunks into the prompt alongside the question. **G** for Generate -- let the model answer using the provided context.
>
> The trick is in the retrieval. You don't search by keywords like Google circa 2005. You convert both the question and every document chunk into lists of numbers (called embeddings) where similar meanings land near each other. "How do I fix a flat tire?" ends up near "Steps for changing a punctured tire" even though they share almost no words. You store millions of these number-lists in a vector database that can find the nearest neighbors in milliseconds.
>
> That's it. No retraining. No fine-tuning. You just give the model the right context at query time. Update a document and the answers change immediately. This is behind most production AI applications -- customer support bots, enterprise search, coding assistants, legal research tools.

---

## Episode 1: What Is RAG? (Step 01)

### The Story

Imagine you're a new employee on your first day. Your boss asks, "What was our Q3 revenue?" You have two options:

**Option A (Closed-book):** Guess based on what you remember from the interview process. Maybe you read a press release three months ago? You confidently say "$4.2 million" -- and you're wrong.

**Option B (Open-book):** Open the Q3 financial report on your laptop, find the revenue line, and say "According to the Q3 report, revenue was $3.7 million, up 12% year over year." Correct, cited, verifiable.

RAG turns every language model interaction from Option A into Option B. The model doesn't memorize your documents -- it reads them on demand.

### The Key Ideas to Teach

**Idea 1: Hallucination Is the Default, Not the Exception**

> Language models are trained to generate plausible text, not truthful text. They have no mechanism to distinguish between "I know this" and "this sounds right." They will ALWAYS produce a continuation that's statistically likely given the input.
>
> This isn't a bug to be fixed with a better model. It's fundamental to how language models work. The training objective is "predict the most likely next token," not "only say true things." RAG is the engineering solution: instead of hoping the model knows the answer, you GIVE it the answer and ask it to synthesize.

**Idea 2: Retrieve, Augment, Generate -- The Three-Step Dance**

> **Retrieve**: Search your knowledge base for document chunks related to the question. This could be a vector similarity search, a keyword search, or both. You pull back the top 3-5 most relevant chunks.
>
> **Augment**: Stuff those chunks into the prompt. The template is simple: "Here's some context. Here's the question. Answer the question using ONLY the provided context. If the answer isn't in the context, say you don't know."
>
> **Generate**: The language model reads everything and produces an answer. Because the relevant information is right there in the prompt, the model has what it needs to answer correctly. And the instruction to say "I don't know" gives it explicit permission to decline instead of hallucinating.
>
> Each step can go wrong independently. Bad retrieval = wrong documents = wrong answer. Bad augmentation = poorly formatted prompt = confused model. Bad generation = hallucination despite good context. Debugging RAG means figuring out WHICH step failed.

**Idea 3: RAG vs Fine-Tuning -- Two Different Tools**

> RAG is for facts. Fine-tuning is for behavior.
>
> Want the model to know about your company's products? RAG -- add the product docs as context. Want the model to write in your company's specific tone? Fine-tuning -- train on examples of your company's writing style. Want the model to cite sources? RAG. Want it to always output JSON? Fine-tuning.
>
> The killer advantage of RAG: you can update knowledge in minutes by changing documents. Fine-tuning requires retraining (hours or days). RAG also gives you source attribution -- you know exactly which document the answer came from. With fine-tuning, the knowledge is baked into the weights and there's no way to trace it.

### If Someone Asks...

**"Doesn't the model already know most things?"**
> It knows what was in its training data, which has a cutoff date. It doesn't know anything that happened after training. It doesn't know your private documents. It doesn't know internal data. And even for things it "knows," it might have learned conflicting information from different sources and not know which is correct. RAG grounds the answer in a specific, authoritative source.

**"Can't I just put all my documents in the prompt?"**
> Context windows are limited -- even 128K tokens is only about 200 pages. If you have thousands of documents, they won't fit. And even if they did, cramming irrelevant text into the prompt actually hurts quality. RAG retrieves only the RELEVANT chunks, keeping the context focused and the answers precise.

**"Where is RAG used in real products?"**
> Everywhere. Customer support chatbots that answer from your help docs. Enterprise search over internal documents. Legal research tools that search case law. Medical QA systems that cite medical literature. Coding assistants that search documentation. Perplexity (the search engine) is essentially RAG over the internet. If an LLM application needs to answer factual questions, it's almost certainly using RAG.

### Teaching Tip
Do the before-and-after demo. Ask the same question with and without context in the prompt. Without: the model confabulates. With: it gives an accurate, cited answer. That one comparison teaches RAG better than any diagram.

---

## Episode 2: Text Chunking -- Breaking Documents Into Useful Pieces (Step 02)

### The Story

You have a 50-page technical manual. A user asks: "What's the maximum operating temperature?" The answer is in one paragraph on page 37. You can't embed the whole manual as one unit (it's too big) and you can't send all 50 pages as context (wastes token budget). You need to break it into pieces so you can find and retrieve just the paragraph that matters.

But HOW you break it matters enormously. Imagine chopping a cookbook in half mid-sentence: "Preheat the oven to" | "375 degrees." Neither half is useful alone. Chunking is the art of cutting documents into pieces that are individually meaningful, appropriately sized, and self-contained enough to be useful without the surrounding context.

### The Key Ideas to Teach

**Idea 1: Goldilocks Chunks -- Not Too Big, Not Too Small**

> Too small (50 tokens): "Paris" -- relevant, but you've lost "the capital of France" from the sentence. The chunk is so tiny it has no context. Retrieved alone, it's useless.
>
> Too big (2000 tokens): An entire chapter on European geography. Sure, it contains the answer, but it also contains paragraphs about London, Berlin, Madrid, and Rome. The embedding for this chunk is an average of everything in it -- diluted, not precisely matching anything.
>
> Just right (200-500 tokens): A paragraph or two that's self-contained and focused on one topic. "Paris is the capital of France, located in the north-central part of the country along the Seine River. With a population of..." Precise enough to match the query, complete enough to be useful.
>
> The sweet spot depends on your documents and your use case. Dense technical docs benefit from smaller chunks. Narrative text benefits from larger ones. The only way to know is to test.

**Idea 2: Five Ways to Split**

> **Fixed-size**: Chop every N characters. Simple, predictable, but dumb -- it'll split mid-sentence, mid-word even. Best for structured data where boundaries don't matter much.
>
> **Sentence-based**: Split on sentence boundaries (periods, question marks). Respects the natural unit of meaning, but sentences vary wildly in length -- some chunks might be 10 words, others 200.
>
> **Paragraph-based**: Split on double newlines. Great for well-structured documents with clear paragraph breaks. Terrible for documents without them.
>
> **Recursive**: The smart default. Try to split on paragraphs first. If a chunk is still too big, split on sentences. Still too big? Split on words. This preserves the largest natural boundaries possible while guaranteeing chunks stay under the size limit. LangChain uses this as its default splitter.
>
> **Semantic**: Use embedding similarity between adjacent sentences. When similarity drops sharply (topic change), that's a split point. The smartest approach but also the slowest and most complex.

**Idea 3: Overlap Saves Context at Boundaries**

> No matter how you split, information at chunk boundaries gets orphaned. The sentence that connects two paragraphs might be critical context for both.
>
> The fix: overlap. If your chunks are 500 characters, make the last 50 characters of chunk 1 also appear as the first 50 characters of chunk 2. Now boundary information appears in both chunks.
>
> It's like how maps overlap at the edges. If you're looking for a town near the edge of one map, it also appears on the adjacent map. Without overlap, towns at the border are lost.
>
> Standard overlap: 10-20% of chunk size. More overlap = more storage and potentially confused embeddings. Less overlap = more information lost at boundaries.

### If Someone Asks...

**"What chunk size should I use?"**
> Start with 500 tokens, 100-token overlap, recursive splitting. Then test. Seriously, test. Make a set of 20 questions about your documents, try chunk sizes of 200, 500, and 1000, and see which retrieves the most relevant chunks. There is no universal answer.

**"Should I preserve metadata?"**
> Always. Every chunk should know where it came from: source file, page number, section header, chunk index. This enables source citations in your answers ("According to page 42 of the product manual...") and helps debugging ("this chunk came from an outdated document").

**"What about tables and code blocks?"**
> These are the hard cases. A table split across two chunks is useless. A code function split mid-block is broken. You need format-aware splitting: detect tables and code blocks and keep them intact as single chunks, even if they exceed the normal size limit. Or add the surrounding context as metadata.

### Teaching Tip
Take a real document and chunk it with different strategies. Show the chunks side by side. Fixed-size chunks that cut mid-sentence are immediately visible as problematic. Recursive chunks that respect paragraph boundaries are clearly better. Seeing the actual chunks makes the quality difference undeniable.

---

## Episode 3: Embeddings for Retrieval -- Turning Meaning Into Numbers (Step 03)

### The Story

You have your documents broken into chunks. A user asks a question. How do you find the relevant chunks? The old-school approach is keyword matching -- search for the words in the question. But "How do I fix a flat tire?" won't match a document about "Steps for changing a punctured tire" because the words are different even though the meaning is identical.

Embeddings solve this by converting text into numbers in a way that captures MEANING, not just words. Similar meanings produce similar numbers. You convert the question into numbers, convert each chunk into numbers, and find the chunks whose numbers are closest to the question's numbers. This is semantic search -- searching by meaning, not by keywords.

### The Key Ideas to Teach

**Idea 1: Text Goes In, List of Numbers Comes Out**

> An embedding model takes any text -- a sentence, a paragraph, a question -- and converts it into a fixed-length list of numbers (usually 384 to 1024 numbers). These numbers represent the MEANING of the text in a way that's useful for comparison.
>
> Think of it like GPS coordinates for meaning. "The cat sat on the mat" and "A feline rested on a rug" are at nearly the same GPS location because they mean the same thing. "Stock prices rose today" is at a completely different location. You find relevant chunks by finding which GPS locations are close to the question's location.
>
> The embedding model learned these "meaning coordinates" by training on millions of text pairs where it was told "these two texts mean the same thing" and "these two texts mean different things." It developed an internal geography of meaning.

**Idea 2: Cosine Similarity -- Measuring Closeness**

> Given two lists of numbers, how do you measure if they're "close"? The standard approach is cosine similarity. It measures the angle between two vectors -- if they point in the same direction, they're similar (score near 1). If they point in opposite directions, they're dissimilar (score near -1). If they're perpendicular, they're unrelated (score near 0).
>
> It's like comparing two people's opinions by looking at which direction they lean on many issues. If two people lean the same way on most topics, their "opinion vectors" point in a similar direction, even if the exact magnitudes differ. That's cosine similarity -- comparing direction, not magnitude.

**Idea 3: Not All Embedding Models Are Equal**

> Different models produce different quality embeddings. The MTEB leaderboard (Massive Text Embedding Benchmark) ranks them across retrieval, classification, and other tasks. For RAG, retrieval performance is what matters.
>
> Small models (all-MiniLM-L6-v2, 384 dimensions, 80MB) are fast and decent. Large models (e5-large-v2, 1024 dimensions, 1.3GB) are slower but more accurate. The choice depends on your scale and accuracy needs.
>
> Some models use asymmetric search -- you prepend "query:" to questions and "passage:" to documents. This helps because questions are short and documents are long -- they come from different distributions, and the prefixes tell the model how to handle each.
>
> Whatever model you choose for embedding your documents, you MUST use the same model for embedding queries. Vectors from different models live in different coordinate systems and can't be compared. It's like trying to navigate using coordinates from two different map projections.

### If Someone Asks...

**"How is this different from Word2Vec?"**
> Word2Vec gives you one vector per WORD. Embedding models give you one vector per TEXT (sentence, paragraph, document). The sentence "bank of the river" and "bank for savings" would have the same "bank" vector in Word2Vec but completely different sentence vectors in a modern embedding model. Context matters, and modern models capture it.

**"How many dimensions do I need?"**
> More dimensions capture more nuance but cost more storage and search time. 384 is good for most use cases. 768 is better if you can afford it. 1024 is best but overkill for many applications. Some models support Matryoshka embeddings -- you can truncate to fewer dimensions with graceful quality degradation, like Russian nesting dolls of precision.

**"Do I need to embed everything upfront?"**
> Yes, embed your documents once at ingestion time and store the vectors. At query time, you only embed the question (one vector), then search against the pre-computed document vectors. Always embed in batches (64 or 128 at a time) for efficiency -- embedding one text at a time wastes GPU parallelism.

### Teaching Tip
Embed 10 sentences and show the pairwise similarity matrix. "The cat sat on the mat" vs "A feline rested on a rug" = 0.92. "The cat sat on the mat" vs "Stock prices rose" = 0.11. The numbers make the concept real. People go from "this sounds like magic" to "oh, it's just measuring distance" in about 30 seconds.

---

## Episode 4: Vector Databases -- Searching Millions of Embeddings Fast (Step 04)

### The Story

You've embedded 1 million document chunks. Each is a list of 384 numbers. A user asks a question and you embed it. Now you need to find the 5 closest document vectors out of 1 million. If you compare against every single one, that's 1 million cosine similarity calculations per query. For one query, that takes about 100 milliseconds. For a production system handling 100 queries per second, you're already drowning.

Vector databases solve this with clever indexing. Instead of checking every vector, they build data structures that let you jump to the approximate neighborhood of the answer in milliseconds, even with billions of vectors. It's like the difference between searching a library by reading every book's spine versus going to the right section, the right shelf, and the right spot based on the catalog.

### The Key Ideas to Teach

**Idea 1: Approximate Nearest Neighbors -- Close Enough Is Good Enough**

> Exact nearest neighbor search checks every vector. Approximate Nearest Neighbor (ANN) search uses indexes to find vectors that are PROBABLY the closest, skipping most of the collection. The tradeoff: maybe 2% of the time, the true closest vector isn't in the results -- but you saved 1000x in search time.
>
> In practice, ANN recall@10 (the fraction of true top-10 results that appear in the approximate top-10) is typically 95-99%. For RAG, this is more than good enough. The difference between the "true #1 document" and the "approximate #1 document" is usually negligible for answer quality.

**Idea 2: Two Main Indexing Strategies**

> **HNSW (Hierarchical Navigable Small World)**: Build a multi-layer graph where each vector connects to its neighbors. To search, start at the top layer (sparse, big jumps) and navigate down to lower layers (dense, fine-grained). Like navigating a city: first pick the right neighborhood (highway level), then the right street (local roads), then the right house (walking).
>
> **IVF (Inverted File Index)**: Cluster all vectors into groups (like neighborhoods in a city). At query time, figure out which clusters are closest to the query, and only search those. Combined with Product Quantization (PQ) for compression, IVF+PQ handles very large scales efficiently.
>
> HNSW is more accurate and better for medium scale (up to ~1 million vectors). IVF+PQ uses less memory and handles larger scales (10 million+). For most RAG systems, HNSW is the right choice.

**Idea 3: Beyond Pure Vector Search**

> **Metadata filtering**: Search for similar vectors WHERE category = "legal" AND date > "2024-01-01". This combines semantic similarity with traditional database filtering. Essential for multi-tenant systems or when different document types need different treatment.
>
> **Hybrid search**: Combine vector similarity with keyword search (BM25). Vector search catches semantic matches ("flat tire" matches "punctured tire"). Keyword search catches exact matches ("error code E-4021" matches only "E-4021"). Together, they cover both cases. Most production RAG systems use hybrid search.

### If Someone Asks...

**"FAISS vs ChromaDB vs Pinecone -- which should I use?"**
> FAISS is a library, not a database. Great for prototyping and embedded use. No persistence by default, no metadata filtering, no API. ChromaDB adds database features (persistence, metadata, simple API) and is great for prototypes and small projects. Pinecone, Weaviate, and Qdrant are production databases with horizontal scaling, managed infrastructure, and enterprise features. Start with ChromaDB for learning, graduate to a managed database for production.

**"How much memory does a vector database need?"**
> Rough math: 1 million vectors at 384 dimensions using 32-bit floats = 1M * 384 * 4 bytes = about 1.5 GB. Plus index overhead (roughly 2x for HNSW). So about 3 GB for a million vectors. Product Quantization can compress this by 4-8x at the cost of some accuracy. For most RAG use cases (under 10 million chunks), a single machine with 32 GB RAM is plenty.

**"Can I use a regular database with vector search?"**
> Yes. PostgreSQL has pgvector, which adds vector similarity search to Postgres. It's slower than dedicated vector databases but lets you keep everything in one database. Great if you already have a Postgres stack and don't want to add another service.

### Teaching Tip
Time the difference. Brute-force search over 100K vectors: show the time. FAISS HNSW search over the same 100K vectors: show the time. The speed improvement (usually 100x or more) makes the point instantly. Then show that the results are nearly identical -- ANN isn't sacrificing much accuracy.

---

## Episode 5: The Full Pipeline -- Putting It All Together (Step 05)

### The Story

You know the components: chunking, embedding, vector storage, retrieval, generation. Now you wire them together into a working system. This is where the rubber meets the road.

There are two phases. The **ingestion phase** happens once (or whenever documents change): load documents, chunk them, embed the chunks, store the embeddings in a vector database. The **query phase** happens for every user question: embed the query, search the vector database, format the results into a prompt, and generate an answer.

Building this from scratch (rather than using LangChain) is like building a car engine before driving a car. You understand every piece. When something breaks in production -- and it will -- you'll know exactly where to look.

### The Key Ideas to Teach

**Idea 1: Ingestion Is a One-Time (ish) Process**

> Load your documents (PDF, text, HTML, Markdown). Parse them into clean text. Chunk the text using recursive splitting with overlap. Embed every chunk using your chosen embedding model. Store the embeddings and metadata in your vector database. Done.
>
> You re-run ingestion when documents change, when you add new documents, or when you switch embedding models (you'll need to re-embed everything since vectors from different models aren't compatible).
>
> Think of it like stocking a library. You process the books once (catalog them, shelve them in the right section). After that, every patron query is just a lookup. The upfront work enables fast queries later.

**Idea 2: The Query Pipeline Has Hidden Decisions**

> The query pipeline looks simple -- embed, retrieve, generate -- but each step has decisions that affect quality:
>
> **How many chunks do you retrieve?** Top-3 is focused but might miss relevant information. Top-10 gives broader coverage but includes less relevant chunks that can confuse the model. Start with top-5 and tune from there.
>
> **How do you format the prompt?** The template matters. Including "If the answer is not in the context, say I don't know" dramatically reduces hallucination. Including "Cite the source document for each claim" improves verifiability. The difference between a good and bad RAG prompt template can be the difference between a reliable system and a hallucination factory.
>
> **Do you rerank?** The initial vector search retrieves candidates fast but not perfectly. A cross-encoder reranker (Episode 6) can re-score those candidates more accurately. This is the single biggest quality improvement you can add.

**Idea 3: Most RAG Failures Are Retrieval Failures**

> When a RAG system gives a wrong answer, 80% of the time the problem is retrieval -- the right documents weren't retrieved. Only 20% of the time is the problem generation (the model hallucinated despite having good context).
>
> This changes your debugging strategy. Before tweaking prompts or switching to a fancier model, check: did the retrieval return the right chunks? If not, the best model in the world can't help. Fix retrieval first (better chunking, better embeddings, reranking). THEN optimize generation.
>
> This is why source citations are essential. If the answer is wrong AND the cited sources are irrelevant, you have a retrieval problem. If the answer is wrong BUT the cited sources are correct, you have a generation problem. The diagnosis is completely different.

### If Someone Asks...

**"LangChain vs LlamaIndex vs building from scratch?"**
> For learning: build from scratch. You need to understand what's happening. For production prototypes: LangChain or LlamaIndex save time with pre-built components and integrations. For production at scale: you'll probably end up customizing heavily or building key components from scratch anyway, because frameworks add abstraction layers that make debugging harder.

**"How do I handle multiple document types?"**
> Load each type with the appropriate parser (PyPDF for PDFs, BeautifulSoup for HTML, etc.), then funnel everything into the same chunking/embedding pipeline. The embedding model doesn't care about the original format -- it only sees text. Metadata should record the source type for debugging.

**"What about context window management?"**
> If you retrieve 5 chunks of 500 tokens each, that's 2500 tokens of context. Add the system prompt, the question, and the generation, and you're looking at 3000-4000 tokens total -- well within any model's context window. The challenge comes when users ask complex questions that require information from many different chunks. You might need to summarize retrieved chunks before inserting them, or use a model with a larger context window.

### Teaching Tip
Build the pipeline live, step by step. Load a document. Chunk it. Show the chunks. Embed them. Store in FAISS. Ask a question. Show the retrieved chunks. Show the augmented prompt. Show the generated answer. Every step is visible, every component is inspectable. That transparency is the whole point of building from scratch.

---

## Episode 6: Advanced RAG -- When Simple Isn't Enough (Step 06)

### The Story

Simple RAG (embed the question, retrieve top-5, generate) works great for straightforward factual questions. But it breaks down on harder cases. The question might use different vocabulary than the documents. The top-5 results might all say the same thing (redundant). The question might require synthesizing information from multiple topics.

Advanced RAG techniques are targeted fixes for these specific failure modes. They're not exotic research -- they're standard tools in production RAG systems. Most enterprise deployments use at least one or two of these techniques.

### The Key Ideas to Teach

**Idea 1: Query Expansion -- Ask the Same Question Five Ways**

> "How do I fix a flat tire?" might not match a document titled "Tire Replacement Procedure." The vocabulary gap kills retrieval. The fix: generate multiple versions of the question and search with all of them.
>
> "How do I fix a flat tire?" becomes:
> - "Steps to change a punctured tire"
> - "Tire repair process"
> - "Flat tire replacement procedure"
> - "Fixing a blown tire on the road"
>
> Retrieve results for all versions, merge and deduplicate. The expanded queries cast a wider net and catch documents that the original wording would miss.
>
> You can generate expansions with an LLM ("Rephrase this question 4 different ways") or with simpler techniques like synonym substitution. LLM-based expansion is better but adds latency.

**Idea 2: HyDE -- Search With an Answer, Not a Question**

> Here's a counterintuitive trick: instead of searching with the question, generate a HYPOTHETICAL answer first, and search with that.
>
> Why? Because questions are short and look nothing like documents. Documents contain statements, not questions. A hypothetical answer -- even if it's wrong -- looks much more like the actual document content. Its embedding lands closer in vector space to the real documents.
>
> "What causes rain?" -> Generate: "Rain is caused by the water cycle. Water evaporates from oceans, rises into the atmosphere, condenses into clouds, and falls as precipitation." -> Embed this hypothetical answer -> Search -> Retrieve actual documents about the water cycle.
>
> The hypothetical answer doesn't need to be correct -- it just needs to be in the right semantic neighborhood. It's like giving a detective a rough sketch of the suspect. The sketch doesn't need to be perfect to narrow the search.

**Idea 3: Cross-Encoder Reranking -- The Precision Layer**

> The initial vector search (using a bi-encoder) is fast because it compares pre-computed embeddings. But it's approximate -- the query and document were embedded separately, without seeing each other. A cross-encoder processes the query AND document TOGETHER, which gives much more accurate relevance scores but is much slower.
>
> The strategy: retrieve 20 candidates quickly with the bi-encoder, then rerank them with the cross-encoder to get the best 5. You pay the cost of the cross-encoder only for 20 candidates, not your entire collection.
>
> Think of it like hiring. Resume screening (bi-encoder) is fast and filters 1000 applicants to 20. In-person interviews (cross-encoder) are slow and expensive but much more accurate for picking the best 5 from those 20. You'd never interview all 1000, but you'd never hire without interviewing either.

### If Someone Asks...

**"What about Parent-Child Chunking?"**
> Smart technique. Use small chunks (200 tokens) for precise retrieval -- they match queries well because they're focused. But return the larger parent chunk (1000 tokens) to the LLM for context -- it has the surrounding information needed for a complete answer. Search with the scalpel, answer with the context.

**"What about Self-RAG?"**
> The model decides whether it even NEEDS to retrieve. "What is 2+2?" doesn't need documents. "What was our Q3 revenue?" does. Self-RAG trains the model to assess its own confidence and only trigger retrieval when necessary. It saves latency on questions the model can answer confidently from its own knowledge.

**"What about Graph RAG?"**
> Combine vector search with knowledge graph traversal. If the question is "Who founded the company that made PyTorch?", vector search finds "PyTorch was created by Meta AI." A knowledge graph then traverses: Meta AI -> founded by -> Mark Zuckerberg. The graph fills in connections that the vector search alone would miss. Powerful for multi-hop reasoning questions.

### Teaching Tip
Run the same 10 queries through naive RAG and then through RAG with reranking. Show the before/after relevance scores. Reranking doesn't always change the results -- but on the hardest queries (ambiguous, multi-topic, vocabulary gap), the improvement is dramatic. Those are the queries that matter in production.

---

## Episode 7: Evaluation -- Measuring Whether It Actually Works (Step 07)

### The Story

You've built a RAG pipeline. It seems to work on the few questions you tried. Is it ready for production? No. You have no idea how often it fails, WHERE it fails, or whether your "improvements" actually improved anything.

RAG evaluation is uniquely tricky because there are two separate things that can go wrong: retrieval (did you find the right documents?) and generation (did you produce the right answer from those documents?). A wrong answer could be because you retrieved the wrong documents, or because the model hallucinated despite having the right documents. These are completely different problems with completely different fixes.

The RAGAS framework (Retrieval Augmented Generation Assessment) gives you metrics for both. Without these metrics, you're tuning blind.

### The Key Ideas to Teach

**Idea 1: Two Failures That Look the Same**

> Wrong answer + wrong retrieved documents = retrieval failure. Fix: better embeddings, better chunking, reranking.
>
> Wrong answer + correct retrieved documents = generation failure. Fix: better prompt template, better model, constrain the generation more.
>
> If you don't separate these, you'll waste weeks optimizing the wrong component. Imagine debugging a car that won't start by replacing the engine when the actual problem is an empty fuel tank. Evaluation metrics tell you where to look.
>
> A third subtle failure: partially correct retrieval. You found 2 of the 3 relevant documents. The answer is mostly right but missing a key detail. Only metrics that measure BOTH precision (are the retrieved docs relevant?) AND recall (did we find ALL the relevant docs?) catch this.

**Idea 2: The Four RAGAS Dimensions**

> **Context Precision**: Of the documents you retrieved, how many were actually relevant? High precision = you're not cluttering the context with junk. Low precision = irrelevant documents are diluting the signal and potentially confusing the model.
>
> **Context Recall**: Of all the documents that SHOULD have been retrieved, how many did you actually find? High recall = you're finding everything the answer needs. Low recall = you're missing important information.
>
> **Faithfulness**: Is every claim in the generated answer supported by the retrieved context? This is the hallucination detector. High faithfulness = the model is sticking to what the documents say. Low faithfulness = the model is making things up despite having context.
>
> **Answer Relevance**: Does the generated answer actually address the question that was asked? High relevance = the answer is on topic. Low relevance = the model went off on a tangent or misunderstood the question.
>
> Together, these four metrics tell you exactly where your pipeline is failing. Low context precision? Your retrieval is too noisy -- try reranking. Low faithfulness? Your model is ignoring context -- fix the prompt template.

**Idea 3: You Need an Evaluation Dataset**

> You can't evaluate without ground truth. Build a dataset of questions where you know the correct answer AND which documents contain that answer. Even 20-30 well-chosen questions are enough to start.
>
> Each entry needs: the question, the correct answer, and the IDs of the documents that contain the answer. Run your RAG pipeline on each question, then measure: did it retrieve the right documents? Did it produce the right answer?
>
> This is tedious but non-negotiable. Without an eval set, every "improvement" you make is a guess. With one, you can A/B test configurations: "Chunk size 500 gets 82% context recall vs chunk size 200 at 76%." Numbers don't lie.
>
> Pro tip: use "LLM-as-judge" for metrics like faithfulness. Prompt a strong model with the context and the answer and ask "Are all claims in the answer supported by the context?" This isn't perfect, but it scales much better than manual evaluation.

### If Someone Asks...

**"What's a good faithfulness score?"**
> Above 0.9 is strong. Below 0.7 means your model is hallucinating too much and you need to fix your prompt template or switch to a more instruction-following model. The "say I don't know if it's not in the context" instruction is the single biggest lever for improving faithfulness.

**"How often should I run evaluations?"**
> Every time you change the pipeline. Different chunk size? Evaluate. Different embedding model? Evaluate. Different prompt template? Evaluate. Without evaluation, you're guessing. Changes that feel like improvements sometimes make things worse on edge cases you haven't tried manually.

**"What's the most common RAG failure pattern?"**
> Low context precision + high faithfulness. Translation: "We're retrieving the wrong documents, but the model is honestly telling you what those wrong documents say." The answer is technically grounded in context -- it's just the wrong context. This is a retrieval problem disguised as a correct system. Fix the retrieval.

### Teaching Tip
Build a tiny eval set of 10 questions with known answers. Run the pipeline. Score each dimension. Show the results as a table with color coding (green/yellow/red). Then change one thing -- like adding a reranker -- and re-evaluate. Seeing the numbers change (context precision jumps from 0.65 to 0.82) makes evaluation feel concrete and actionable, not abstract and academic.

---

## The Dinner Party Version (30 seconds)

*When someone at dinner asks "How does an AI chatbot answer questions about my documents?" and you have 30 seconds:*

> The AI doesn't memorize your documents. Instead, when you ask a question, it first searches your documents for relevant passages -- like looking things up in a reference book. Then it pastes those passages into its prompt along with your question and says "Answer this based on what I just showed you." The AI reads the passages and writes an answer grounded in your actual documents. That's why it can cite sources and give accurate answers about YOUR specific data without any retraining. The hard part is the search -- it uses clever math to match meaning, not just keywords, so "fix a flat tire" finds documents about "tire replacement procedures" even though the words are different.

---

## The Job Interview Version (2 minutes)

*When an interviewer asks "Explain the RAG architecture and how you'd optimize it":*

> RAG has two phases: ingestion and query. During ingestion, documents are parsed, chunked (typically 256-512 tokens with 10-20% overlap using recursive splitting), embedded via a sentence-transformer model, and stored in a vector database with metadata for source attribution.
>
> At query time, the user's question is embedded with the same model, and the top-k most similar chunks are retrieved via approximate nearest neighbor search (HNSW in FAISS, or a managed service like Pinecone). Retrieved chunks are formatted into a prompt template that instructs the LLM to answer only from the provided context.
>
> For production optimization, I'd focus on three areas:
>
> 1. **Retrieval quality**: Cross-encoder reranking (retrieve 20 with bi-encoder, rerank to top-5 with cross-encoder) typically gives the biggest quality improvement. Query expansion and HyDE help with vocabulary mismatch.
>
> 2. **Hybrid search**: Combine dense retrieval (semantic embeddings) with sparse retrieval (BM25 keyword matching) using reciprocal rank fusion. This catches both semantic and exact-match queries.
>
> 3. **Evaluation-driven optimization**: Build a ground-truth eval set and measure four RAGAS dimensions -- context precision, context recall, faithfulness, and answer relevance. Most failures are retrieval failures, so I'd diagnose retrieval metrics first before tuning generation.
>
> The key architectural insight: RAG separates knowledge from reasoning. The LLM provides reasoning, the document store provides knowledge. This means knowledge updates are instant (change documents, no retraining), source attribution is built-in, and the system works with private data that was never in the training set.

---

## Common Misconceptions to Address

| What people think | What's actually true |
|---|---|
| "RAG eliminates hallucination" | RAG dramatically reduces hallucination but doesn't eliminate it. The model can still ignore context or extrapolate beyond it. The prompt template and model choice matter. |
| "More context is always better" | Stuffing too many irrelevant chunks into the prompt actually hurts quality. The model gets confused by the noise. Precision (relevant chunks only) beats volume. |
| "Embeddings are magic" | They're just trained neural networks that map text to vectors. They have blind spots -- they might miss exact keyword matches that keyword search would find. That's why hybrid search exists. |
| "Vector databases are required" | For under 10K chunks, brute-force cosine similarity on numpy arrays is fast enough. Vector databases become necessary at scale, not in principle. |
| "RAG replaces fine-tuning" | They solve different problems. RAG adds factual knowledge at query time. Fine-tuning changes model behavior (style, format, domain expertise). Use both when needed. |
| "The LLM is the most important component" | Retrieval quality matters more than generation quality. A mediocre model with great retrieval beats a great model with bad retrieval every time. |

---

## Module 08 Recap -- What to Remember

After this module, you should be able to explain:

1. **RAG** gives LLMs an open-book exam -- retrieve relevant documents, augment the prompt, generate a grounded answer. This solves hallucination for factual queries.
2. **Chunking** breaks documents into retrievable units. The right chunk size and strategy (recursive splitting with overlap) dramatically affects retrieval quality.
3. **Embeddings** convert text into vectors where semantic similarity = vector proximity. This enables meaning-based search, not just keyword matching.
4. **Vector databases** index millions of embeddings for millisecond search using ANN algorithms like HNSW and IVF. FAISS for prototyping, managed databases for production.
5. **The full pipeline** has an ingestion phase (load, chunk, embed, store) and a query phase (embed, retrieve, format, generate). Most failures are retrieval failures.
6. **Advanced techniques** -- query expansion, HyDE, cross-encoder reranking, hybrid search -- address specific failure modes of naive RAG.
7. **Evaluation with RAGAS** measures four dimensions (context precision, context recall, faithfulness, answer relevance) to diagnose exactly where the pipeline is failing.

The progression is a pipeline: chunk your docs -> embed them -> index them -> retrieve at query time -> augment the prompt -> generate the answer -> measure everything.

---

## Transitions to Next Modules

> "Now you can build applications that answer questions from real documents. But there's a question we've been avoiding: how do you run these models EFFICIENTLY? A 70-billion-parameter model takes 140 GB of memory in full precision. How do you fit that on a consumer GPU? How do you serve it at scale? That's Module 09: Optimization and Deployment. We'll cover quantization (shrinking models from 16-bit to 4-bit without destroying quality), LoRA (fine-tuning just 1% of the weights), and serving infrastructure. This is where ML engineering meets production reality."
