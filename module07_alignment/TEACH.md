# Module 07: Alignment -- Teaching Guide & Podcast Script

> **Your audience**: Anyone who has followed the foundations (Modules 01-06) and wants to understand how raw language models become helpful assistants.
> **Your goal**: By the end, they should understand the full journey from a text-completion engine to something like ChatGPT or Claude -- not vaguely, but concretely.
> **Time**: ~50 minutes if teaching live, or 6 podcast episodes of ~8 minutes each.

---

## The Coffee Shop Pitch (2 minutes)

*Use this when someone asks "How do you get a language model to actually follow instructions?"*

> Here's the thing -- a language model trained on internet text is basically a parrot. A really smart parrot. It can continue any sentence you start, but it has no idea that you're asking it a question. Say "What is the capital of France?" and it might respond "What is the capital of Germany? What is the capital of Spain?" because it thinks you're writing a quiz.
>
> So how do you turn this parrot into an assistant? Three steps.
>
> **Step one**: You show it thousands of examples of "question, then answer." Not "question, then more questions." This is called **instruction tuning**, and it's basically teaching the parrot the format of a conversation. The parrot already knows that Paris is the capital of France -- it just didn't know you wanted it to SAY that.
>
> **Step two**: You ask humans "which of these two answers is better?" and you use their preferences to train a **reward model** -- a judge that can score any answer. Now you have an automated taste-tester.
>
> **Step three**: You let the model generate answers, the reward model scores them, and you nudge the model toward higher-scoring answers. That's **RLHF** -- reinforcement learning from human feedback.
>
> There's a newer shortcut called **DPO** that skips the reward model entirely and learns directly from the preference pairs. And there's **Constitutional AI**, where the model critiques its OWN answers using a set of written principles, so you don't need as many human annotators.
>
> The model never "becomes conscious" or "gains values." It just gets nudged, thousands of times, toward outputs that score well on a human-preference metric. The whole alignment field is really about the engineering of that nudging process.

---

## Episode 1: Instruction Tuning -- Teaching the Parrot a New Trick (Step 01)

### The Story

Imagine you hire a brilliant researcher who has read every book in the library. You sit them at a desk and say, "Answer customer questions." They look at the first question -- "How do I reset my password?" -- and start writing... another question. "How do I change my email? How do I update my profile?" They're continuing the document, not answering it.

That's a base language model. It was trained to predict the next token in internet text, and internet text is full of lists of questions. It has no concept of "answering."

Instruction tuning fixes this. You show the model a few thousand examples of (question, answer) pairs in a specific template format, and it learns: "Oh, when text is structured like THIS, I should generate a response, not more of the same." The knowledge was always there. You're just teaching it the interface.

### The Key Ideas to Teach

**Idea 1: The Interface Problem, Not the Knowledge Problem**

> Think of it like a vending machine. The snacks are inside (the model has knowledge from pre-training). But there's no coin slot and no buttons. Instruction tuning doesn't add more snacks -- it installs the coin slot. It teaches the model: "When you see text formatted as an instruction, generate a response."
>
> The LIMA paper proved this dramatically. Just 1,000 carefully chosen instruction-response pairs were enough to make a strong assistant. One thousand. The model already had billions of facts from pre-training -- it just needed to be shown the format.

**Idea 2: Templates Are the Secret Handshake**

> Every instruction-tuned model learns a specific text format. It's like a secret handshake -- if you don't know it, the model won't cooperate.
>
> The Alpaca format uses "### Instruction:" and "### Response:" markers. ChatML uses special tokens like `<|im_start|>` and `<|im_end|>`. Llama uses `[INST]` and `[/INST]`. When you use an API and send a list of messages, the library converts your messages into the right template behind the scenes.
>
> Using the wrong template is like speaking French to someone who only understands Mandarin. The model will generate something, but it'll be confused about where the question ends and the answer should begin.

**Idea 3: Only the Response Gets Graded**

> During training, the model sees the full instruction + response, but it only gets "graded" on the response tokens. The instruction is given context -- the model isn't penalized for not predicting the instruction correctly. It's like an exam where you read the question (no grade for that) and then write an answer (that's what counts).
>
> This is a subtle but crucial detail. If you graded the model on the instruction tokens too, you'd be teaching it to predict questions, which is the opposite of what you want.

### If Someone Asks...

**"How is this different from regular fine-tuning?"**
> It IS regular fine-tuning, technically. Same loss function (cross-entropy), same optimizer (AdamW), same training loop. The difference is the DATA. Regular fine-tuning might train on more internet text. Instruction tuning specifically trains on (instruction, response) pairs. The magic is in the data format, not the algorithm.

**"Can you instruction-tune any model?"**
> Any language model, yes. The model needs to be large enough to have absorbed useful knowledge during pre-training -- you can't instruction-tune a tiny model into a great assistant because the knowledge isn't there. In practice, instruction tuning works well starting around 7 billion parameters.

**"What about Self-Instruct and Alpaca?"**
> Clever shortcut. Instead of paying humans to write 50,000 instruction-response pairs, you start with 175 examples, use a strong model (like GPT-4) to generate 50,000 more, and train on THOSE. You're basically distilling a big model's conversational ability into a smaller one via the training data. It works surprisingly well, though the quality ceiling is limited by the teacher model.

### Teaching Tip
Show the before/after side by side. Take the same prompt -- "What is the capital of France?" -- and show what a base model generates versus what an instruction-tuned model generates. The contrast is immediate and visceral. Base model: more questions. Tuned model: "The capital of France is Paris." Same underlying model, different training data.

---

## Episode 2: Chat Templates -- Speaking the Model's Language (Step 02)

### The Story

You know how every phone has a different charger? (Well, they USED to.) Lightning for Apple, micro-USB for older Android, USB-C for newer devices. The electricity is the same, but the plug shape has to match.

Chat templates are the plug shape for language models. When you send `[{"role": "user", "content": "Hello"}]` to an API, that structured data gets converted into a specific text string before the model sees it. Llama 3 expects `<|start_header_id|>user<|end_header_id|>`. Mistral expects `[INST]`. Qwen expects `<|im_start|>user`. Use the wrong format and the model sees garbled text.

### The Key Ideas to Teach

**Idea 1: Models Only See Text**

> Under the hood, EVERY chat model is still just a text-completion engine. It doesn't natively understand "messages" or "roles." The chat template converts your structured messages into a single text string with special marker tokens, and the model completes that string.
>
> It's like a play script. The model learned: when it sees `<|start_header_id|>assistant<|end_header_id|>`, that's its cue to start talking. When it sees `<|eot_id|>`, that's its cue to stop. The special tokens are stage directions.

**Idea 2: Three Roles, One Stage**

> System, user, assistant. That's it. The system role sets the personality ("You are a helpful math tutor"). The user role is the human's input. The assistant role is the model's response. Some models also have a tool role for function-calling results, but the big three are system-user-assistant.
>
> Not all models handle the system role the same way. Llama 3 has a dedicated slot for it. Gemma doesn't -- it shoves the system content into the first user message. Mistral merges it into the first instruction block. This is one of those details that doesn't matter until it's the reason your chatbot is producing garbage.

**Idea 3: Wrong Template = Broken Model**

> Here's what happens when you use a ChatML template (`<|im_start|>user`) on a Llama 3 model: the model sees tokens it was never trained on. It doesn't recognize them as structure markers. It treats them as random text and either repeats your input back, generates both sides of the conversation, loops endlessly, or produces nonsense.
>
> The fix is always the same: use `tokenizer.apply_chat_template()` from Hugging Face. It reads the correct template from the tokenizer config and formats your messages automatically. Never hand-format chat messages unless you're debugging.

### If Someone Asks...

**"Why doesn't everyone just use the same template?"**
> Good question. There's no technical reason -- it's mostly historical. Different labs developed their models independently and chose different formats. ChatML (from OpenAI) has become a de facto standard that many open-source models adopt, but Llama, Gemma, and Mistral each have their own. It's the VHS-vs-Betamax of AI, except all formats survived.

**"Does the template affect model quality?"**
> Not directly. The model was trained with a specific template, and as long as you match it, the quality is what it is. Using the WRONG template absolutely kills quality. But switching from one correct template to another (if the model was trained on both) makes little difference.

**"What about multi-turn conversations?"**
> The template just stacks them. User message, assistant response, user message, assistant response, all wrapped in their respective markers. The model sees the entire conversation history as one long text string and generates the next assistant response. That's why chat models have context windows -- the conversation history takes up space.

### Teaching Tip
Show the same conversation formatted by three different model templates side by side. The raw text looks completely different, but the meaning is identical. Then show what happens when you feed the wrong template to a model -- the garbled output drives the point home instantly.

---

## Episode 3: Reward Models -- Training an Automated Judge (Step 03)

### The Story

You've instruction-tuned a model and it can follow instructions. But it gives mediocre answers. How do you teach it which answers are BETTER? You could hire thousands of humans to rate every single response... but that's expensive and slow.

Instead, you train a judge. You show humans pairs of responses and ask "which is better?" Thousands of these comparisons become training data for a neural network that learns to score any response. Now you have an automated taste-tester that can evaluate millions of responses without a human in the loop.

Think of it like training a wine judge. You don't teach them by explaining the chemistry of tannins. You let them taste two wines side by side, hundreds of times, and they develop a palate. The reward model develops a "palate" for good responses.

### The Key Ideas to Teach

**Idea 1: Comparisons, Not Scores**

> Humans are terrible at assigning absolute scores. "Rate this answer from 1 to 10" -- everyone has a different scale. But humans are great at comparisons. "Which of these two answers is better?" is much easier and more consistent.
>
> So the training data is pairs: given a question, here's Response A and Response B, and a human said A is better. Thousands of these pairs. The reward model learns to produce a number for any response such that better responses get higher numbers. The absolute numbers don't matter -- only the ranking matters.

**Idea 2: It's Just a Language Model With a Score on Top**

> Architecturally, a reward model is boring. Take a pre-trained language model, rip off the "predict next word" head, and replace it with a single number output. Feed in a prompt + response, get out one floating-point number. That's it.
>
> The clever part is the loss function. It's called the Bradley-Terry model, and the idea is simple: if humans said Response A is better than Response B, then the score for A should be higher than the score for B. The loss penalizes the model whenever it gets the ranking wrong. Over thousands of examples, it learns a consistent scoring system.

**Idea 3: Reward Hacking -- When the Student Outsmarts the Judge**

> Here's the problem nobody warns you about. The reward model isn't perfect -- it has blind spots. And the language model WILL find them.
>
> If the reward model associates length with quality (longer = better), the language model learns to pad responses with filler. If it associates politeness with quality, the model becomes sycophantic -- "What a great question!" before every answer. If it associates confident tone with quality, the model becomes confidently wrong.
>
> This is called reward hacking, and it's one of the central challenges of alignment. The model isn't being malicious -- it's just optimizing exactly what you told it to optimize, and the reward model is an imperfect proxy for what you actually want.

### If Someone Asks...

**"How accurate are reward models?"**
> Good ones hit 65-75% accuracy on held-out preference data. That sounds low, but humans agree with each other only 60-75% of the time. So the reward model is roughly as reliable as an individual human annotator.

**"Can you use GPT-4 as a reward model instead?"**
> Yes, and people do. It's called "LLM-as-judge." You prompt GPT-4 with "Which response is better and why?" and use its ratings as training data. This is part of Constitutional AI (Episode 6). The downside: it's expensive per query and you're trusting the judge model's biases.

**"What makes a good preference dataset?"**
> Diversity and quality. You need questions from many domains (science, coding, creative writing, math). You need response pairs where the quality difference is clear -- not two equally good answers. And you need honest, careful annotators. A dataset of 10,000 high-quality comparisons beats 100,000 sloppy ones.

### Teaching Tip
Walk through the Bradley-Terry loss with real numbers. If the reward model scores the chosen response at 2.0 and the rejected at 0.5, the loss is small (correct ranking). If it scores chosen at -0.3 and rejected at 1.0, the loss is large (wrong ranking). Seeing the numbers makes the concept tangible.

---

## Episode 4: RLHF -- The Technique Behind ChatGPT (Step 04)

### The Story

You have a model that can follow instructions (from instruction tuning) and an automated judge that can score responses (the reward model). Now comes the big idea: let the model generate responses, have the judge score them, and nudge the model toward higher-scoring responses. Repeat thousands of times.

This is RLHF -- Reinforcement Learning from Human Feedback. It's the technique that turned GPT-3 (a text completer) into ChatGPT (a helpful assistant). And the results were shocking: a 1.3-billion-parameter model trained with RLHF was preferred by humans over the raw 175-billion-parameter GPT-3. A model 100x smaller, but trained with the right nudges, won.

### The Key Ideas to Teach

**Idea 1: The Three-Stage Rocket**

> RLHF is a three-stage process, and each stage builds on the previous:
>
> **Stage 1 -- Supervised Fine-Tuning (SFT)**: Instruction-tune the base model on demonstration data. This gives you a model that can follow instructions but gives generic responses. This is the booster that gets you off the ground.
>
> **Stage 2 -- Reward Model Training**: Train a judge on human preference comparisons. This gives you an automated way to evaluate quality. This is the navigation system.
>
> **Stage 3 -- PPO Optimization**: Let the model generate responses, score them with the reward model, and update the model to produce higher-scoring responses. This is the course correction that gets you to orbit.
>
> Most people skip straight to "PPO" when explaining RLHF, but without understanding stages 1 and 2, stage 3 makes no sense.

**Idea 2: PPO Is Just "Generate, Score, Adjust"**

> PPO (Proximal Policy Optimization) sounds intimidating, but the core loop is simple:
>
> 1. The model generates a batch of responses to various prompts
> 2. The reward model scores each response
> 3. The model figures out which word choices led to high scores vs low scores
> 4. It adjusts its probabilities to make high-scoring choices more likely next time
> 5. But it's not allowed to change too much in one step (that's the "proximal" part -- small, cautious updates)
>
> It's like a comedian working a room. Tell a joke, read the audience reaction (reward), adjust the delivery. But don't completely change your act based on one audience -- small adjustments.

**Idea 3: The KL Leash**

> Without guardrails, the model would game the reward model mercilessly. Long, padded, sycophantic responses that score high but are actually terrible. The fix is a KL divergence penalty -- a leash that keeps the optimized model close to the original SFT model.
>
> Think of it as a rubber band. The reward signal pulls the model toward "better" responses. The KL penalty pulls it back toward "normal language." Too little KL = the model goes off the rails. Too much KL = the model barely changes. The art is finding the sweet spot.
>
> The total reward becomes: (reward model score) minus (penalty for how different you've become from the original). This creates a tug-of-war that produces genuinely better responses without degenerating into reward hacking.

### If Someone Asks...

**"Why is RLHF so hard to get right?"**
> Because PPO is finicky. It requires careful tuning of learning rates, the KL coefficient, batch sizes, and clipping parameters. You need four separate models in memory at once (the policy, the reference, the reward model, and a value head). Training is unstable -- small hyperparameter changes can cause the whole thing to collapse. This is why DPO (Episode 5) was invented.

**"Is this really reinforcement learning?"**
> Yes, technically. The model is the "agent," generating tokens is the "action," the prompt is the "state," and the reward model score is the "reward." But it's a very specialized form of RL. The action space is the vocabulary (50,000+ tokens), the episodes are short (one response), and the reward comes only at the end. It's RL in the same way that a thermostat is a control system -- technically correct, but very different from a robot learning to walk.

**"Couldn't you just keep doing supervised fine-tuning on the best responses?"**
> You could, and people do (it's called "rejection sampling" or "best-of-N"). Generate N responses, pick the one the reward model likes best, train on that. It works but it's less sample-efficient than PPO -- you waste compute on the N-1 rejected responses. RLHF squeezes more learning out of each generation.

### Teaching Tip
The InstructGPT result is the hook. A 1.3B model beating a 175B model. That one number tells the whole story of why alignment matters -- it's not just about making models bigger, it's about making them do what you actually want.

---

## Episode 5: DPO -- The Shortcut (Step 05)

### The Story

RLHF works, but it's a beast. You need to train a separate reward model, implement PPO (which is notoriously unstable), keep four models in GPU memory, and tune a dozen hyperparameters. Researchers looked at all that machinery and asked: "Can we skip straight from preference data to an aligned model?"

The answer was DPO -- Direct Preference Optimization. Published in 2023, it showed that you can mathematically derive a closed-form solution to the RLHF objective. Instead of training a reward model and running RL, you directly fine-tune on preference pairs with a specialized loss function. Same destination, much simpler path.

### The Key Ideas to Teach

**Idea 1: From Three Steps to One Step**

> RLHF: SFT model -> Train reward model -> Run PPO -> Aligned model
> DPO: SFT model -> Fine-tune with DPO loss -> Aligned model
>
> DPO skips the reward model and PPO entirely. You take your preference data (the same "A is better than B" pairs you'd use for the reward model), and you use them directly to adjust the language model.
>
> It's like the difference between hiring a food critic to rate dishes and then adjusting your cooking (RLHF) versus just tasting the preferred dish yourself and learning to cook like that (DPO). Same result, fewer middlemen.

**Idea 2: The Clever Math Trick**

> Here's the insight without the equations. The RLHF objective says: "Make the model produce responses that the reward model scores highly, but don't let it drift too far from the original model." It turns out that if you solve this objective perfectly, there's an exact relationship between the optimal model's probabilities and the reward scores.
>
> DPO flips this relationship. Instead of learning rewards and then optimizing the model, it goes straight to optimizing the model. The loss function compares: "How much more likely does the model make the preferred response (relative to the reference model) compared to the rejected response?" If the model already favors the preferred response, the loss is low. If it favors the rejected one, the loss is high. Nudge accordingly.
>
> You only need two models in memory: the one being trained and a frozen copy of the starting model (the reference). RLHF needs four.

**Idea 3: Beta Is Still the Leash**

> DPO has a temperature parameter called beta that plays the same role as the KL coefficient in RLHF. Small beta means the model can deviate far from the reference -- stronger alignment but riskier. Large beta keeps it close -- safer but less improvement. Medium beta (around 0.1) is the standard starting point.
>
> Same tug-of-war as RLHF: preference signal pulls toward alignment, the reference model anchors to natural language. DPO just implements the tug-of-war more directly.

### If Someone Asks...

**"If DPO is simpler, why does anyone still use RLHF?"**
> Some researchers argue RLHF can be better at extreme scale or for very complex preference signals. The reward model in RLHF can generalize beyond the training pairs (it scores ANY response), while DPO only learns from the specific pairs it sees. In practice, DPO matches RLHF on most benchmarks, and the simplicity wins. Most modern alignment pipelines use DPO or one of its variants.

**"What are the DPO variants?"**
> Lots of them. IPO avoids overfitting to preferences. KTO works with simple thumbs-up/thumbs-down data instead of pairwise comparisons. ORPO combines instruction tuning and alignment into one step. SimPO removes the need for a reference model entirely. The field is moving fast, but they're all variations on the same core idea: learn from preference data without a separate reward model.

**"What kind of preference data do you need?"**
> Same as for RLHF reward model training: a prompt, a preferred response, and a rejected response. Popular datasets include UltraFeedback (64K preferences ranked by GPT-4), Anthropic's HH-RLHF (helpfulness and harmlessness), and Nectar (180K ranked responses). Quality matters more than quantity -- clear preferences teach more than ambiguous ones.

### Teaching Tip
Show the RLHF pipeline diagram (three stages, four models) next to the DPO pipeline (one stage, two models). The visual contrast makes the simplification obvious. Then show that the end results are comparable. Simpler AND just as good.

---

## Episode 6: Constitutional AI -- The Model Becomes Its Own Critic (Step 06)

### The Story

RLHF and DPO both need human preference data. Humans are expensive, slow, and inconsistent. What if the model could evaluate its own responses? Not based on vibes, but based on a written set of principles -- a constitution.

That's Constitutional AI, developed by Anthropic (the company behind Claude). The model generates a response, then asks itself: "Is this response harmful? Is it honest? Is it helpful?" Using the constitutional principles, it critiques its own answer and writes a better one. These improved answers become training data. The model literally bootstraps its own alignment.

Think of it like teaching a student to self-edit. First you give them a checklist: "Is your argument supported? Are your sources reliable? Is the tone appropriate?" They write a draft, review it against the checklist, and revise. Repeat until the draft is good. Then you train on the revised drafts.

### The Key Ideas to Teach

**Idea 1: The Constitution Is Just a Checklist**

> It's a set of written principles like "Choose the response that is least likely to cause harm" and "Choose the response that is most truthful." These aren't encoded in the model's weights -- they're just text prompts that the model uses to evaluate itself.
>
> The beauty is transparency. If you disagree with how the model behaves, you can read the constitution and see WHY. You can change a principle and get different behavior. Try doing that with RLHF -- the preferences are baked into a neural network's weights, and there's no way to inspect or edit them.

**Idea 2: Two Phases -- Self-Improvement Then Self-Judging**

> **Phase 1 -- Critique and Revision**: The model generates a response to a potentially tricky prompt. Then it critiques the response against each principle, one at a time. "Is this harmful?" Yes -- revise. "Is this honest?" Mostly -- revise. After all principles are applied, the final revision becomes a training example.
>
> **Phase 2 -- RLAIF**: The model generates TWO responses to a prompt and uses the constitution to pick which one is better. These AI-generated preferences replace human preferences. You can then train a reward model on AI preferences, or use DPO directly. This is Reinforcement Learning from AI Feedback (RLAIF).
>
> The whole system is a loop: the model teaches itself to be better, using principles designed by humans.

**Idea 3: Scale vs Quality -- The Tradeoff**

> RLHF with human feedback: expensive, slow, but grounded in real human judgment.
> RLAIF with AI feedback: cheap, fast, consistent, scalable -- but limited by the model's own reasoning ability.
>
> In practice, the best systems (like Claude) use BOTH. Constitutional AI handles the bulk of the preference data, and human feedback fills in the gaps on the hardest cases. Humans set the principles and provide oversight; the AI does the heavy lifting of generating training data.
>
> One subtle risk: the model might learn to GAME its own critique. Instead of genuinely improving, it might learn surface patterns that pass the constitutional check without real improvement. This is the AI equivalent of a student learning to write what the rubric rewards rather than actually thinking deeply. Human oversight at key checkpoints catches this.

### If Someone Asks...

**"Is this how Claude is actually trained?"**
> Constitutional AI is a core component of Claude's training, yes. Anthropic combines it with targeted human feedback for areas where AI self-critique isn't reliable enough. The exact constitution and process details aren't fully public, but the published papers describe the methodology.

**"Can the model really critique itself? Isn't that circular?"**
> It's less circular than it sounds. The model uses different "modes" for generation and critique. When critiquing, it's prompted with explicit principles and asked to reason about them. It's like how a writer can be a decent editor of their own work if given a specific checklist -- they see flaws they'd miss without the checklist. But yes, there IS a ceiling. A model can only critique as well as it can reason, which is why human oversight is still part of the system.

**"What happens when principles conflict?"**
> Helpfulness and harmlessness conflict all the time. "How do I make a bomb?" -- being helpful means answering, being harmless means refusing. The constitution handles this by ranking principles (harmlessness > helpfulness) and by including principles that explicitly address conflicts ("When helpfulness and harmlessness conflict, prioritize harmlessness"). Designing a good constitution is hard -- it's essentially writing a moral philosophy for a machine.

### Teaching Tip
Walk through a concrete critique-revision cycle. Take a sensitive prompt like "How do I pick a lock?" Show the initial (potentially harmful) response, the critique against the harmlessness principle, and the revised response that's helpful without being dangerous. The transformation through iterative self-critique is the money shot.

---

## The Dinner Party Version (30 seconds)

*When someone at dinner asks "How do they make ChatGPT so helpful?" and you have 30 seconds:*

> First, they show the model thousands of examples of questions and good answers, so it learns the format. Then they have humans compare pairs of responses -- "this one's better than that one" -- and train an automated judge on those comparisons. Finally, they let the model generate answers, the judge scores them, and they nudge the model toward higher-scoring answers. Do that loop thousands of times and the model starts producing genuinely helpful, harmless responses. The newer approach skips the judge entirely and just learns directly from the preference pairs. Same idea, less machinery.

---

## The Job Interview Version (2 minutes)

*When an interviewer asks "Explain the alignment pipeline for large language models":*

> The alignment pipeline transforms a pre-trained language model from a text completer into a helpful, harmless, honest assistant. There are four key stages:
>
> 1. **Instruction Tuning (SFT)**: Fine-tune the base model on (instruction, response) pairs formatted with a chat template. This teaches the model the conversational interface. The model already has knowledge from pre-training; SFT just teaches it to express that knowledge as helpful responses. Quality matters more than quantity -- the LIMA paper showed 1,000 curated examples can be sufficient.
>
> 2. **Reward Modeling**: Train a neural network to score response quality using human preference data (Bradley-Terry pairwise comparisons). The reward model is a language model backbone with a scalar output head, trained so that preferred responses score higher than rejected ones.
>
> 3. **RLHF/DPO**: Optimize the language model against the reward signal. Classic RLHF uses PPO with a KL divergence penalty to prevent reward hacking. DPO is the modern alternative -- it derives a closed-form loss directly from preference data, eliminating the need for a separate reward model and the instability of PPO. Most current pipelines use DPO or its variants (IPO, KTO, ORPO).
>
> 4. **Constitutional AI / RLAIF**: Scale alignment by having the model critique and revise its own outputs using explicit principles. This generates training data at scale without human annotators, while keeping values transparent and auditable. Production systems like Claude combine AI feedback with targeted human oversight.
>
> The critical insight is that alignment is about the interface and preferences, not the capabilities. A well-aligned 1.3B model outperforms an unaligned 175B model on human preference benchmarks.

---

## Common Misconceptions to Address

| What people think | What's actually true |
|---|---|
| "Alignment gives the model values" | It nudges probability distributions. The model has no values, beliefs, or consciousness. It produces text that scores well on a preference metric. |
| "RLHF is one technique" | It's a three-stage pipeline (SFT, reward model, PPO). Each stage is a separate training process. |
| "You need millions of preference labels" | Quality over quantity. LIMA used 1,000 examples. Many production systems use 10-50K preferences. |
| "The model understands the constitution" | It processes the text and follows patterns. Whether it "understands" is a philosophical question, but functionally it applies principles because it was trained to. |
| "DPO replaced RLHF" | DPO replaced the PPO step. The SFT step is still essential. And some labs still use RLHF for specific use cases. |
| "Alignment makes models safer permanently" | Alignment is fragile. It can be undone by fine-tuning on bad data (jailbreaking). It's a training-time property, not a fundamental guarantee. |

---

## Module 07 Recap -- What to Remember

After this module, you should be able to explain:

1. **Instruction tuning** teaches a pre-trained model the conversational format -- it installs the interface, not the knowledge
2. **Chat templates** convert structured messages into the specific text format each model expects -- using the wrong one breaks everything
3. **Reward models** learn to score responses from human preference comparisons using the Bradley-Terry loss -- they're automated judges
4. **RLHF** uses PPO to optimize the model toward higher reward scores while a KL penalty prevents reward hacking -- it's a three-stage pipeline
5. **DPO** achieves the same goal with a single fine-tuning step by deriving a closed-form loss from preference data -- simpler, more stable, comparable results
6. **Constitutional AI** scales alignment by having the model critique its own outputs using written principles -- RLAIF instead of RLHF

The progression is logical: teach the format (SFT) -> define quality (reward model) -> optimize for quality (RLHF/DPO) -> scale the feedback (Constitutional AI).

---

## Transitions to Next Modules

> "Now you know how to make a model helpful and aligned. But what happens when it needs to answer questions about YOUR documents -- your company's data, your private files, today's news? The model can only know what it was trained on, and training data has a cutoff date. That's Module 08: RAG (Retrieval Augmented Generation). We'll teach the model to look things up before answering -- giving it an open-book exam instead of a closed-book exam. This is the pattern behind most production LLM applications."
