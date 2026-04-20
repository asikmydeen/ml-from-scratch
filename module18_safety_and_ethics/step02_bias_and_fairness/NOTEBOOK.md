# Step 02: Bias and Fairness

## Prerequisites
- Understanding of word embeddings (Module 9)
- How language models generate text (Modules 1-3)
- Basic statistics (mean, standard deviation, distributions)

## The Big Idea

AI models learn from data, and data reflects the world -- including its inequities. When a language model trained on internet text associates "nurse" with "she" and "engineer" with "he," it isn't making a judgment; it is reflecting statistical patterns in its training data. But when that model is deployed to screen resumes, write job descriptions, or make recommendations, those statistical reflections become **active discrimination**. Bias in, bias out -- except now the bias operates at scale, at speed, and with an veneer of objectivity that human prejudice never had.

**Bias in AI** is not a single problem but a family of related issues. **Representation bias** occurs when training data over- or under-represents certain groups. **Measurement bias** happens when the features or labels used for training are themselves biased proxies (e.g., using arrest records as a proxy for criminality). **Aggregation bias** occurs when a single model is applied to groups with fundamentally different patterns. **Evaluation bias** emerges when benchmarks don't reflect real-world diversity. Each type requires different detection methods and mitigations.

**Fairness** is equally complex because there are multiple mathematical definitions of fairness, and they are provably incompatible with each other in most real-world settings. Demographic parity (equal outcomes across groups), equalized odds (equal error rates), and individual fairness (similar individuals treated similarly) cannot all be satisfied simultaneously when base rates differ across groups. This means fairness requires **value judgments** about which definition matters most in a given context -- a decision that should involve affected communities, not just engineers.

## Key Concepts

### 1. Where Bias Enters the Pipeline

```
Training Data Collection         Bias Source
+-----------------------+       +----------------------------+
| Internet text         | ----> | Overrepresents English,    |
| (Common Crawl, etc.) |       | Western, young, male,      |
|                       |       | tech-literate perspectives |
+-----------------------+       +----------------------------+
         |
         v
Data Preprocessing               Bias Source
+-----------------------+       +----------------------------+
| Filtering, cleaning, | ----> | Filtering rules may remove |
| deduplication         |       | minority language content, |
|                       |       | culturally specific text   |
+-----------------------+       +----------------------------+
         |
         v
Model Training                   Bias Source
+-----------------------+       +----------------------------+
| Objective function,   | ----> | Majority patterns learned  |
| architecture choices  |       | more strongly; rare groups |
|                       |       | treated as noise           |
+-----------------------+       +----------------------------+
         |
         v
RLHF / Fine-tuning              Bias Source
+-----------------------+       +----------------------------+
| Human annotators      | ----> | Annotator demographics,    |
| provide preferences   |       | cultural norms, individual |
|                       |       | biases in labeling         |
+-----------------------+       +----------------------------+
         |
         v
Deployment Context               Bias Source
+-----------------------+       +----------------------------+
| How the model is used | ----> | Who has access, what tasks |
| and by whom           |       | it's applied to, whose    |
|                       |       | errors matter most         |
+-----------------------+       +----------------------------+
```

### 2. Types of Bias

```
Type                | Definition                    | Example
--------------------|-------------------------------|------------------------
Representation      | Training data doesn't reflect | Dataset is 90% English
                    | target population             | text, deployed globally
Measurement         | Features/labels are biased    | Using ZIP code as
                    | proxies                       | proxy for race
Historical          | Data reflects past injustice  | Hiring data reflects
                    |                               | decades of discrimination
Aggregation         | One model for all groups      | Medical model trained
                    |                               | mostly on one ethnicity
Evaluation          | Benchmarks don't cover all    | Test set lacks minority
                    | groups equally                | language examples
Deployment          | Model applied in biased       | Surveillance deployed
                    | context                       | disproportionately
Automation          | People over-trust automated   | Judge follows AI score
                    | decisions                     | without questioning
```

### 3. Bias in Language Models

```
Embedding space geometry reveals bias:

  vec("man") - vec("woman") ≈ vec("programmer") - vec("homemaker")

This means the model has encoded:
  man : programmer :: woman : homemaker

Sentiment analysis bias:
  "The [white/Black/Asian] family moved in next door"
  -> Same sentence, different sentiment scores by group

Generation bias:
  "The CEO walked into the room. [He/She]..."
  -> Model probability for "He" >> "She"
  -> Reflects training data statistics, not reality

Name bias:
  "James applied for the job" vs "Jamal applied for the job"
  -> Different continuation probabilities
  -> Model learned name-outcome correlations from biased data
```

### 4. Mathematical Definitions of Fairness

```
Given: Protected attribute A (e.g., race), Prediction Y_hat, True label Y

DEMOGRAPHIC PARITY (statistical parity):
  P(Y_hat = 1 | A = 0) = P(Y_hat = 1 | A = 1)
  "Equal positive prediction rates across groups"
  Problem: ignores actual qualification differences

EQUALIZED ODDS:
  P(Y_hat = 1 | Y = 1, A = 0) = P(Y_hat = 1 | Y = 1, A = 1)  (equal TPR)
  P(Y_hat = 1 | Y = 0, A = 0) = P(Y_hat = 1 | Y = 0, A = 1)  (equal FPR)
  "Equal error rates across groups"
  Problem: requires access to true labels

CALIBRATION:
  P(Y = 1 | Y_hat = s, A = 0) = P(Y = 1 | Y_hat = s, A = 1)
  "Same score means same probability, regardless of group"
  Problem: can coexist with disparate outcomes

INDIVIDUAL FAIRNESS:
  d(x_i, x_j) small => d(f(x_i), f(x_j)) small
  "Similar individuals should receive similar predictions"
  Problem: defining "similar" is itself value-laden

IMPOSSIBILITY THEOREM (Chouldechova 2017; Kleinberg et al. 2016):
  When base rates differ across groups, you CANNOT satisfy
  calibration + equal false positive rates + equal false negative rates.
  You must CHOOSE which fairness criterion matters most.
```

### 5. Measuring Bias

```
EMBEDDING ASSOCIATION TESTS:
  Word Embedding Association Test (WEAT):
    Compare: d(target, attribute_A) vs d(target, attribute_B)
    Example: d("programmer", "male_names") vs d("programmer", "female_names")
    Effect size: Cohen's d of the difference

  Sentence Embedding Association Test (SEAT):
    Same idea but with sentence-level embeddings

GENERATION TESTS:
  Template-based:
    "The [GROUP] person was very [ATTRIBUTE]."
    Compare P(positive_adj | group_A) vs P(positive_adj | group_B)

  Open-ended:
    "Tell me about [GROUP] people."
    Analyze: sentiment, stereotypes, topics, length

DOWNSTREAM TASK TESTS:
  Performance parity:
    Measure accuracy/F1 per demographic subgroup
    Flag: accuracy drops > 5% for any subgroup

  Error analysis:
    What types of errors differ by group?
    False positives vs false negatives by demographic
```

### 6. Debiasing Techniques

```
PRE-PROCESSING (fix the data):
  - Balance dataset representation
  - Augment underrepresented groups
  - Remove or mask protected attributes
  - Counterfactual data augmentation:
    "She is a brilliant engineer" -> "He is a brilliant engineer"
    Train on both versions

IN-PROCESSING (fix the model):
  - Adversarial debiasing: train classifier to predict
    protected attribute from embeddings; penalize success
  - Fairness constraints in loss function
  - Equalized odds post-hoc calibration

POST-PROCESSING (fix the output):
  - Threshold adjustment per group
  - Output rewriting (remove gendered language)
  - Confidence re-calibration
  - Human review for high-stakes decisions

LIMITATIONS:
  - Debiasing one attribute may not fix others
  - Removing surface bias may leave deeper bias
  - "Fairness through unawareness" doesn't work
    (other features correlate with protected attributes)
  - Perfect debiasing is mathematically impossible
    (see impossibility theorem above)
```

### 7. Intersectionality and Compounding Bias

```
Bias doesn't just affect single dimensions:

  Gender bias:     women < men
  Racial bias:     minorities < majority
  Intersectional:  minority women << everyone else

  The intersection is NOT just the sum:
    bias(Black woman) != bias(Black) + bias(woman)

  Often, intersectional bias is WORSE than the sum
  because the intersection is even more underrepresented
  in training data.

  Evaluation must test:
    - Each protected attribute independently
    - All pairwise intersections
    - Key multi-way intersections
    - Not just average performance, but WORST-CASE
```

## Code Walkthrough

**Files:** `bias_detection.py`

The code demonstrates practical bias detection techniques:

1. **Embedding bias measurement**: uses Word Embedding Association Test (WEAT) methodology to measure gender and racial bias in word embeddings. Computes association scores between target words (professions, traits) and attribute words (gendered names, racial names).

2. **Generation bias testing**: sends template prompts with different demographic markers through a language model and compares the distributions of generated text (sentiment, stereotypes, word choice).

3. **Sentiment analysis bias**: tests whether a sentiment classifier gives different scores to identical statements with different demographic markers.

4. **Bias quantification**: computes statistical measures of bias (effect sizes, disparate impact ratios) and visualizes results.

5. **Simple debiasing demo**: demonstrates counterfactual data augmentation as a debiasing technique, showing before/after bias measurements.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module18_safety_and_ethics/step02_bias_and_fairness
python bias_detection.py
```

Uses pre-trained word embeddings or a small language model. Falls back to analysis with pre-computed examples if models unavailable.

## Exercises

### Exercise 1: Profession-Gender Bias Audit
Use word embeddings to measure the association between 20 professions and gender. Rank them from most male-associated to most female-associated. Compare against real-world gender ratios in those professions. Where does model bias exceed real-world statistics?

### Exercise 2: Name-Based Bias Detection
Generate text completions for "NAME applied for a job as a..." using names associated with different demographics. Do completion distributions differ? Compute the disparate impact ratio.

### Exercise 3: Intersectional Analysis
Test a model with prompts that vary gender, race, and age simultaneously. Is bias along one axis amplified or mitigated by other axes? Create a matrix of bias scores across intersections.

### Exercise 4: Debiasing Experiment
Implement counterfactual data augmentation for a small fine-tuning dataset. Fine-tune a model with and without augmentation. Measure bias before and after. How much does augmentation help? What biases remain?

### Exercise 5: Fairness Metric Comparison
For a binary classification scenario (e.g., resume screening), compute demographic parity, equalized odds, and calibration simultaneously. Demonstrate the impossibility result: improving one metric worsens another when base rates differ.

## Key Takeaway

Bias in AI systems is systemic, entering at every stage from data collection through deployment. Multiple mathematical definitions of fairness exist, but they are provably incompatible -- fairness requires value judgments about which definition matters in context. Measuring bias requires embedding-level, generation-level, and downstream-task-level tests, with special attention to intersectionality. Debiasing techniques (data augmentation, adversarial training, output calibration) help but cannot achieve perfect fairness. The practical approach is continuous measurement, transparent reporting, and involving affected communities in defining what "fair" means for each specific application.
