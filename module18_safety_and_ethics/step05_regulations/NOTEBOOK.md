# Step 05: AI Regulations and Compliance

## Prerequisites
- AI safety fundamentals (Step 01)
- Bias and fairness concepts (Step 02)
- Responsible deployment practices (Step 04)

## The Big Idea

AI regulation is no longer theoretical. The **EU AI Act** became the first comprehensive AI law in 2024, with obligations starting in 2025. The **NIST AI Risk Management Framework** provides voluntary but influential guidance in the US. China has enacted multiple AI-specific regulations. Countries from Canada to Brazil to Japan are developing their own frameworks. If you build, deploy, or use AI systems, you need to understand the regulatory landscape -- not because compliance is exciting, but because non-compliance has real consequences: fines, liability, deployment restrictions, and reputational damage.

The EU AI Act takes a **risk-based approach**: AI systems are classified by risk level (unacceptable, high, limited, minimal), and obligations scale with risk. Unacceptable-risk systems (social scoring, real-time biometric surveillance) are banned outright. High-risk systems (hiring, credit scoring, medical devices) face strict requirements: risk assessments, data governance, transparency, human oversight, and robustness testing. General-purpose AI models (like large language models) have their own tier with transparency obligations that increase if they pose "systemic risk."

**Copyright and AI** is the other legal frontier. Training models on copyrighted data is being challenged in courts worldwide. The US Copyright Office has ruled that purely AI-generated content cannot be copyrighted. The EU AI Act requires disclosure of copyrighted training data. These issues affect everyone who trains, fine-tunes, or deploys AI systems.

Beyond specific regulations, **model cards**, **AI impact assessments**, and **transparency reports** are becoming standard practice (and in some cases, legally required). Understanding what goes into these documents -- and why they matter -- is essential for any practitioner who wants to deploy AI responsibly and legally.

## Key Concepts

### 1. EU AI Act Risk Classification

```
RISK LEVEL        | EXAMPLES                      | OBLIGATIONS
------------------|-------------------------------|------------------
UNACCEPTABLE      | Social scoring by govts       | BANNED
(Prohibited)      | Real-time remote biometric    |
                  | identification in public      |
                  | Emotion recognition at work   |
                  | Subliminal manipulation       |
                  |                               |
HIGH RISK         | Hiring/recruitment tools      | Full compliance:
                  | Credit scoring                | - Risk assessment
                  | Medical device AI             | - Data governance
                  | Critical infrastructure AI    | - Transparency
                  | Education (grading, access)   | - Human oversight
                  | Law enforcement               | - Robustness
                  | Immigration/asylum            | - Record keeping
                  |                               |
LIMITED RISK      | Chatbots (user-facing)        | Transparency:
                  | Emotion detection             | - Inform users they
                  | Deepfake generation           |   are interacting
                  |                               |   with AI
                  |                               | - Label AI content
                  |                               |
MINIMAL RISK      | Spam filters                  | No specific
                  | Recommendation systems        | obligations
                  | AI in video games             | (voluntary codes)
                  |                               |
GPAI              | Large language models          | Transparency:
(General-Purpose  | Foundation models             | - Technical docs
AI Models)        |                               | - Training data info
                  |                               | - Copyright compliance
                  | + SYSTEMIC RISK (>10^25 FLOP):| + Additional:
                  | GPT-4 class and above         | - Model evaluation
                  |                               | - Adversarial testing
                  |                               | - Incident reporting
                  |                               | - Cybersecurity
```

### 2. NIST AI Risk Management Framework (AI RMF)

```
Four core functions:

GOVERN                          MAP
+-------------------------+    +-------------------------+
| Establish AI governance |    | Identify and categorize |
| structures and policies |    | AI risks in context     |
|                         |    |                         |
| - Policies and processes|    | - Map intended uses     |
| - Roles and             |    | - Identify stakeholders |
|   responsibilities      |    | - Assess risk levels    |
| - Culture of            |    | - Consider benefits and |
|   responsible AI        |    |   harms                 |
+-------------------------+    +-------------------------+

MEASURE                         MANAGE
+-------------------------+    +-------------------------+
| Analyze, assess, and    |    | Allocate resources to   |
| track AI risks          |    | mitigate identified     |
|                         |    | risks                   |
| - Testing and           |    |                         |
|   evaluation            |    | - Risk treatment plans  |
| - Metrics and           |    | - Monitoring and        |
|   benchmarks            |    |   response              |
| - Independent audits    |    | - Documentation and     |
| - Bias and fairness     |    |   communication         |
|   assessments           |    | - Continuous            |
|                         |    |   improvement           |
+-------------------------+    +-------------------------+

Key characteristic: VOLUNTARY (not legally binding)
but increasingly expected by industry and courts.
```

### 3. Copyright and AI

```
KEY QUESTIONS (still being resolved in courts):

1. Is training on copyrighted data FAIR USE?
   US: major lawsuits pending (NYT v OpenAI, etc.)
   EU: training permitted with opt-out rights
   Japan: broadly permissive for training
   Outcome affects ALL model training

2. Can AI-generated content be copyrighted?
   US: no copyright for purely AI-generated content
   (Thaler v Perlmutter, 2023)
   Human authorship required
   "Significant creative control" may qualify

3. Who is liable for infringing outputs?
   If model generates copyrighted text verbatim
   -> Developer? Deployer? User? All three?
   Still largely unresolved

PRACTICAL IMPLICATIONS:
+----------------------------------------------+
| For model TRAINERS:                          |
|   - Document training data provenance        |
|   - Implement opt-out mechanisms             |
|   - Consider licensed/permissive data only   |
|   - Be prepared to disclose training sources |
+----------------------------------------------+
| For model DEPLOYERS:                         |
|   - Monitor for verbatim copyrighted output  |
|   - Implement output similarity checking     |
|   - Terms of service should address IP       |
|   - Indemnification considerations           |
+----------------------------------------------+
| For model USERS:                             |
|   - AI outputs may not be copyrightable      |
|   - Review outputs for potential infringement|
|   - Document human creative contribution     |
|   - Understand the model's training data     |
+----------------------------------------------+
```

### 4. AI Impact Assessments

```
Similar to environmental impact assessments:
evaluate potential harms BEFORE deployment.

COMPONENTS:
  1. SYSTEM DESCRIPTION
     - What does the AI system do?
     - What data does it use?
     - Who are the stakeholders?

  2. RISK IDENTIFICATION
     - Who could be harmed? How?
     - What biases might exist?
     - What happens when it fails?
     - Could it be misused?

  3. RISK ASSESSMENT
     - Likelihood x severity matrix
     - Per-stakeholder impact analysis
     - Vulnerable population considerations

  4. MITIGATION PLAN
     - Technical controls (filters, monitoring)
     - Process controls (human review, appeals)
     - Organizational controls (training, oversight)

  5. MONITORING PLAN
     - What metrics to track
     - Alert thresholds
     - Review cadence
     - Incident response plan

  6. ACCOUNTABILITY
     - Who is responsible for what
     - Escalation paths
     - Public reporting commitments

WHEN REQUIRED:
  - EU AI Act: mandatory for high-risk systems
  - NIST: recommended for all AI systems
  - Many organizations: internal policy requirement
```

### 5. Global Regulatory Landscape

```
JURISDICTION    | STATUS           | KEY FEATURES
----------------|------------------|----------------------------
EU              | Enacted (2024)   | Risk-based, comprehensive
                |                  | Obligations start 2025-2027
US              | Executive Order  | NIST framework, sector
                | + state laws     | specific rules emerging
                | (fragmented)     | CO, IL, NYC local laws
China           | Multiple laws    | Algorithm registration,
                | enacted          | deepfake labeling,
                |                  | GPAI content requirements
UK              | Sector-based     | No single AI law;
                | (evolving)       | regulators given AI powers
Canada          | Bill C-27        | AIDA (AI and Data Act)
                | (in progress)    | Risk-based approach
Brazil          | Bill 2338/2023   | Rights-based framework
                | (in progress)    |
Japan           | Guidelines       | Permissive, industry-led
                | (voluntary)      | AI Strategy Council
Singapore       | Voluntary        | Model AI Governance
                | framework        | Framework, sector guides

TREND: convergence toward risk-based classification
with varying levels of enforcement.
```

### 6. Open Source Model Licensing

```
Not all "open" models are truly open source:

LICENSE           | COMMERCIAL | MODIFY | RESTRICTIONS
------------------|------------|--------|------------------------
Apache 2.0        | Yes        | Yes    | Minimal (standard OSS)
(Mistral, Qwen)   |            |        |
Llama 3 License   | Yes*       | Yes    | *<700M MAU, usage
                  |            |        | policy restrictions
Gemma License     | Yes        | Yes    | Acceptable use policy,
                  |            |        | redistribution rules
CC-BY-NC          | No         | Yes    | Research only
GPT-style API TOS | Via API    | No     | No model weights,
                  | only       | access | usage limits

Key considerations:
  - License applies to BOTH weights and outputs in some cases
  - Fine-tuned derivatives may inherit base model license
  - Some licenses restrict specific use cases
  - License compliance is YOUR responsibility
```

### 7. Compliance Checklist by Deployment Scenario

```
SCENARIO: Customer service chatbot (EU-deployed)

Risk Level: LIMITED (chatbot) -> TRANSPARENCY REQUIRED

Mandatory:
  [x] Inform users they are talking to an AI
  [x] Label any AI-generated images/audio
  [x] GDPR compliance for user data
  [x] Record keeping of system design

Recommended:
  [x] Bias evaluation for customer demographics
  [x] Hallucination mitigation (RAG recommended)
  [x] Human escalation path
  [x] Content filtering for outputs

SCENARIO: AI resume screening tool (EU-deployed)

Risk Level: HIGH -> FULL COMPLIANCE REQUIRED

Mandatory:
  [x] Fundamental rights impact assessment
  [x] Risk management system documentation
  [x] Data governance (quality, bias testing)
  [x] Transparency: explain decisions to candidates
  [x] Human oversight (human can override AI)
  [x] Accuracy and robustness testing
  [x] Logging of all decisions (for audit)
  [x] Registration in EU database
```

## Code Walkthrough

**Files:** `compliance_checklist.py`

The code builds an interactive compliance assessment tool:

1. **Risk level classifier**: takes a deployment scenario description and classifies it under the EU AI Act risk framework (unacceptable, high, limited, minimal, GPAI).

2. **Compliance checklist generator**: given a risk level and deployment context, generates a comprehensive checklist of regulatory requirements and best practices.

3. **Model card template**: creates a structured model card that satisfies EU AI Act documentation requirements.

4. **Impact assessment generator**: produces an AI impact assessment template with sections for system description, risk identification, mitigation plans, and monitoring.

5. **Copyright compliance checker**: analyzes training data sources against copyright requirements.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module18_safety_and_ethics/step05_regulations
python compliance_checklist.py
```

No external dependencies required. Uses standard Python only.

## Exercises

### Exercise 1: Classify Your System
Take an AI system you've built or used (from this curriculum or elsewhere). Classify it under the EU AI Act risk framework. What obligations apply? Create the required documentation.

### Exercise 2: Write a Model Card
Create a complete model card for one of the models from this curriculum (e.g., the CNN from Module 16, the fine-tuned model from Module 5). Include all sections: model details, intended use, limitations, evaluation, ethical considerations.

### Exercise 3: Impact Assessment
Conduct a full AI impact assessment for a hypothetical deployment: an AI system that helps universities screen graduate school applications. Who are the stakeholders? What are the risks? How would you mitigate them?

### Exercise 4: Copyright Audit
Audit the training data of a model you've worked with. What are the data sources? Are they copyrighted? What licenses apply? Would the model comply with EU AI Act training data disclosure requirements?

### Exercise 5: Regulatory Gap Analysis
Compare the EU AI Act and NIST AI RMF side by side for a high-risk AI system (e.g., medical diagnosis). What does the EU Act require that NIST doesn't? What does NIST recommend that the EU Act doesn't mandate? Which framework is more comprehensive?

## Key Takeaway

AI regulation is real and accelerating. The EU AI Act's risk-based classification determines obligations ranging from transparency (limited risk) to full compliance documentation (high risk) to outright prohibition (unacceptable risk). NIST provides complementary voluntary guidance through the AI RMF's Govern-Map-Measure-Manage framework. Copyright law is being actively litigated with global implications for training data. Practitioners need to classify their systems, understand applicable obligations, document compliance, and prepare for a regulatory landscape that will only grow more complex. Compliance is not a checkbox exercise -- it is an ongoing process of risk assessment, mitigation, monitoring, and transparent communication with stakeholders.
