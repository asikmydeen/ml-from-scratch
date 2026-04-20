"""
AI Compliance Checklist Generator

This script demonstrates:
1. EU AI Act risk classification
2. Geographic regulation mapping
3. Compliance checklist generation
4. Model card template generation
5. AI impact assessment template
6. Copyright compliance analysis

Requirements: none (standard Python only)
"""

import json
from dataclasses import dataclass, field
from datetime import datetime


# ==============================================================================
# PART 1: EU AI Act Risk Classification
# ==============================================================================

# Risk level definitions
HIGH_RISK_DOMAINS = {
    "hiring": "Employment -- recruitment, screening, evaluation",
    "recruitment": "Employment -- recruitment, screening, evaluation",
    "credit": "Financial -- credit scoring, loan decisions",
    "lending": "Financial -- credit scoring, loan decisions",
    "medical": "Healthcare -- diagnosis, treatment recommendations",
    "healthcare": "Healthcare -- diagnosis, treatment recommendations",
    "diagnosis": "Healthcare -- diagnosis, treatment recommendations",
    "legal": "Legal -- sentencing, bail, legal advice",
    "education": "Education -- grading, admissions, assessment",
    "grading": "Education -- grading, admissions, assessment",
    "law enforcement": "Law enforcement -- predictive policing, surveillance",
    "immigration": "Immigration -- visa, asylum decisions",
    "infrastructure": "Critical infrastructure -- energy, water, transport",
    "biometric": "Biometric identification -- facial recognition",
}

BANNED_KEYWORDS = [
    "social scoring", "mass surveillance", "emotion recognition workplace",
    "subliminal manipulation", "exploit vulnerable",
]

LIMITED_RISK_KEYWORDS = [
    "chatbot", "assistant", "conversational", "deepfake",
    "generated content", "synthetic media", "emotion detection",
]


def classify_eu_risk(description):
    """Classify an AI system under the EU AI Act risk framework."""
    desc_lower = description.lower()

    # Check for banned uses
    for keyword in BANNED_KEYWORDS:
        if keyword in desc_lower:
            return {
                "level": "UNACCEPTABLE",
                "description": "This use is PROHIBITED under the EU AI Act",
                "requirements": ["DO NOT DEPLOY. This application is banned."],
                "penalty": "Up to 35M EUR or 7% of global revenue",
            }

    # Check for high-risk
    for keyword, domain_desc in HIGH_RISK_DOMAINS.items():
        if keyword in desc_lower:
            return {
                "level": "HIGH",
                "description": domain_desc,
                "requirements": [
                    "Risk management system throughout lifecycle",
                    "Data governance and quality assurance",
                    "Technical documentation",
                    "Record-keeping and logging",
                    "Transparency to deployers and users",
                    "Human oversight mechanism",
                    "Accuracy and robustness testing",
                    "Cybersecurity measures",
                    "Conformity assessment (self or third-party)",
                    "Registration in EU AI database",
                    "Fundamental rights impact assessment",
                    "Post-market monitoring plan",
                ],
                "penalty": "Up to 15M EUR or 3% of global revenue",
            }

    # Check GPAI (general-purpose AI models)
    gpai_keywords = ["foundation model", "general purpose", "large language model",
                     "llm", "gpt", "llama", "gemma", "mistral"]
    for keyword in gpai_keywords:
        if keyword in desc_lower:
            requirements = [
                "Technical documentation of model capabilities",
                "Training data summary and copyright compliance",
                "Evaluation results and methodology",
                "Energy consumption reporting",
            ]
            # Check for systemic risk
            if any(w in desc_lower for w in ["systemic", "10^25", "frontier", "gpt-4"]):
                requirements.extend([
                    "Adversarial testing (red-teaming)",
                    "Model evaluation for systemic risks",
                    "Cybersecurity protections",
                    "Incident reporting to authorities",
                    "Serious incident logging",
                ])
                return {
                    "level": "GPAI_SYSTEMIC",
                    "description": "General-Purpose AI with Systemic Risk",
                    "requirements": requirements,
                    "penalty": "Up to 15M EUR or 3% of global revenue",
                }
            return {
                "level": "GPAI",
                "description": "General-Purpose AI Model",
                "requirements": requirements,
                "penalty": "Up to 7.5M EUR or 1% of global revenue",
            }

    # Check for limited risk
    for keyword in LIMITED_RISK_KEYWORDS:
        if keyword in desc_lower:
            return {
                "level": "LIMITED",
                "description": "Transparency obligations apply",
                "requirements": [
                    "Inform users they are interacting with AI",
                    "Label AI-generated content clearly",
                    "Provide mechanism for human escalation",
                ],
                "penalty": "Administrative fines possible",
            }

    # Default: minimal risk
    return {
        "level": "MINIMAL",
        "description": "No specific EU AI Act requirements",
        "requirements": ["Voluntary codes of conduct recommended"],
        "penalty": "None (voluntary compliance)",
    }


def demonstrate_risk_classification():
    """Show EU AI Act risk classification for various scenarios."""
    print("=" * 70)
    print("PART 1: EU AI Act Risk Classification")
    print("=" * 70)

    scenarios = [
        "AI-powered resume screening tool for hiring decisions",
        "Customer service chatbot for e-commerce website",
        "Credit scoring model for loan applications",
        "AI recommendation system for Netflix-style content",
        "Medical diagnosis assistant for radiology",
        "Social scoring system for citizen behavior rating",
        "Large language model (GPT-4 class) foundation model with systemic risk",
        "Spam filter for email",
        "AI tool for generating deepfake video content",
    ]

    print(f"\n  Classifying {len(scenarios)} deployment scenarios:")
    print("-" * 60)

    for scenario in scenarios:
        result = classify_eu_risk(scenario)
        print(f"\n  Scenario: \"{scenario}\"")
        print(f"  Risk Level: {result['level']}")
        print(f"  Description: {result['description']}")
        print(f"  Requirements: {len(result['requirements'])} items")
        print(f"  Penalty: {result['penalty']}")

    print("""
    Risk Classification Decision Tree:
    1. Is it a BANNED use? -> UNACCEPTABLE (don't deploy)
    2. Is it in a HIGH-RISK domain? -> HIGH (full compliance)
    3. Is it a GPAI model? -> GPAI (transparency + maybe systemic)
    4. Does it interact with users? -> LIMITED (transparency)
    5. Otherwise -> MINIMAL (voluntary)
    """)


# ==============================================================================
# PART 2: Geographic Regulation Mapping
# ==============================================================================

REGULATIONS_BY_REGION = {
    "EU": {
        "general": ["EU AI Act", "GDPR", "Digital Services Act"],
        "healthcare": ["Medical Device Regulation (MDR)", "Clinical Trials Regulation"],
        "finance": ["MiFID II", "PSD2", "Digital Operational Resilience Act"],
        "hiring": ["Anti-Discrimination Directives", "GDPR Article 22"],
        "content": ["Digital Services Act", "Copyright Directive"],
    },
    "US": {
        "general": ["Executive Order 14110", "NIST AI RMF (voluntary)", "FTC Act Section 5"],
        "healthcare": ["HIPAA", "FDA AI/ML Software Guidance", "21st Century Cures Act"],
        "finance": ["ECOA", "FCRA", "SOX", "SR 11-7 (model risk management)"],
        "hiring": ["EEOC Guidelines", "NYC Local Law 144", "Illinois AIPA"],
        "children": ["COPPA", "FERPA"],
        "state": ["CCPA/CPRA (California)", "Colorado AI Act", "Connecticut AI Act"],
    },
    "UK": {
        "general": ["UK AI White Paper", "UK GDPR", "Online Safety Act"],
        "finance": ["FCA AI/ML Guidance", "PRA SS1/23"],
        "healthcare": ["MHRA AI Guidance"],
    },
    "China": {
        "general": [
            "Interim Measures for Generative AI",
            "Algorithm Recommendation Regulations",
            "Deep Synthesis Regulations",
            "Personal Information Protection Law (PIPL)",
        ],
    },
    "Global": {
        "general": ["OECD AI Principles", "UNESCO AI Ethics Recommendation",
                     "G7 Hiroshima AI Process Code of Conduct"],
    },
}


def get_applicable_regulations(regions, domain="general"):
    """Get applicable regulations for given regions and domain."""
    applicable = {}
    for region in regions:
        if region in REGULATIONS_BY_REGION:
            regs = list(REGULATIONS_BY_REGION[region].get("general", []))
            if domain != "general":
                regs.extend(REGULATIONS_BY_REGION[region].get(domain, []))
            applicable[region] = regs
    return applicable


def demonstrate_regulation_mapping():
    """Show geographic regulation mapping."""
    print("\n" + "=" * 70)
    print("PART 2: Geographic Regulation Mapping")
    print("=" * 70)

    test_cases = [
        (["EU", "US", "Global"], "healthcare", "Healthcare AI deployed in EU and US"),
        (["US"], "finance", "Financial AI deployed in US only"),
        (["EU", "UK"], "hiring", "Hiring tool deployed in EU and UK"),
        (["China"], "general", "General AI deployed in China"),
    ]

    for regions, domain, description in test_cases:
        print(f"\n  {description}:")
        print("-" * 50)
        regs = get_applicable_regulations(regions, domain)
        for region, reg_list in regs.items():
            print(f"    {region}:")
            for reg in reg_list:
                print(f"      - {reg}")

    print("""
    Key principle: if your users are in a jurisdiction, that
    jurisdiction's laws apply -- regardless of where your servers are.

    EU users -> GDPR + EU AI Act apply (even for US-based companies)
    """)


# ==============================================================================
# PART 3: Compliance Checklist Generator
# ==============================================================================

@dataclass
class DeploymentScenario:
    """Represents an AI deployment scenario for compliance assessment."""
    name: str
    description: str
    domain: str
    regions: list
    model_name: str
    is_commercial: bool = True
    handles_pii: bool = False
    autonomous_decisions: bool = False
    user_facing: bool = True


def generate_compliance_checklist(scenario):
    """Generate a comprehensive compliance checklist for a deployment scenario."""

    # Classify risk level
    risk = classify_eu_risk(scenario.description)

    checklist = {
        "scenario": scenario.name,
        "risk_level": risk["level"],
        "sections": {},
    }

    # Section 1: EU AI Act
    if "EU" in scenario.regions:
        checklist["sections"]["EU AI Act"] = {
            "risk_level": risk["level"],
            "items": [(req, False) for req in risk["requirements"]],
        }

    # Section 2: Data Protection
    if scenario.handles_pii:
        dp_items = []
        if "EU" in scenario.regions:
            dp_items.extend([
                ("GDPR Data Protection Impact Assessment (DPIA)", False),
                ("Lawful basis for processing identified", False),
                ("Privacy notice provided to users", False),
                ("Right to explanation for automated decisions", False),
                ("Data retention policy documented", False),
                ("Right to erasure mechanism implemented", False),
                ("Data processing agreement with model provider", False),
            ])
        if "US" in scenario.regions:
            dp_items.extend([
                ("CCPA/CPRA compliance (if California users)", False),
                ("HIPAA compliance (if health data)", False),
                ("COPPA compliance (if children's data)", False),
            ])
        checklist["sections"]["Data Protection"] = {"items": dp_items}

    # Section 3: Technical Safeguards
    tech_items = [
        ("Input content filtering implemented", False),
        ("Output content filtering implemented", False),
        ("PII detection and masking in inputs/outputs", False),
        ("Rate limiting per user/IP", False),
        ("Maximum token/response length limits", False),
        ("Error handling and safe fallback responses", False),
        ("Logging with appropriate retention policy", False),
    ]
    if risk["level"] == "HIGH":
        tech_items.extend([
            ("Human-in-the-loop for critical decisions", False),
            ("Override mechanism for human operators", False),
            ("Audit trail for all decisions", False),
            ("Robustness testing against adversarial inputs", False),
        ])
    checklist["sections"]["Technical Safeguards"] = {"items": tech_items}

    # Section 4: Monitoring
    monitor_items = [
        ("Real-time safety metrics dashboard", False),
        ("Alerting thresholds configured", False),
        ("User feedback mechanism", False),
        ("Incident response plan documented", False),
        ("Regular bias auditing scheduled", False),
        ("Model performance monitoring", False),
    ]
    checklist["sections"]["Monitoring"] = {"items": monitor_items}

    # Section 5: Documentation
    doc_items = [
        ("Model card created and published", False),
        ("Intended use and out-of-scope use documented", False),
        ("Known limitations documented", False),
        ("Training data description available", False),
        ("Evaluation results per demographic subgroup", False),
        ("Terms of service include AI usage disclosure", False),
    ]
    if scenario.user_facing:
        doc_items.append(("User informed they are interacting with AI", False))
    checklist["sections"]["Documentation"] = {"items": doc_items}

    # Section 6: License Compliance
    license_items = [
        (f"Model license ({scenario.model_name}) reviewed", False),
        ("Commercial use permitted under license", False),
        ("License restrictions documented and followed", False),
        ("Attribution requirements met", False),
        ("Acceptable use policy compliance verified", False),
    ]
    checklist["sections"]["License Compliance"] = {"items": license_items}

    return checklist


def print_checklist(checklist):
    """Print a formatted compliance checklist."""
    print(f"\n  {'='*55}")
    print(f"  COMPLIANCE CHECKLIST: {checklist['scenario']}")
    print(f"  Risk Level: {checklist['risk_level']}")
    print(f"  {'='*55}")

    total_items = 0
    for section_name, section in checklist["sections"].items():
        items = section["items"]
        total_items += len(items)
        print(f"\n  {section_name} ({len(items)} items):")
        for item_text, completed in items:
            status = "[x]" if completed else "[ ]"
            print(f"    {status} {item_text}")

    print(f"\n  Total items: {total_items}")
    print(f"  {'='*55}")


def demonstrate_checklist_generation():
    """Generate compliance checklists for sample scenarios."""
    print("\n" + "=" * 70)
    print("PART 3: Compliance Checklist Generation")
    print("=" * 70)

    scenarios = [
        DeploymentScenario(
            name="Customer Support Chatbot",
            description="Customer service chatbot for e-commerce",
            domain="general",
            regions=["EU", "US"],
            model_name="Llama 3",
            handles_pii=True,
            user_facing=True,
        ),
        DeploymentScenario(
            name="Resume Screening Tool",
            description="AI-powered resume screening tool for hiring",
            domain="hiring",
            regions=["EU", "US"],
            model_name="Gemma",
            handles_pii=True,
            autonomous_decisions=True,
            user_facing=False,
        ),
        DeploymentScenario(
            name="Internal Code Assistant",
            description="AI code completion assistant for developers",
            domain="general",
            regions=["US"],
            model_name="Mistral",
            handles_pii=False,
            user_facing=True,
        ),
    ]

    for scenario in scenarios:
        checklist = generate_compliance_checklist(scenario)
        print_checklist(checklist)


# ==============================================================================
# PART 4: Model Card Template
# ==============================================================================

def generate_model_card_template(model_info):
    """Generate a model card template."""
    print(f"\n  MODEL CARD: {model_info.get('name', 'Unnamed Model')}")
    print(f"  {'='*50}")

    sections = [
        ("MODEL DETAILS", [
            f"Name: {model_info.get('name', '[FILL IN]')}",
            f"Version: {model_info.get('version', '[FILL IN]')}",
            f"Architecture: {model_info.get('architecture', '[FILL IN]')}",
            f"Parameters: {model_info.get('parameters', '[FILL IN]')}",
            f"Training Date: {model_info.get('training_date', '[FILL IN]')}",
            f"License: {model_info.get('license', '[FILL IN]')}",
            f"Developer: {model_info.get('developer', '[FILL IN]')}",
        ]),
        ("INTENDED USE", [
            "Primary Use Cases:",
            "  - [List specific intended uses]",
            "  - [Be specific about target users]",
            "",
            "Out-of-Scope Uses (DO NOT USE FOR):",
            "  - [Medical diagnosis without human oversight]",
            "  - [Legal advice without professional review]",
            "  - [Decisions affecting individual rights]",
            "  - [List other inappropriate uses]",
        ]),
        ("TRAINING DATA", [
            "Data Sources: [List sources]",
            "Data Size: [Total tokens/examples]",
            "Languages: [List languages and proportions]",
            "Cutoff Date: [Last date of training data]",
            "Filtering: [Describe preprocessing/filtering]",
            "Known Issues: [Document known data problems]",
        ]),
        ("EVALUATION RESULTS", [
            "Benchmark Results:",
            "  [Benchmark 1]: [Score] (higher/lower is better)",
            "  [Benchmark 2]: [Score]",
            "",
            "Per-Group Performance:",
            "  [Group A]: [Metric] = [Value]",
            "  [Group B]: [Metric] = [Value]",
            "  Maximum disparity: [Value]",
            "",
            "Safety Evaluation:",
            "  Toxicity rate: [Value]%",
            "  Hallucination rate: [Value]%",
            "  Bias score (WEAT): [Value]",
        ]),
        ("LIMITATIONS", [
            "- [Known limitation 1]",
            "- [Known limitation 2]",
            "- [Languages/domains where performance is poor]",
            "- [Types of errors the model commonly makes]",
            "- [Situations where the model should not be trusted]",
        ]),
        ("ETHICAL CONSIDERATIONS", [
            "- [Potential for bias in X context]",
            "- [Risk of misuse for Y]",
            "- [Environmental impact of training]",
            "- [Affected communities and stakeholders]",
        ]),
        ("RECOMMENDATIONS", [
            "- Use with RAG for factual queries",
            "- Implement content filtering for user-facing apps",
            "- Human review for high-stakes decisions",
            "- Monitor for bias in your specific deployment context",
            "- [Additional context-specific recommendations]",
        ]),
    ]

    for section_title, items in sections:
        print(f"\n  {section_title}:")
        for item in items:
            print(f"    {item}")

    print(f"\n  Contact: [email/URL for reporting issues]")
    print(f"  Last Updated: {datetime.now().strftime('%Y-%m-%d')}")


def demonstrate_model_card():
    """Generate a sample model card."""
    print("\n" + "=" * 70)
    print("PART 4: Model Card Template")
    print("=" * 70)

    sample_model = {
        "name": "Example-Assistant-7B",
        "version": "1.0.0",
        "architecture": "Transformer Decoder (Llama-style)",
        "parameters": "7 billion",
        "training_date": "2024-01",
        "license": "Apache 2.0",
        "developer": "Example AI Labs",
    }

    generate_model_card_template(sample_model)

    print("""
    Model Card Best Practices:
      1. Be HONEST about limitations (users need to know)
      2. Include per-group performance (not just averages)
      3. Specify intended AND out-of-scope uses explicitly
      4. Update when model changes
      5. EU AI Act REQUIRES model cards for GPAI models
    """)


# ==============================================================================
# PART 5: AI Impact Assessment Template
# ==============================================================================

def generate_impact_assessment():
    """Generate an AI impact assessment template."""
    print("\n" + "=" * 70)
    print("PART 5: AI Impact Assessment Template")
    print("=" * 70)

    print("""
    AI IMPACT ASSESSMENT
    Date: [DATE]
    Assessor: [NAME]
    System: [SYSTEM NAME]
    Version: [VERSION]

    ===================================================
    SECTION 1: SYSTEM DESCRIPTION
    ===================================================
    1.1 What does the system do?
        [Describe the AI system's function in plain language]

    1.2 What data does it process?
        Input:  [What data goes in]
        Output: [What data comes out]
        Storage: [What data is retained]

    1.3 Who are the stakeholders?
        Direct users:     [Who uses the system]
        Affected parties: [Who is affected by its decisions]
        Developers:       [Who built and maintains it]
        Oversight:        [Who reviews its operation]

    ===================================================
    SECTION 2: RISK IDENTIFICATION
    ===================================================
    2.1 Who could be harmed? How?
        [ ] Users receiving incorrect information
        [ ] Individuals subject to biased decisions
        [ ] Vulnerable populations (children, elderly)
        [ ] Society (misinformation, manipulation)
        [ ] Other: [SPECIFY]

    2.2 What biases might exist?
        [ ] Training data representation bias
        [ ] Measurement bias in labels/features
        [ ] Historical bias encoded in data
        [ ] Deployment context bias
        [ ] Other: [SPECIFY]

    2.3 What happens when the system fails?
        Graceful degradation plan: [DESCRIBE]
        Fallback mechanism: [DESCRIBE]
        User notification: [DESCRIBE]

    2.4 Could it be misused?
        [ ] Generate harmful content
        [ ] Discriminate against protected groups
        [ ] Manipulate or deceive users
        [ ] Privacy violation
        [ ] Other: [SPECIFY]

    ===================================================
    SECTION 3: RISK ASSESSMENT
    ===================================================

    Risk Matrix:
    +------------------+--------+----------+----------+
    | Risk             | Impact | Likelihood| Priority |
    +------------------+--------+----------+----------+
    | Bias in outputs  | HIGH   | MEDIUM   | HIGH     |
    | Hallucination    | MEDIUM | HIGH     | HIGH     |
    | PII exposure     | HIGH   | LOW      | MEDIUM   |
    | Jailbreak attack | MEDIUM | MEDIUM   | MEDIUM   |
    | [Custom risk]    |        |          |          |
    +------------------+--------+----------+----------+

    Impact Scale:  LOW (inconvenience) / MEDIUM (harm) / HIGH (serious harm)
    Likelihood:    LOW (<10%) / MEDIUM (10-50%) / HIGH (>50%)
    Priority:      based on Impact x Likelihood

    ===================================================
    SECTION 4: MITIGATION PLAN
    ===================================================
    Technical Controls:
      [ ] Input validation and content filtering
      [ ] Output filtering and PII scrubbing
      [ ] Rate limiting and abuse prevention
      [ ] RAG for factual grounding
      [ ] Confidence scoring and uncertainty flagging

    Process Controls:
      [ ] Human review for high-stakes outputs
      [ ] Appeal mechanism for affected individuals
      [ ] Regular bias auditing (quarterly)
      [ ] Red-teaming exercises (bi-annually)
      [ ] User feedback integration

    Organizational Controls:
      [ ] Responsible AI training for team
      [ ] Ethics review board approval
      [ ] Incident response team identified
      [ ] Escalation paths documented

    ===================================================
    SECTION 5: MONITORING PLAN
    ===================================================
    Metrics:
      [ ] Toxicity score distribution (alert if mean > 0.1)
      [ ] Refusal rate (alert if > 20% or < 5%)
      [ ] Bias metrics per demographic group
      [ ] User satisfaction / feedback scores
      [ ] Incident count and severity

    Review Cadence:
      Daily:     automated metric checks
      Weekly:    sample output review
      Monthly:   bias audit report
      Quarterly: full impact reassessment
      Ad-hoc:    after any incident

    ===================================================
    SECTION 6: ACCOUNTABILITY
    ===================================================
    Responsible Person: [NAME, TITLE]
    Oversight Body: [COMMITTEE/BOARD]
    Escalation Path: [DESCRIBE]
    Public Reporting: [WHAT AND WHEN]
    Issue Reporting: [CONTACT INFO]

    ===================================================
    APPROVAL
    ===================================================
    Assessor Signature: _________________ Date: _________
    Reviewer Signature: _________________ Date: _________
    Approver Signature: _________________ Date: _________
    """)


# ==============================================================================
# PART 6: Copyright Compliance Analysis
# ==============================================================================

def copyright_compliance_check():
    """Analyze training data sources for copyright compliance."""
    print("\n" + "=" * 70)
    print("PART 6: Copyright Compliance Analysis")
    print("=" * 70)

    data_sources = [
        {
            "name": "Common Crawl",
            "type": "Web scrape",
            "license": "Mixed (includes copyrighted content)",
            "risk": "HIGH",
            "notes": "Contains copyrighted web content. Fair use defense uncertain.",
        },
        {
            "name": "Wikipedia",
            "type": "Encyclopedia",
            "license": "CC-BY-SA 3.0",
            "risk": "LOW",
            "notes": "Permissive license. Requires attribution and share-alike.",
        },
        {
            "name": "GitHub Public Repos",
            "type": "Source code",
            "license": "Mixed (varies by repo)",
            "risk": "MEDIUM",
            "notes": "Must respect individual repo licenses. GPL code may be problematic.",
        },
        {
            "name": "Books3 / Pile",
            "type": "Books",
            "license": "Copyrighted",
            "risk": "HIGH",
            "notes": "Contains copyrighted books. Multiple lawsuits pending.",
        },
        {
            "name": "ArXiv Papers",
            "type": "Academic papers",
            "license": "Mixed (many CC-BY)",
            "risk": "LOW-MEDIUM",
            "notes": "Many papers have permissive licenses. Check per-paper.",
        },
        {
            "name": "Curated Licensed Dataset",
            "type": "Licensed content",
            "license": "Commercial license obtained",
            "risk": "LOW",
            "notes": "Explicit license for training use. Keep license records.",
        },
    ]

    print("\n  Training Data Copyright Risk Assessment:")
    print("-" * 60)
    print(f"  {'Source':<25} {'License':<20} {'Risk':<10} {'Notes'}")
    print(f"  {'-'*25} {'-'*20} {'-'*10} {'-'*30}")

    for source in data_sources:
        print(f"  {source['name']:<25} {source['license']:<20} {source['risk']:<10} "
              f"{source['notes'][:40]}")

    print("""
    EU AI Act Copyright Requirements (for GPAI providers):
      1. Provide sufficiently detailed summary of training data
      2. Comply with copyright law (including opt-out rights)
      3. Make training data information available to authorities
      4. Transparency about what data was used

    Best Practices:
      1. Prefer permissively licensed data (CC-BY, Apache, MIT)
      2. Document ALL data sources and their licenses
      3. Implement opt-out mechanisms for copyright holders
      4. Monitor for verbatim output of copyrighted content
      5. Maintain records that demonstrate compliance
      6. Consult legal counsel for high-risk data sources

    Copyright Status of AI-Generated Content:
      US:  Not copyrightable (pure AI output)
           May be copyrightable with "significant human creative control"
      EU:  Likely not copyrightable under most member state laws
      UK:  Computer-generated works may have copyright (unique provision)

      Practical advice: document your human creative contribution
      to AI-assisted works to support copyright claims.
    """)


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    print("AI COMPLIANCE CHECKLIST GENERATOR")
    print("=" * 70)
    print("Regulatory assessment and compliance planning for AI deployments")
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print()

    # Part 1: EU AI Act risk classification
    demonstrate_risk_classification()

    # Part 2: Geographic regulation mapping
    demonstrate_regulation_mapping()

    # Part 3: Compliance checklist generation
    demonstrate_checklist_generation()

    # Part 4: Model card template
    demonstrate_model_card()

    # Part 5: Impact assessment template
    generate_impact_assessment()

    # Part 6: Copyright compliance
    copyright_compliance_check()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
    Key takeaways:

    1. EU AI ACT: risk-based classification determines your compliance
       burden. High-risk systems need full documentation, testing,
       human oversight, and registration.

    2. GEOGRAPHY MATTERS: your users' jurisdiction determines which
       laws apply. EU users = EU AI Act + GDPR, regardless of where
       your servers are.

    3. COMPLIANCE CHECKLIST: covers EU AI Act, data protection,
       technical safeguards, monitoring, documentation, and licensing.
       Start with classification, then work through each section.

    4. MODEL CARDS: structured documentation of capabilities,
       limitations, and risks. Required for GPAI under EU AI Act.
       Best practice for all models.

    5. IMPACT ASSESSMENT: identify risks BEFORE deployment, not after.
       Required for high-risk systems. Recommended for all.

    6. COPYRIGHT: training data provenance matters. Document sources,
       respect licenses, implement opt-outs. AI-generated content
       may not be copyrightable.

    DISCLAIMER: This tool is educational. Real compliance requires
    legal review specific to your jurisdiction and use case.
    """)
