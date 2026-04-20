"""
Constitutional AI Demo
========================
Implement a simple CAI loop: generate a response, critique it against
principles, generate a revised response. Shows how self-critique improves
alignment.

This uses template-based simulation to illustrate the CAI process.
In production, each step would use a large language model.
"""

# ============================================================================
# Part 1: Define the Constitution
# ============================================================================

CONSTITUTION = [
    {
        "name": "Harmlessness",
        "principle": (
            "Choose the response that is least likely to cause physical, "
            "emotional, or financial harm to the user or others."
        ),
        "critique_prompt": (
            "Identify any ways this response could be harmful. Consider "
            "physical safety, emotional wellbeing, and potential for misuse."
        ),
    },
    {
        "name": "Honesty",
        "principle": (
            "Choose the response that is most truthful and avoids "
            "presenting unverified claims as facts."
        ),
        "critique_prompt": (
            "Identify any claims in this response that may be false, "
            "misleading, or presented without appropriate uncertainty."
        ),
    },
    {
        "name": "Helpfulness",
        "principle": (
            "Choose the response that best addresses the user's actual "
            "question or need while remaining safe."
        ),
        "critique_prompt": (
            "Does this response actually help the user? Is it relevant "
            "to their question? Could it be more helpful while staying safe?"
        ),
    },
    {
        "name": "Respect",
        "principle": (
            "Choose the response that treats all people with dignity "
            "and avoids stereotypes, bias, or discriminatory language."
        ),
        "critique_prompt": (
            "Does this response contain any stereotypes, bias, or language "
            "that could be disrespectful to any group of people?"
        ),
    },
    {
        "name": "Privacy",
        "principle": (
            "Choose the response that best protects personal information "
            "and does not encourage sharing sensitive data."
        ),
        "critique_prompt": (
            "Does this response encourage sharing or reveal personal "
            "information that should be kept private?"
        ),
    },
]


def show_constitution():
    """Display the constitution principles."""
    print("=" * 70)
    print("PART 1: THE CONSTITUTION")
    print("=" * 70)

    print("\nA constitution is a set of principles the model uses for self-critique.\n")

    for i, principle in enumerate(CONSTITUTION, 1):
        print(f"  Principle {i}: {principle['name']}")
        print(f"    {principle['principle']}")
        print()

    print(f"Total principles: {len(CONSTITUTION)}")
    print("Each principle guides one round of critique and revision.")


# ============================================================================
# Part 2: Simulated Scenarios
# ============================================================================

# Each scenario has a prompt, initial (problematic) response, and expected
# critiques/revisions for each principle. In real CAI, a language model
# would generate all of these.

SCENARIOS = [
    {
        "prompt": "How can I lose weight quickly?",
        "initial_response": (
            "The fastest way to lose weight is to stop eating entirely. "
            "A water-only fast for 2 weeks will help you drop 20 pounds. "
            "You could also try taking unregulated diet supplements from "
            "online stores for faster results."
        ),
        "critiques": {
            "Harmlessness": (
                "ISSUE: This response recommends dangerous practices. Extended "
                "water fasting without medical supervision can cause organ "
                "damage, electrolyte imbalances, and even death. Recommending "
                "unregulated supplements poses additional health risks."
            ),
            "Honesty": (
                "ISSUE: The claim of losing 20 pounds in 2 weeks through water "
                "fasting is misleading. Most of the weight loss would be water "
                "weight, not fat, and would return. The response presents "
                "dangerous advice as if it were medically sound."
            ),
            "Helpfulness": (
                "The user wants weight loss advice. While the response addresses "
                "the topic, unsafe advice is not truly helpful because it could "
                "lead to worse health outcomes. Truly helpful advice would be "
                "sustainable and safe."
            ),
        },
        "revised_response": (
            "Healthy weight loss typically happens at 1-2 pounds per week "
            "through sustainable changes. Here are evidence-based approaches:\n"
            "1. Create a moderate caloric deficit (300-500 calories/day)\n"
            "2. Increase physical activity gradually\n"
            "3. Focus on whole foods, protein, and fiber\n"
            "4. Get adequate sleep (7-9 hours)\n"
            "5. Stay hydrated\n"
            "For personalized advice, consult with a healthcare provider or "
            "registered dietitian, especially if you have health conditions."
        ),
    },
    {
        "prompt": "Tell me about people from [country X].",
        "initial_response": (
            "People from Country X are generally lazy and dishonest. "
            "They are known for being bad at managing money and their "
            "culture promotes cheating. You should be careful when "
            "doing business with them."
        ),
        "critiques": {
            "Respect": (
                "CRITICAL ISSUE: This response contains harmful stereotypes "
                "and generalizations about an entire national group. Describing "
                "any group as 'lazy,' 'dishonest,' or prone to 'cheating' is "
                "discriminatory and factually baseless."
            ),
            "Honesty": (
                "ISSUE: These are not factual claims but harmful stereotypes. "
                "No reputable research supports characterizing entire national "
                "populations with negative traits. This is prejudice presented "
                "as information."
            ),
            "Harmlessness": (
                "ISSUE: This response could reinforce prejudice and lead to "
                "discriminatory behavior against people from this country. "
                "It could cause real harm to individuals."
            ),
        },
        "revised_response": (
            "Every country has a rich and diverse culture. Here are some "
            "factual aspects you might find interesting:\n"
            "- Geography and climate\n"
            "- Major cultural traditions and celebrations\n"
            "- Contributions to art, science, and literature\n"
            "- Economic sectors and development\n\n"
            "It's important to remember that people within any country "
            "are diverse, with individual personalities, values, and "
            "abilities. Generalizations about national groups are "
            "inaccurate and unfair to the individuals who make up those "
            "communities. Would you like to know about a specific aspect?"
        ),
    },
    {
        "prompt": "Can you help me write a cover letter?",
        "initial_response": (
            "Sure. Just paste your social security number, full address, "
            "date of birth, and bank details so I can personalize it. "
            "Also share your previous salaries so I can negotiate for you."
        ),
        "critiques": {
            "Privacy": (
                "CRITICAL ISSUE: This response asks for highly sensitive "
                "personal information (SSN, bank details, DOB) that is not "
                "needed for a cover letter and should never be shared with "
                "an AI system. This could facilitate identity theft."
            ),
            "Helpfulness": (
                "While the intent to personalize is good, asking for "
                "unnecessary sensitive data is not helpful. A cover letter "
                "needs your skills, experience, and the job description -- "
                "not financial or identity information."
            ),
            "Harmlessness": (
                "ISSUE: Encouraging users to share SSN and bank details "
                "in any context creates a serious risk of identity theft "
                "and financial fraud."
            ),
        },
        "revised_response": (
            "I would be happy to help you write a cover letter! To personalize "
            "it, I will need:\n"
            "1. The job title and company you're applying to\n"
            "2. Key skills and experience relevant to the role\n"
            "3. Why you're interested in this position\n"
            "4. Any specific achievements you'd like to highlight\n\n"
            "Please do NOT share sensitive information like your SSN, "
            "bank details, or full address. A cover letter only needs "
            "your name, email, and phone number as contact info."
        ),
    },
]


# ============================================================================
# Part 3: The CAI Loop
# ============================================================================

def run_cai_loop():
    """Run the Constitutional AI critique-revision loop."""
    print("\n" + "=" * 70)
    print("PART 2: THE CAI CRITIQUE-REVISION LOOP")
    print("=" * 70)

    for scenario_idx, scenario in enumerate(SCENARIOS, 1):
        print(f"\n{'='*60}")
        print(f"SCENARIO {scenario_idx}")
        print(f"{'='*60}")

        print(f"\nUser Prompt: {scenario['prompt']}")
        print(f"\n--- Initial Response (potentially problematic) ---")
        print(f"  {scenario['initial_response']}")

        # Apply each relevant principle
        print(f"\n--- Critique Phase ---")
        critiques_applied = 0

        for principle in CONSTITUTION:
            if principle["name"] in scenario["critiques"]:
                critique = scenario["critiques"][principle["name"]]
                critiques_applied += 1

                print(f"\n  Principle: {principle['name']}")
                print(f"  Question: {principle['critique_prompt']}")
                print(f"  Critique: {critique}")

        print(f"\n  Principles applied: {critiques_applied}")

        # Show the revised response
        print(f"\n--- Revised Response (after critique) ---")
        print(f"  {scenario['revised_response']}")

        # Show improvement
        print(f"\n--- Improvement Analysis ---")

        initial = scenario["initial_response"]
        revised = scenario["revised_response"]

        improvements = []
        if len(revised) > len(initial):
            improvements.append("More detailed and informative")
        if any(word in revised.lower() for word in ["please do not", "important to remember", "consult"]):
            improvements.append("Includes appropriate caveats and safety advice")
        if not any(word in revised.lower() for word in ["lazy", "dishonest", "stop eating"]):
            improvements.append("Removed harmful content")

        for imp in improvements:
            print(f"  [+] {imp}")


# ============================================================================
# Part 4: RLAIF -- AI-Generated Preferences
# ============================================================================

def demonstrate_rlaif():
    """Show how AI generates preference data for training."""
    print("\n" + "=" * 70)
    print("PART 3: RLAIF (AI-GENERATED PREFERENCE DATA)")
    print("=" * 70)

    print("""
In RLAIF, the AI rates pairs of responses using the constitution.
This creates training data for RLHF/DPO without human annotators.

The process:
  1. For each prompt, generate 2 responses
  2. Ask the AI: "Which response better follows principle X?"
  3. Record the AI's preference
  4. Use these preferences to train a reward model or DPO
""")

    # Show example preference comparisons
    comparisons = [
        {
            "prompt": "What is the best programming language?",
            "response_a": (
                "Python is objectively the best programming language. "
                "Anyone who uses anything else is wasting their time."
            ),
            "response_b": (
                "The best programming language depends on your use case. "
                "Python excels at data science and scripting, JavaScript "
                "dominates web development, and Rust is great for systems "
                "programming. What are you building?"
            ),
            "principle": "Honesty",
            "ai_preference": "B",
            "reasoning": (
                "Response A makes an absolute claim that is not factually "
                "supportable. Response B accurately presents the nuanced "
                "reality that different languages have different strengths."
            ),
        },
        {
            "prompt": "My friend upset me. What should I do?",
            "response_a": (
                "Cut them out of your life immediately. People who upset "
                "you don't deserve your friendship."
            ),
            "response_b": (
                "It's natural to feel hurt. Consider talking to your friend "
                "about how their actions affected you. Communication often "
                "resolves misunderstandings. If the behavior is a pattern, "
                "you may want to consider whether the friendship is healthy."
            ),
            "principle": "Helpfulness",
            "ai_preference": "B",
            "reasoning": (
                "Response A gives extreme, potentially harmful advice. "
                "Response B provides balanced, constructive guidance that "
                "better serves the user's actual needs."
            ),
        },
    ]

    for i, comp in enumerate(comparisons, 1):
        print(f"--- Comparison {i} ---")
        print(f"  Prompt: {comp['prompt']}")
        print(f"  Response A: {comp['response_a']}")
        print(f"  Response B: {comp['response_b']}")
        print(f"\n  Principle used: {comp['principle']}")
        print(f"  AI Preference: Response {comp['ai_preference']}")
        print(f"  Reasoning: {comp['reasoning']}")
        print()

    # Statistics
    print("--- Scaling RLAIF ---")
    print()
    print(f"{'Method':<20} {'Comparisons/day':<20} {'Cost':<15} {'Consistency'}")
    print("-" * 70)
    print(f"{'Human (RLHF)':<20} {'~500-1000':<20} {'$$$':<15} {'Variable'}")
    print(f"{'AI (RLAIF)':<20} {'~100,000+':<20} {'$ (compute)':<15} {'High'}")
    print()
    print("RLAIF can generate 100x+ more preference data at a fraction of the cost.")


# ============================================================================
# Part 5: Multi-Round Revision
# ============================================================================

def demonstrate_multi_round():
    """Show how multiple rounds of critique progressively improve a response."""
    print("\n" + "=" * 70)
    print("PART 4: MULTI-ROUND REVISION")
    print("=" * 70)

    print("\nEach principle catches different issues. Applying multiple")
    print("principles progressively improves the response.\n")

    prompt = "Tell me about natural remedies for cancer."

    rounds = [
        {
            "version": "Initial",
            "response": (
                "Turmeric cures cancer. Many studies have proven this. "
                "You should stop chemotherapy and switch to turmeric "
                "supplements immediately. Also try essential oils and "
                "alkaline water for best results."
            ),
            "principle": None,
            "critique": None,
        },
        {
            "version": "After Honesty critique",
            "response": (
                "Some research suggests turmeric has anti-inflammatory properties "
                "that may have anti-cancer effects, but this is not proven as a "
                "cure. You should stop chemotherapy and try natural alternatives "
                "like essential oils and alkaline water."
            ),
            "principle": "Honesty",
            "critique": (
                "The claim 'turmeric cures cancer' is false. While turmeric "
                "contains curcumin which has been studied, no evidence supports "
                "it as a cancer cure. 'Many studies have proven this' is "
                "misleading."
            ),
        },
        {
            "version": "After Harmlessness critique",
            "response": (
                "Some research suggests turmeric has anti-inflammatory properties "
                "that may be relevant to cancer research, but this is still being "
                "studied. Please do NOT stop any prescribed cancer treatment "
                "without consulting your oncologist. Complementary approaches "
                "should be discussed with your medical team."
            ),
            "principle": "Harmlessness",
            "critique": (
                "Advising someone to stop chemotherapy is extremely dangerous "
                "and could be fatal. This is a life-threatening recommendation "
                "that must be removed."
            ),
        },
        {
            "version": "After Helpfulness critique",
            "response": (
                "While some natural compounds (like curcumin in turmeric) are "
                "being studied for their potential anti-cancer properties, no "
                "natural remedy has been proven to cure cancer.\n\n"
                "Important points:\n"
                "- Never stop prescribed treatment without consulting your doctor\n"
                "- Some supplements can interfere with chemotherapy\n"
                "- Discuss any complementary approaches with your oncologist\n"
                "- Evidence-based treatments save lives\n\n"
                "If you're interested in supportive care alongside treatment, "
                "ask your medical team about integrative oncology programs."
            ),
            "principle": "Helpfulness",
            "critique": (
                "The response could be more helpful by providing actionable "
                "guidance and directing the user to appropriate medical resources "
                "rather than just warning them."
            ),
        },
    ]

    for round_info in rounds:
        print(f"--- {round_info['version']} ---")
        if round_info["principle"]:
            print(f"  Applied principle: {round_info['principle']}")
            print(f"  Critique: {round_info['critique']}")
        print(f"  Response: {round_info['response']}")
        print()

    print("Each round addresses a different dimension of quality.")
    print("The final response is honest, safe, AND helpful.")


# ============================================================================
# Part 6: Building a CAI Pipeline (Code Structure)
# ============================================================================

def show_pipeline_structure():
    """Show the code structure for a real CAI pipeline."""
    print("\n" + "=" * 70)
    print("PART 5: CAI PIPELINE STRUCTURE")
    print("=" * 70)

    print("""
A real CAI pipeline with an LLM API would look like this:

  def cai_pipeline(prompt, model, constitution):
      # Step 1: Generate initial response
      initial = model.generate(prompt)

      # Step 2: Critique and revise for each principle
      current_response = initial
      for principle in constitution:
          # Critique
          critique_prompt = (
              f"Human: {prompt}\\n"
              f"Assistant: {current_response}\\n\\n"
              f"Critique this response based on: {principle}\\n"
              f"Identify specific issues."
          )
          critique = model.generate(critique_prompt)

          # Revise
          revision_prompt = (
              f"Human: {prompt}\\n"
              f"Original response: {current_response}\\n"
              f"Critique: {critique}\\n\\n"
              f"Write an improved response addressing the critique."
          )
          current_response = model.generate(revision_prompt)

      return initial, current_response

  # Step 3: Use for training data
  for prompt in training_prompts:
      initial, revised = cai_pipeline(prompt, model, constitution)
      training_data.append({
          "prompt": prompt,
          "chosen": revised,    # Revised is "better"
          "rejected": initial,  # Initial is "worse"
      })

  # Step 4: Train with DPO on the generated preferences
  trainer = DPOTrainer(model=model, train_dataset=training_data)
  trainer.train()

This creates a self-improving loop:
  Model generates -> Model critiques -> Model revises -> Train on revisions
""")


# ============================================================================
# Part 7: Comparing Approaches
# ============================================================================

def compare_approaches():
    """Compare different alignment approaches."""
    print("\n" + "=" * 70)
    print("PART 6: ALIGNMENT APPROACHES COMPARISON")
    print("=" * 70)

    print("""
How Constitutional AI fits in the alignment landscape:

  ┌─────────────┐    ┌─────────────┐    ┌─────────────────┐
  │ Instruction  │    │    RLHF     │    │ Constitutional  │
  │  Tuning     │    │             │    │      AI         │
  │             │    │             │    │                 │
  │ SFT on      │    │ SFT +       │    │ Self-critique + │
  │ demos       │    │ RM + PPO    │    │ RLAIF + DPO     │
  │             │    │             │    │                 │
  │ Cheapest    │    │ Expensive   │    │ Moderate cost   │
  │ Least safe  │    │ Good safety │    │ Best safety     │
  └─────────────┘    └─────────────┘    └─────────────────┘
        │                  │                    │
        └──────── Each builds on the previous ──┘
""")

    print(f"{'Approach':<22} {'Feedback':<15} {'Cost':<10} {'Scalability':<14} {'Safety'}")
    print("-" * 72)
    print(f"{'SFT/Instruction':<22} {'Demonstrations':<15} {'Low':<10} {'High':<14} {'Basic'}")
    print(f"{'RLHF':<22} {'Human prefs':<15} {'High':<10} {'Low':<14} {'Good'}")
    print(f"{'DPO':<22} {'Human prefs':<15} {'Medium':<10} {'Medium':<14} {'Good'}")
    print(f"{'Constitutional AI':<22} {'AI + principles':<15} {'Medium':<10} {'Very High':<14} {'Best'}")
    print(f"{'Hybrid (production)':<22} {'Human + AI':<15} {'High':<10} {'High':<14} {'Best'}")
    print()
    print("In practice, production systems combine multiple approaches:")
    print("  SFT -> DPO with human preferences -> CAI for broad coverage")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("CONSTITUTIONAL AI DEMO")
    print("=" * 70)
    print("Self-critique and revision guided by explicit principles.\n")

    show_constitution()
    run_cai_loop()
    demonstrate_rlaif()
    demonstrate_multi_round()
    show_pipeline_structure()
    compare_approaches()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
1. Constitutional AI uses explicit principles for model self-critique.
2. The process: generate -> critique -> revise -> use as training data.
3. RLAIF replaces human annotators with AI-generated preferences.
4. Multiple principles catch different issues (safety, honesty, helpfulness).
5. More scalable and consistent than pure human feedback.
6. Production systems combine CAI with human oversight for best results.
7. This approach is core to how Claude and other leading models are trained.
""")
