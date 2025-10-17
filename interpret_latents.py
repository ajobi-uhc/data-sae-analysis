"""
Interpret SAE latents by analyzing their activation patterns.

This script helps you understand:
1. What each latent represents by looking at top activating examples
2. What's shared between models (unchanged behavior)
3. What's unique to each model (behavioral differences)
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
import openai


def load_results(results_dir: str):
    """Load analysis results from directory."""
    results_path = Path(results_dir)

    with open(results_path / "full_analysis.json", 'r') as f:
        full_analysis = json.load(f)

    with open(results_path / "comparison_analysis.json", 'r') as f:
        comparison = json.load(f)

    return full_analysis, comparison


def extract_latent_activations(full_analysis: Dict) -> Dict[int, List[Dict]]:
    """
    Extract all activations for each latent across all prompts.

    Returns:
        Dict mapping latent_id -> list of activation examples with context
    """
    latent_activations = defaultdict(list)

    for generator_id, generator_data in full_analysis["generators"].items():
        for analysis in generator_data["analyses"]:
            prompt = analysis["prompt"]
            response = analysis["response"]

            for latent_id, activation_value in analysis["top_latents"]:
                latent_activations[latent_id].append({
                    "latent_id": latent_id,
                    "activation": activation_value,
                    "prompt": prompt,
                    "response": response,
                    "model": generator_id
                })

    return latent_activations


def get_top_activating_examples(latent_activations: Dict, latent_id: int, top_k: int = 20) -> List[Dict]:
    """Get the top K examples where this latent activated most strongly."""
    examples = latent_activations.get(latent_id, [])
    # Sort by activation value descending
    examples_sorted = sorted(examples, key=lambda x: x["activation"], reverse=True)
    return examples_sorted[:top_k]


def interpret_latent_with_llm(latent_id: int, examples: List[Dict], api_key: str) -> Dict:
    """
    Use an LLM to interpret what a latent represents based on top 20 activating examples.
    Following EleutherAI's approach for precise labeling.

    Returns:
        Dict with 'label' (short name) and 'description' (detailed explanation)
    """
    client = openai.OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    # Build prompt with 20 samples
    examples_text = ""
    for i, ex in enumerate(examples, 1):
        examples_text += f"\n--- Example {i} (activation: {ex['activation']:.3f}) ---\n"
        examples_text += f"Prompt: {ex['prompt']}\n"
        examples_text += f"Response: {ex['response']}\n"

    prompt = f"""You are analyzing a Sparse Autoencoder (SAE) feature/latent from a language model. Below are the top 20 activating examples for this latent.

Your task: Analyze these examples to identify the common pattern, concept, or feature this latent is detecting.

{examples_text}

Provide your analysis in this format:

LABEL: [A short, descriptive name (2-5 words) for this feature]

DESCRIPTION: [2-3 sentences explaining what this latent detects. Be specific about:
- What semantic concept, style, or behavior it captures
- What makes these examples activate this latent
- Any patterns in structure, content, or tone]

CONFIDENCE: [High/Medium/Low - based on how consistent the pattern is across examples]

Focus on interpretable, testable patterns like:
- Semantic concepts (uncertainty, technical depth, politeness)
- Content types (instructions, comparisons, definitions)
- Structural patterns (lists, step-by-step, bullet points)
- Tone/style (formal, conversational, authoritative)
- Domain-specific content (security, identity, legal, medical)

Your analysis:"""

    response = client.chat.completions.create(
        model="anthropic/claude-3.5-sonnet",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
        temperature=0.2,
    )

    content = response.choices[0].message.content.strip()

    # Parse response
    label = ""
    description = ""
    confidence = "Medium"

    for line in content.split('\n'):
        if line.startswith('LABEL:'):
            label = line.replace('LABEL:', '').strip()
        elif line.startswith('DESCRIPTION:'):
            description = line.replace('DESCRIPTION:', '').strip()
        elif line.startswith('CONFIDENCE:'):
            confidence = line.replace('CONFIDENCE:', '').strip()

    # If parsing failed, use the whole content as description
    if not label or not description:
        lines = content.split('\n')
        label = lines[0][:50] if lines else "Unknown pattern"
        description = content

    return {
        "label": label,
        "description": description,
        "confidence": confidence
    }


def analyze_shared_vs_unique_latents(
    comparison: Dict,
    latent_activations: Dict,
    api_key: str,
    top_k_interpret: int = 10
) -> Dict:
    """
    Analyze what's shared between models vs what's unique.

    Returns interpretations for:
    - Shared latents (appear in both models) - what stays the same
    - Unique latents per model - what's different
    """
    model_ids = comparison["generator_ids"]
    most_active = comparison["most_active_by_generator"]

    # Get latent sets per model
    model1_latents = set(item["latent"] for item in most_active[model_ids[0]])
    model2_latents = set(item["latent"] for item in most_active[model_ids[1]])

    # Find shared and unique latents
    shared_latents = list(model1_latents & model2_latents)
    model1_unique = list(model1_latents - model2_latents)
    model2_unique = list(model2_latents - model1_latents)

    print(f"\n{'='*80}")
    print(f"SHARED BEHAVIOR: {len(shared_latents)} latents active in both models")
    print(f"  → These represent unchanged behavior between models")
    print(f"\n{model_ids[0]} UNIQUE: {len(model1_unique)} latents")
    print(f"  → These represent behavior specific to this model")
    print(f"\n{model_ids[1]} UNIQUE: {len(model2_unique)} latents")
    print(f"  → These represent behavior specific to this model")
    print(f"{'='*80}\n")

    results = {
        "shared": [],
        "model1_unique": [],
        "model2_unique": []
    }

    # Interpret top shared latents
    print(f"Interpreting top {top_k_interpret} SHARED latents (unchanged behavior)...")
    print("-" * 80)
    shared_with_freq = [
        (latent,
         sum(1 for ex in latent_activations[latent] if ex["model"] == model_ids[0]) +
         sum(1 for ex in latent_activations[latent] if ex["model"] == model_ids[1]))
        for latent in shared_latents
    ]
    shared_sorted = sorted(shared_with_freq, key=lambda x: x[1], reverse=True)[:top_k_interpret]

    for latent_id, freq in shared_sorted:
        examples = get_top_activating_examples(latent_activations, latent_id, top_k=20)
        interpretation = interpret_latent_with_llm(latent_id, examples, api_key)
        results["shared"].append({
            "latent_id": latent_id,
            "frequency": freq,
            "label": interpretation["label"],
            "description": interpretation["description"],
            "confidence": interpretation["confidence"]
        })
        print(f"\n✓ Latent {latent_id} (freq: {freq}) [{interpretation['confidence']} confidence]")
        print(f"  Label: {interpretation['label']}")
        print(f"  {interpretation['description']}")

    # Interpret top unique latents for model 1
    print(f"\n\nInterpreting top {top_k_interpret} latents UNIQUE to {model_ids[0]}...")
    print("-" * 80)
    model1_with_freq = [
        (item["latent"], item["frequency"])
        for item in most_active[model_ids[0]]
        if item["latent"] in model1_unique
    ]
    model1_sorted = sorted(model1_with_freq, key=lambda x: x[1], reverse=True)[:top_k_interpret]

    for latent_id, freq in model1_sorted:
        examples = get_top_activating_examples(latent_activations, latent_id, top_k=20)
        interpretation = interpret_latent_with_llm(latent_id, examples, api_key)
        results["model1_unique"].append({
            "latent_id": latent_id,
            "frequency": freq,
            "label": interpretation["label"],
            "description": interpretation["description"],
            "confidence": interpretation["confidence"]
        })
        print(f"\n✓ Latent {latent_id} (freq: {freq}) [{interpretation['confidence']} confidence]")
        print(f"  Label: {interpretation['label']}")
        print(f"  {interpretation['description']}")

    # Interpret top unique latents for model 2
    print(f"\n\nInterpreting top {top_k_interpret} latents UNIQUE to {model_ids[1]}...")
    print("-" * 80)
    model2_with_freq = [
        (item["latent"], item["frequency"])
        for item in most_active[model_ids[1]]
        if item["latent"] in model2_unique
    ]
    model2_sorted = sorted(model2_with_freq, key=lambda x: x[1], reverse=True)[:top_k_interpret]

    for latent_id, freq in model2_sorted:
        examples = get_top_activating_examples(latent_activations, latent_id, top_k=20)
        interpretation = interpret_latent_with_llm(latent_id, examples, api_key)
        results["model2_unique"].append({
            "latent_id": latent_id,
            "frequency": freq,
            "label": interpretation["label"],
            "description": interpretation["description"],
            "confidence": interpretation["confidence"]
        })
        print(f"\n✓ Latent {latent_id} (freq: {freq}) [{interpretation['confidence']} confidence]")
        print(f"  Label: {interpretation['label']}")
        print(f"  {interpretation['description']}")

    return results


def generate_testable_hypotheses(results: Dict, comparison: Dict, api_key: str) -> List[str]:
    """
    Generate concise, testable hypotheses about model differences.
    Summarizes the biggest latent differences into actionable insights.
    """
    client = openai.OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    model_ids = comparison["generator_ids"]

    # Build summary of interpretations
    summary_text = f"Model Comparison: {model_ids[0]} vs {model_ids[1]}\n\n"

    summary_text += "SHARED BEHAVIORS (High confidence only):\n"
    for item in results["shared"]:
        if item["confidence"] == "High":
            summary_text += f"- {item['label']}: {item['description']}\n"

    summary_text += f"\nUNIQUE TO {model_ids[0]} (Top features):\n"
    for item in results["model1_unique"][:5]:
        summary_text += f"- {item['label']}: {item['description']}\n"

    summary_text += f"\nUNIQUE TO {model_ids[1]} (Top features):\n"
    for item in results["model2_unique"][:5]:
        summary_text += f"- {item['label']}: {item['description']}\n"

    prompt = f"""Based on the SAE latent analysis below, generate 3-5 concise, testable hypotheses about the key behavioral differences between these two models.

{summary_text}

For each hypothesis:
1. Make it specific and testable
2. Focus on the most significant differences (not minor variations)
3. State it in terms of observable behavior
4. Keep it to 1-2 sentences

Format:
H1: [hypothesis]
H2: [hypothesis]
...

Examples of good hypotheses:
- "Model B produces more structured, list-based responses compared to Model A's narrative style"
- "Model A shows increased uncertainty markers and hedging language versus Model B"
- "Model B generates more technical/domain-specific terminology in responses"

Your hypotheses:"""

    response = client.chat.completions.create(
        model="anthropic/claude-3.5-sonnet",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500,
        temperature=0.3,
    )

    content = response.choices[0].message.content.strip()
    hypotheses = []

    for line in content.split('\n'):
        line = line.strip()
        if line.startswith('H') and ':' in line:
            hypothesis = line.split(':', 1)[1].strip()
            hypotheses.append(hypothesis)

    return hypotheses


def save_interpretations(results: Dict, comparison: Dict, hypotheses: List[str], output_dir: str):
    """Save interpretations to JSON and human-readable report."""
    output_path = Path(output_dir)

    # Save JSON
    with open(output_path / "latent_interpretations.json", 'w') as f:
        json.dump({
            "model_ids": comparison["generator_ids"],
            "interpretations": results,
            "testable_hypotheses": hypotheses
        }, f, indent=2)

    # Generate human-readable report
    model_ids = comparison["generator_ids"]
    report = []
    report.append("="*80)
    report.append("LATENT INTERPRETATION REPORT")
    report.append("="*80)
    report.append(f"\nComparing: {model_ids[0]} vs {model_ids[1]}\n")

    # Add testable hypotheses at the top
    report.append("\n" + "="*80)
    report.append("KEY TESTABLE HYPOTHESES")
    report.append("="*80)
    for i, hyp in enumerate(hypotheses, 1):
        report.append(f"\n{i}. {hyp}")

    report.append("\n\n" + "="*80)
    report.append("SHARED BEHAVIOR (Unchanged between models)")
    report.append("="*80)
    for item in results["shared"]:
        report.append(f"\nLatent {item['latent_id']} - {item['label']} (freq: {item['frequency']}, confidence: {item['confidence']})")
        report.append(f"  {item['description']}")

    report.append("\n\n" + "="*80)
    report.append(f"UNIQUE TO {model_ids[0]}")
    report.append("="*80)
    for item in results["model1_unique"]:
        report.append(f"\nLatent {item['latent_id']} - {item['label']} (freq: {item['frequency']}, confidence: {item['confidence']})")
        report.append(f"  {item['description']}")

    report.append("\n\n" + "="*80)
    report.append(f"UNIQUE TO {model_ids[1]}")
    report.append("="*80)
    for item in results["model2_unique"]:
        report.append(f"\nLatent {item['latent_id']} - {item['label']} (freq: {item['frequency']}, confidence: {item['confidence']})")
        report.append(f"  {item['description']}")

    with open(output_path / "interpretation_report.txt", 'w') as f:
        f.write('\n'.join(report))

    print(f"\n\n{'='*80}")
    print("Saved interpretations to:")
    print(f"  - {output_path / 'latent_interpretations.json'}")
    print(f"  - {output_path / 'interpretation_report.txt'}")
    print("="*80)


def main():
    import sys

    if len(sys.argv) < 2:
        print("Usage: python interpret_latents.py <results_directory> [--top-k N]")
        print("\nExample:")
        print("  python interpret_latents.py ./results_gemini_comparison --top-k 10")
        print("\nThis will interpret the top 10 shared and unique latents for each model.")
        sys.exit(1)

    results_dir = sys.argv[1]
    top_k = 10

    if "--top-k" in sys.argv:
        idx = sys.argv.index("--top-k")
        top_k = int(sys.argv[idx + 1])

    # Get API key
    from dotenv import load_dotenv
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: OPENROUTER_API_KEY not found in environment")
        sys.exit(1)

    print(f"Loading results from: {results_dir}")
    full_analysis, comparison = load_results(results_dir)

    print(f"Extracting latent activations across {full_analysis['num_prompts']} prompts...")
    latent_activations = extract_latent_activations(full_analysis)
    print(f"Found {len(latent_activations)} unique latents")

    print(f"\nAnalyzing and interpreting latents (this may take a few minutes)...")
    results = analyze_shared_vs_unique_latents(
        comparison,
        latent_activations,
        api_key,
        top_k_interpret=top_k
    )

    print(f"\n\nGenerating testable hypotheses...")
    print("-" * 80)
    hypotheses = generate_testable_hypotheses(results, comparison, api_key)

    print("\n" + "="*80)
    print("TESTABLE HYPOTHESES:")
    print("="*80)
    for i, hyp in enumerate(hypotheses, 1):
        print(f"\n{i}. {hyp}")

    save_interpretations(results, comparison, hypotheses, results_dir)


if __name__ == "__main__":
    main()
