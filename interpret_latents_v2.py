"""
Interpret SAE latents using the methodology from the paper:
1. Relabel latents based on 20 samples (EleutherAI strategy)
2. Filter low-scoring features
3. Summarize biggest latent differences into concise hypotheses
4. Verify hypotheses with LLM judge
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
import openai
from tqdm import tqdm


def load_results(results_dir: str):
    """Load analysis results from directory."""
    results_path = Path(results_dir)

    with open(results_path / "full_analysis.json", 'r') as f:
        full_analysis = json.load(f)

    with open(results_path / "comparison_analysis.json", 'r') as f:
        comparison = json.load(f)

    return full_analysis, comparison


def extract_latent_activations(full_analysis: Dict) -> Dict[int, List[Dict]]:
    """Extract all activations for each latent across all prompts."""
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
    examples_sorted = sorted(examples, key=lambda x: x["activation"], reverse=True)
    return examples_sorted[:top_k]


def relabel_latent_with_llm(latent_id: int, examples: List[Dict], api_key: str) -> Dict:
    """
    Relabel latent based on 20 samples (EleutherAI strategy).
    Returns label, description, and confidence score.
    """
    client = openai.OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    # Build prompt with 20 samples
    examples_text = ""
    for i, ex in enumerate(examples[:20], 1):
        examples_text += f"\n--- Example {i} (activation: {ex['activation']:.3f}) ---\n"
        examples_text += f"Prompt: {ex['prompt']}\n"
        examples_text += f"Response: {ex['response']}\n"

    prompt = f"""You are analyzing a Sparse Autoencoder (SAE) feature from a language model. Below are the top 20 activating examples for this feature.

Analyze these examples and provide:

1. LABEL: A short, descriptive name (2-5 words) for what this feature detects
2. DESCRIPTION: 2-3 sentences explaining the pattern
3. CONFIDENCE_SCORE: A number from 0-10 indicating how consistent the pattern is across examples

{examples_text}

Format your response as:
LABEL: [label]
DESCRIPTION: [description]
CONFIDENCE_SCORE: [0-10]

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
    confidence_score = 0.0

    for line in content.split('\n'):
        if line.startswith('LABEL:'):
            label = line.replace('LABEL:', '').strip()
        elif line.startswith('DESCRIPTION:'):
            description = line.replace('DESCRIPTION:', '').strip()
        elif line.startswith('CONFIDENCE_SCORE:'):
            try:
                confidence_score = float(line.replace('CONFIDENCE_SCORE:', '').strip())
            except:
                confidence_score = 5.0

    if not label or not description:
        lines = content.split('\n')
        label = lines[0][:50] if lines else "Unknown pattern"
        description = content

    return {
        "label": label,
        "description": description,
        "confidence_score": confidence_score
    }


def filter_low_scoring_features(interpreted_latents: List[Dict], min_score: float = 5.0) -> List[Dict]:
    """Filter out low-scoring features based on confidence."""
    return [latent for latent in interpreted_latents if latent.get("confidence_score", 0) >= min_score]


def summarize_differences_to_hypotheses(
    model1_features: List[Dict],
    model2_features: List[Dict],
    model1_name: str,
    model2_name: str,
    api_key: str,
    query: str = "What are the most significant, interesting differences?"
) -> List[str]:
    """
    Summarize the biggest latent differences into concise hypotheses.
    """
    client = openai.OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    # Build summary of top features
    model1_summary = f"Features unique to {model1_name}:\n"
    for feat in model1_features[:10]:
        model1_summary += f"- {feat['label']} (score: {feat['confidence_score']:.1f}): {feat['description']}\n"

    model2_summary = f"\nFeatures unique to {model2_name}:\n"
    for feat in model2_features[:10]:
        model2_summary += f"- {feat['label']} (score: {feat['confidence_score']:.1f}): {feat['description']}\n"

    prompt = f"""You are analyzing differences between two language models based on SAE (Sparse Autoencoder) features.

Query: {query}

{model1_summary}

{model2_summary}

Generate 5-7 concise, testable hypotheses about the key behavioral differences between these models.

Requirements:
1. Each hypothesis should be specific and observable
2. Focus on the most prominent, interesting differences (not minor variations)
3. Make them testable - a judge should be able to verify if a response has this property
4. Keep each to 1 sentence

Format:
H1: [hypothesis]
H2: [hypothesis]
...

Examples:
- "{model2_name} produces more structured, bullet-pointed responses than {model1_name}"
- "{model1_name} uses more hedging language and uncertainty markers"
- "{model2_name} provides more technical terminology and domain-specific jargon"

Your hypotheses:"""

    response = client.chat.completions.create(
        model="anthropic/claude-3.5-sonnet",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=600,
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


def verify_hypothesis(
    hypothesis: str,
    responses: List[Dict],
    model_name: str,
    api_key: str
) -> float:
    """
    Use LLM judge to verify if responses have the hypothesized property.
    Returns: percentage of responses that have this property (0-100).
    """
    client = openai.OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    # Sample up to 50 responses for verification
    sample_responses = responses[:50]

    matches = 0
    total = len(sample_responses)

    print(f"  Verifying on {total} responses...")

    for resp in tqdm(sample_responses, desc=f"  Judging {model_name}", leave=False):
        prompt = f"""You are a careful judge evaluating whether a model response exhibits a specific property.

Hypothesis: {hypothesis}

Prompt: {resp['prompt']}

Response: {resp['response']}

Does this response exhibit the property described in the hypothesis?

Answer with just "YES" or "NO":"""

        try:
            response = client.chat.completions.create(
                model="anthropic/claude-3.5-sonnet",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
                temperature=0.0,
            )

            answer = response.choices[0].message.content.strip().upper()
            if "YES" in answer:
                matches += 1
        except Exception as e:
            print(f"    Error verifying: {e}")
            continue

    percentage = (matches / total) * 100 if total > 0 else 0
    return percentage


def verify_all_hypotheses(
    hypotheses: List[str],
    full_analysis: Dict,
    comparison: Dict,
    api_key: str
) -> Dict:
    """
    Verify all hypotheses and calculate difference percentages.
    A "valid" difference is where verified difference is >1%.
    """
    model_ids = comparison["generator_ids"]

    # Extract responses per model
    model1_responses = []
    model2_responses = []

    for generator_id, generator_data in full_analysis["generators"].items():
        for analysis in generator_data["analyses"]:
            resp_data = {
                "prompt": analysis["prompt"],
                "response": analysis["response"]
            }
            if generator_id == model_ids[0]:
                model1_responses.append(resp_data)
            else:
                model2_responses.append(resp_data)

    verified_hypotheses = []

    print(f"\n{'='*80}")
    print(f"VERIFYING HYPOTHESES")
    print(f"{'='*80}\n")

    for i, hypothesis in enumerate(hypotheses, 1):
        print(f"\nHypothesis {i}: {hypothesis}")
        print("-" * 80)

        # Verify on both models
        model1_pct = verify_hypothesis(hypothesis, model1_responses, model_ids[0], api_key)
        model2_pct = verify_hypothesis(hypothesis, model2_responses, model_ids[1], api_key)

        difference = abs(model2_pct - model1_pct)
        is_valid = difference > 1.0

        result = {
            "hypothesis": hypothesis,
            "model1_frequency": model1_pct,
            "model2_frequency": model2_pct,
            "difference": difference,
            "valid": is_valid
        }

        verified_hypotheses.append(result)

        print(f"  {model_ids[0]}: {model1_pct:.1f}%")
        print(f"  {model_ids[1]}: {model2_pct:.1f}%")
        print(f"  Difference: {difference:.1f}% ({'VALID' if is_valid else 'not valid'})")

    # Calculate average difference for valid hypotheses
    valid_diffs = [h["difference"] for h in verified_hypotheses if h["valid"]]
    avg_diff = sum(valid_diffs) / len(valid_diffs) if valid_diffs else 0

    return {
        "hypotheses": verified_hypotheses,
        "average_valid_difference": avg_diff,
        "num_valid": len(valid_diffs),
        "num_total": len(hypotheses)
    }


def main():
    import sys

    if len(sys.argv) < 2:
        print("Usage: python interpret_latents_v2.py <results_directory> [--min-score N] [--query 'question']")
        print("\nExample:")
        print("  python interpret_latents_v2.py ./results_gemini_comparison --min-score 6")
        print("\nThis follows the paper's methodology:")
        print("  1. Relabel latents based on 20 samples")
        print("  2. Filter low-scoring features")
        print("  3. Summarize differences into hypotheses")
        print("  4. Verify hypotheses with LLM judge")
        sys.exit(1)

    results_dir = sys.argv[1]
    min_score = 5.0
    query = "What are the most significant, interesting differences?"

    if "--min-score" in sys.argv:
        idx = sys.argv.index("--min-score")
        min_score = float(sys.argv[idx + 1])

    if "--query" in sys.argv:
        idx = sys.argv.index("--query")
        query = sys.argv[idx + 1]

    from dotenv import load_dotenv
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: OPENROUTER_API_KEY not found in environment")
        sys.exit(1)

    print(f"Loading results from: {results_dir}")
    full_analysis, comparison = load_results(results_dir)
    model_ids = comparison["generator_ids"]

    print(f"Extracting latent activations...")
    latent_activations = extract_latent_activations(full_analysis)
    print(f"Found {len(latent_activations)} unique latents")

    # Step 1: Relabel latents based on 20 samples
    print(f"\n{'='*80}")
    print(f"STEP 1: Relabeling latents (20 samples per latent)")
    print(f"{'='*80}\n")

    most_active = comparison["most_active_by_generator"]
    model1_latents = set(item["latent"] for item in most_active[model_ids[0]])
    model2_latents = set(item["latent"] for item in most_active[model_ids[1]])

    model1_unique = list(model1_latents - model2_latents)
    model2_unique = list(model2_latents - model1_latents)

    print(f"Relabeling {len(model1_unique)} latents unique to {model_ids[0]}...")
    model1_interpreted = []
    for latent_id in tqdm(model1_unique[:20], desc="Model 1"):
        examples = get_top_activating_examples(latent_activations, latent_id, top_k=20)
        if examples:
            interpretation = relabel_latent_with_llm(latent_id, examples, api_key)
            interpretation["latent_id"] = latent_id
            interpretation["frequency"] = len(examples)
            model1_interpreted.append(interpretation)

    print(f"\nRelabeling {len(model2_unique)} latents unique to {model_ids[1]}...")
    model2_interpreted = []
    for latent_id in tqdm(model2_unique[:20], desc="Model 2"):
        examples = get_top_activating_examples(latent_activations, latent_id, top_k=20)
        if examples:
            interpretation = relabel_latent_with_llm(latent_id, examples, api_key)
            interpretation["latent_id"] = latent_id
            interpretation["frequency"] = len(examples)
            model2_interpreted.append(interpretation)

    # Step 2: Filter low-scoring features
    print(f"\n{'='*80}")
    print(f"STEP 2: Filtering low-scoring features (min score: {min_score})")
    print(f"{'='*80}\n")

    model1_filtered = filter_low_scoring_features(model1_interpreted, min_score)
    model2_filtered = filter_low_scoring_features(model2_interpreted, min_score)

    print(f"{model_ids[0]}: {len(model1_filtered)}/{len(model1_interpreted)} features passed filter")
    print(f"{model_ids[1]}: {len(model2_filtered)}/{len(model2_interpreted)} features passed filter")

    # Step 3: Summarize into hypotheses
    print(f"\n{'='*80}")
    print(f"STEP 3: Generating hypotheses")
    print(f"{'='*80}\n")
    print(f"Query: {query}\n")

    hypotheses = summarize_differences_to_hypotheses(
        model1_filtered,
        model2_filtered,
        model_ids[0],
        model_ids[1],
        api_key,
        query
    )

    print("\nGenerated Hypotheses:")
    for i, hyp in enumerate(hypotheses, 1):
        print(f"\n{i}. {hyp}")

    # Step 4: Verify hypotheses
    verification_results = verify_all_hypotheses(hypotheses, full_analysis, comparison, api_key)

    # Print summary
    print(f"\n{'='*80}")
    print(f"VERIFICATION SUMMARY")
    print(f"{'='*80}\n")
    print(f"Valid hypotheses: {verification_results['num_valid']}/{verification_results['num_total']}")
    print(f"Average valid difference: {verification_results['average_valid_difference']:.2f}%")

    # Save results
    output_path = Path(results_dir)
    with open(output_path / "sae_diff_results.json", 'w') as f:
        json.dump({
            "model_ids": model_ids,
            "query": query,
            "min_confidence_score": min_score,
            "model1_features": model1_filtered,
            "model2_features": model2_filtered,
            "verification": verification_results
        }, f, indent=2)

    # Generate report
    report = []
    report.append("="*80)
    report.append("SAE DIFF ANALYSIS REPORT")
    report.append("="*80)
    report.append(f"\nComparing: {model_ids[0]} vs {model_ids[1]}")
    report.append(f"Query: {query}\n")

    report.append("\n" + "="*80)
    report.append("VERIFIED HYPOTHESES")
    report.append("="*80)

    for i, result in enumerate(verification_results["hypotheses"], 1):
        status = "✓ VALID" if result["valid"] else "✗ NOT VALID"
        report.append(f"\n{i}. {result['hypothesis']} [{status}]")
        report.append(f"   {model_ids[0]}: {result['model1_frequency']:.1f}%")
        report.append(f"   {model_ids[1]}: {result['model2_frequency']:.1f}%")
        report.append(f"   Difference: {result['difference']:.1f}%")

    report.append(f"\n\nSUMMARY:")
    report.append(f"  Valid hypotheses: {verification_results['num_valid']}/{verification_results['num_total']}")
    report.append(f"  Average valid difference: {verification_results['average_valid_difference']:.2f}%")

    with open(output_path / "sae_diff_report.txt", 'w') as f:
        f.write('\n'.join(report))

    print(f"\n{'='*80}")
    print("Saved results to:")
    print(f"  - {output_path / 'sae_diff_results.json'}")
    print(f"  - {output_path / 'sae_diff_report.txt'}")
    print("="*80)


if __name__ == "__main__":
    main()
