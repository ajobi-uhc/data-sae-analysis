"""
Analyze top differential latents and generate testable hypotheses.

This script:
1. Loads differential analysis results
2. Computes importance scores (frequency × magnitude) for each latent
3. Extracts top 20 by importance and top 20 by magnitude
4. For each top latent, shows the prompts where it activates most strongly
5. Uses batch LLM inference to generate hypotheses about what behavioral differences each latent represents

The goal is to understand how Gemini 2.5 Flash differs from Gemini 2.0 Flash.
Since diff = act(2.5) - act(2.0), positive magnitudes indicate directions where 2.5 is MORE active.

python analyze_top_latents.py results_gemini25_more/differential_analysis_google_gemini-2.0-flash-001_vs_google_gemini-2.5-flash.json \
      --output latent_analysis_report.md \
      --top-k 20 \
      --batch-size 5
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Tuple
from dataclasses import dataclass
from collections import defaultdict
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


@dataclass
class LatentAnalysis:
    """Analysis for a single latent."""
    latent_id: int
    frequency: int
    max_magnitude: float
    avg_magnitude: float
    importance_score: float  # frequency × avg_magnitude
    top_examples: List[Dict]  # Top examples sorted by magnitude


def load_differential_results(results_file: str) -> Dict:
    """Load differential analysis results from JSON."""
    with open(results_file, 'r') as f:
        return json.load(f)


def compute_latent_statistics(results: Dict) -> Dict[int, LatentAnalysis]:
    """
    Compute statistics for each latent across all prompts.

    Returns:
        Dict mapping latent_id to LatentAnalysis
    """
    latent_data = defaultdict(lambda: {
        'frequency': 0,
        'magnitudes': [],
        'examples': []
    })

    # Collect data for each latent
    for analysis in results['analyses']:
        prompt = analysis['prompt']
        response1 = analysis['response1']
        response2 = analysis['response2']

        for latent_id, magnitude in analysis['diff_latents']:
            latent_data[latent_id]['frequency'] += 1
            latent_data[latent_id]['magnitudes'].append(magnitude)
            latent_data[latent_id]['examples'].append({
                'prompt': prompt,
                'magnitude': magnitude,
                'response1': response1,
                'response2': response2
            })

    # Compute statistics
    latent_analyses = {}
    for latent_id, data in latent_data.items():
        magnitudes = data['magnitudes']
        avg_mag = sum(magnitudes) / len(magnitudes)
        max_mag = max(magnitudes)
        frequency = data['frequency']

        # Sort examples by magnitude
        examples = sorted(data['examples'], key=lambda x: x['magnitude'], reverse=True)

        latent_analyses[latent_id] = LatentAnalysis(
            latent_id=latent_id,
            frequency=frequency,
            max_magnitude=max_mag,
            avg_magnitude=avg_mag,
            importance_score=frequency * avg_mag,
            top_examples=examples[:10]  # Keep top 10
        )

    return latent_analyses


def get_top_latents(
    latent_analyses: Dict[int, LatentAnalysis],
    top_k_importance: int = 20,
    top_k_magnitude: int = 20
) -> Tuple[List[LatentAnalysis], List[LatentAnalysis]]:
    """
    Get top latents by importance and by magnitude.

    Returns:
        (top_by_importance, top_by_magnitude)
    """
    all_latents = list(latent_analyses.values())

    top_by_importance = sorted(all_latents, key=lambda x: x.importance_score, reverse=True)[:top_k_importance]
    top_by_magnitude = sorted(all_latents, key=lambda x: x.max_magnitude, reverse=True)[:top_k_magnitude]

    return top_by_importance, top_by_magnitude


def format_examples_for_llm(latent: LatentAnalysis, num_examples: int = 5) -> str:
    """Format top examples for a latent to show to an LLM."""
    examples_text = []

    for i, ex in enumerate(latent.top_examples[:num_examples], 1):
        examples_text.append(f"""
Example {i} (magnitude: {ex['magnitude']:.4f}):
PROMPT: {ex['prompt']}

GEMINI 2.0 FLASH RESPONSE:
{ex['response1'][:500]}{'...' if len(ex['response1']) > 500 else ''}

GEMINI 2.5 FLASH RESPONSE:
{ex['response2'][:500]}{'...' if len(ex['response2']) > 500 else ''}
""")

    return "\n" + "="*80 + "\n".join(examples_text)


def generate_hypothesis_prompt(latent: LatentAnalysis, model1_id: str, model2_id: str) -> str:
    """Create a prompt for the LLM to generate a hypothesis about a latent."""

    examples = format_examples_for_llm(latent, num_examples=5)

    return f"""You are analyzing differential activations between two language models: {model1_id} and {model2_id}.

We computed activation differences as: diff = activations({model2_id}) - activations({model1_id})

This means POSITIVE magnitudes indicate directions where {model2_id} is MORE active than {model1_id}.

LATENT #{latent.latent_id} STATISTICS:
- Frequency: Appears in {latent.frequency} prompts
- Average magnitude: {latent.avg_magnitude:.4f}
- Max magnitude: {latent.max_magnitude:.4f}
- Importance score: {latent.importance_score:.2f} (frequency × avg magnitude)

Below are the top 5 examples where this latent had the highest activation:
{examples}

Based on these examples, analyze the behavioral difference this latent captures. Your analysis should:

1. Identify the COMMON PATTERN across examples where this latent activates strongly
2. Describe what aspect of {model2_id}'s behavior is different from {model1_id}
3. Formulate a TESTABLE HYPOTHESIS about the behavioral difference

Format your response as:

**Pattern Observed:**
[Describe what's common across the high-activation examples]

**Behavioral Difference:**
[Explain how {model2_id} differs from {model1_id} in these cases]

**Testable Hypothesis:**
[State a clear, testable hypothesis about when/why {model2_id} behaves differently]

**Suggested Test:**
[Propose a way to test this hypothesis with new prompts]

Keep your analysis concise (200-300 words total)."""


def batch_generate_hypotheses(
    latents: List[LatentAnalysis],
    model1_id: str,
    model2_id: str,
    api_key: str,
    model: str = "anthropic/claude-4.5-haiku",
    batch_size: int = 5
) -> Dict[int, str]:
    """
    Generate hypotheses for multiple latents using batch inference.

    Args:
        latents: List of LatentAnalysis objects
        model1_id: First model identifier
        model2_id: Second model identifier
        api_key: OpenRouter API key
        model: Model to use for hypothesis generation (default: claude-3.5-haiku)
        batch_size: Number of requests to process concurrently

    Returns:
        Dict mapping latent_id to hypothesis text
    """
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key
    )

    hypotheses = {}

    # Process in batches
    for i in range(0, len(latents), batch_size):
        batch = latents[i:i + batch_size]

        print(f"\nGenerating hypotheses for latents {i+1}-{min(i+batch_size, len(latents))}...")

        for latent in batch:
            prompt = generate_hypothesis_prompt(latent, model1_id, model2_id)

            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=1000
                )

                hypotheses[latent.latent_id] = response.choices[0].message.content
                print(f"  ✓ Generated hypothesis for latent {latent.latent_id}")

            except Exception as e:
                print(f"  ✗ Error generating hypothesis for latent {latent.latent_id}: {e}")
                hypotheses[latent.latent_id] = f"Error: {e}"

    return hypotheses


def create_analysis_report(
    results: Dict,
    top_by_importance: List[LatentAnalysis],
    top_by_magnitude: List[LatentAnalysis],
    hypotheses_importance: Dict[int, str],
    hypotheses_magnitude: Dict[int, str],
    output_file: str
):
    """Create a comprehensive markdown report."""

    model1_id = results['model1_id']
    model2_id = results['model2_id']

    report = f"""# Differential Latent Analysis: {model2_id} vs {model1_id}

**Analysis Date:** {Path(output_file).stem}
**Total Prompts Analyzed:** {results['num_prompts']}
**Models Compared:**
- Model 1 (baseline): `{model1_id}`
- Model 2 (comparison): `{model2_id}`

**Methodology:**
We computed activation differences as: `diff = activations(Model 2) - activations(Model 1)`

This means:
- **Positive magnitudes** = Model 2 is MORE active (different from Model 1)
- **Importance Score** = frequency × average magnitude

---

## Top 20 Latents by Importance Score (Frequency × Magnitude)

These latents appear frequently AND have strong activation differences, making them the most important for understanding systematic behavioral differences.

"""

    for i, latent in enumerate(top_by_importance, 1):
        hypothesis = hypotheses_importance.get(latent.latent_id, "No hypothesis generated")

        report += f"""
### {i}. Latent #{latent.latent_id}

**Statistics:**
- Importance Score: {latent.importance_score:.2f}
- Frequency: {latent.frequency} prompts ({latent.frequency/results['num_prompts']*100:.1f}%)
- Average Magnitude: {latent.avg_magnitude:.4f}
- Max Magnitude: {latent.max_magnitude:.4f}

**Analysis:**
{hypothesis}

---
"""

    report += """
## Top 20 Latents by Maximum Magnitude

These latents show the STRONGEST individual differences, even if they don't appear as frequently.

"""

    for i, latent in enumerate(top_by_magnitude, 1):
        hypothesis = hypotheses_magnitude.get(latent.latent_id, "No hypothesis generated")

        report += f"""
### {i}. Latent #{latent.latent_id}

**Statistics:**
- Max Magnitude: {latent.max_magnitude:.4f}
- Importance Score: {latent.importance_score:.2f}
- Frequency: {latent.frequency} prompts ({latent.frequency/results['num_prompts']*100:.1f}%)
- Average Magnitude: {latent.avg_magnitude:.4f}

**Analysis:**
{hypothesis}

---
"""

    # Save report
    with open(output_file, 'w') as f:
        f.write(report)

    print(f"\n✓ Analysis report saved to {output_file}")


def main():
    import sys

    if len(sys.argv) < 2:
        print("Usage: python analyze_top_latents.py <differential_analysis.json> [options]")
        print("\nExample:")
        print("  python analyze_top_latents.py results_gemini25_more/differential_analysis_*.json \\")
        print("    --output latent_analysis_report.md \\")
        print("    --top-k 20 \\")
        print("    --model anthropic/claude-3.5-haiku \\")
        print("    --batch-size 5")
        print("\nOptions:")
        print("  --output FILE        Output markdown file (default: latent_analysis_report.md)")
        print("  --top-k N           Number of top latents to analyze (default: 20)")
        print("  --model MODEL       OpenRouter model for hypothesis generation (default: anthropic/claude-3.5-haiku)")
        print("  --batch-size N      Batch size for LLM inference (default: 5)")
        sys.exit(1)

    results_file = sys.argv[1]
    output_file = "latent_analysis_report.md"
    top_k = 20
    model = "anthropic/claude-3.5-haiku"
    batch_size = 5

    if "--output" in sys.argv:
        idx = sys.argv.index("--output")
        output_file = sys.argv[idx + 1]

    if "--top-k" in sys.argv:
        idx = sys.argv.index("--top-k")
        top_k = int(sys.argv[idx + 1])

    if "--model" in sys.argv:
        idx = sys.argv.index("--model")
        model = sys.argv[idx + 1]

    if "--batch-size" in sys.argv:
        idx = sys.argv.index("--batch-size")
        batch_size = int(sys.argv[idx + 1])

    # Get API key
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Please set OPENROUTER_API_KEY environment variable")

    print("="*80)
    print("DIFFERENTIAL LATENT ANALYSIS WITH HYPOTHESIS GENERATION")
    print("="*80)

    # Load results
    print(f"\nLoading differential analysis from {results_file}...")
    results = load_differential_results(results_file)
    print(f"Loaded {results['num_prompts']} prompts")
    print(f"Model 1: {results['model1_id']}")
    print(f"Model 2: {results['model2_id']}")

    # Compute statistics
    print("\nComputing latent statistics...")
    latent_analyses = compute_latent_statistics(results)
    print(f"Analyzed {len(latent_analyses)} unique latents")

    # Get top latents
    print(f"\nExtracting top {top_k} latents by importance and magnitude...")
    top_by_importance, top_by_magnitude = get_top_latents(
        latent_analyses,
        top_k_importance=top_k,
        top_k_magnitude=top_k
    )

    print(f"\nTop 5 by importance score:")
    for i, latent in enumerate(top_by_importance[:5], 1):
        print(f"  {i}. Latent {latent.latent_id}: importance={latent.importance_score:.2f}, "
              f"freq={latent.frequency}, avg_mag={latent.avg_magnitude:.4f}")

    print(f"\nTop 5 by max magnitude:")
    for i, latent in enumerate(top_by_magnitude[:5], 1):
        print(f"  {i}. Latent {latent.latent_id}: max_mag={latent.max_magnitude:.4f}, "
              f"freq={latent.frequency}, importance={latent.importance_score:.2f}")

    # Generate hypotheses
    print(f"\nGenerating hypotheses using {model} (batch_size={batch_size})...")
    print("This may take a few minutes...")

    print("\n[1/2] Generating hypotheses for top latents by importance...")
    hypotheses_importance = batch_generate_hypotheses(
        top_by_importance,
        results['model1_id'],
        results['model2_id'],
        api_key,
        model=model,
        batch_size=batch_size
    )

    print("\n[2/2] Generating hypotheses for top latents by magnitude...")
    hypotheses_magnitude = batch_generate_hypotheses(
        top_by_magnitude,
        results['model1_id'],
        results['model2_id'],
        api_key,
        model=model,
        batch_size=batch_size
    )

    # Create report
    print("\nCreating analysis report...")
    create_analysis_report(
        results,
        top_by_importance,
        top_by_magnitude,
        hypotheses_importance,
        hypotheses_magnitude,
        output_file
    )

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print(f"Report saved to: {output_file}")
    print("="*80)


if __name__ == "__main__":
    main()
