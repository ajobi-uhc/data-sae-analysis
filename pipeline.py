"""
Main analysis pipeline: compose generators + reader + SAE.

Simple flow:
    1. Generate responses from multiple model variants/checkpoints
    2. Pass responses through reader model to get activations
    3. Extract SAE latents from activations
    4. Analyze trends across model variants
"""

from typing import List, Dict
from pathlib import Path
import json
import torch
from tqdm import tqdm
from datasets import load_dataset

from core import ResponseGenerator, SAEAnalyzer, ResponseData


def load_lmsys_prompts(num_prompts: int = 100, random_sample: bool = False, seed: int = 42) -> List[str]:
    """
    Load prompts from LMSYS Chat dataset.

    Args:
        num_prompts: Number of prompts to load
        random_sample: If True, randomly sample from dataset. If False, take first N sequentially.
        seed: Random seed for reproducibility (only used if random_sample=True)

    Returns:
        List of prompts
    """
    print(f"Loading {num_prompts} prompts from LMSYS...")

    if random_sample:
        print(f"Using random sampling (seed={seed})...")
        import random
        random.seed(seed)

        # For streaming datasets, we need to sample by loading more and picking randomly
        # Load 10x the target to have a good pool
        dataset = load_dataset("lmsys/lmsys-chat-1m", split="train", streaming=True)

        candidates = []
        target_candidates = num_prompts * 10  # Load 10x for diversity

        for i, example in enumerate(dataset):
            if len(candidates) >= target_candidates:
                break

            conversation = example.get("conversation", [])
            if conversation and len(conversation) > 0:
                first_message = conversation[0]
                if first_message.get("role") == "user":
                    content = first_message.get("content", "")
                    candidates.append(content)

        print(f"Loaded {len(candidates)} candidate prompts, randomly selecting {num_prompts}...")
        prompts = random.sample(candidates, min(num_prompts, len(candidates)))
    else:
        print("Using sequential sampling (first N prompts)...")
        dataset = load_dataset("lmsys/lmsys-chat-1m", split="train", streaming=True)

        prompts = []
        for i, example in enumerate(dataset):
            if len(prompts) >= num_prompts:
                break

            conversation = example.get("conversation", [])
            if conversation and len(conversation) > 0:
                first_message = conversation[0]
                if first_message.get("role") == "user":
                    content = first_message.get("content", "")
                    if content and len(content) > 10:  # Filter out very short prompts
                        prompts.append(content)

    return prompts[:num_prompts]


def run_analysis(
    generators: List[ResponseGenerator],
    analyzer: SAEAnalyzer,
    prompts: List[str],
    output_dir: str,
    top_k_latents: int = 10,
    generation_kwargs: Dict = None,
    batch_size: int = 8
) -> Dict:
    """
    Main pipeline: run multiple generators on prompts and analyze with SAE.

    Clear stages:
    1. Generate all responses (batch)
    2. Analyze responses through reader model + SAE (batch, clearing activations as we go)

    Args:
        generators: List of ResponseGenerator instances (e.g., different checkpoints or models)
        analyzer: SAEAnalyzer with reader model + SAE
        prompts: List of prompts to test
        output_dir: Where to save results
        top_k_latents: Number of top latents to track
        generation_kwargs: Optional kwargs to pass to generate()
        batch_size: Batch size for SAE analysis

    Returns:
        Dictionary with all results
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)

    if generation_kwargs is None:
        generation_kwargs = {}

    results = {
        "num_prompts": len(prompts),
        "num_generators": len(generators),
        "generators": {}
    }

    for generator in generators:
        model_id = generator.get_model_id()
        print(f"\n{'='*80}")
        print(f"Processing: {model_id}")
        print(f"{'='*80}\n")

        # Stage 1: Batch generate all responses
        print(f"Stage 1: Generating responses for {model_id}")
        response_data_list = generator.generate_batch(prompts, **generation_kwargs)

        # Stage 2: Batch analyze responses (activations + SAE together, clearing memory as we go)
        print(f"Stage 2: Analyzing responses with SAE (batch_size={batch_size})...")
        analyses = []
        for i in tqdm(range(0, len(response_data_list), batch_size), desc="SAE Analysis"):
            batch = response_data_list[i:i + batch_size]

            for response_data in batch:
                # Process each text: extract activations -> get latents -> clear activations
                latents = analyzer.analyze_text(response_data.full_text, top_k=top_k_latents)

                analysis = {
                    "model_id": response_data.model_id,
                    "prompt": response_data.prompt,
                    "response": response_data.response,
                    "top_latents": latents
                }
                analyses.append(analysis)

            # Clear GPU cache after each batch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        generator_results = {
            "model_id": model_id,
            "analyses": analyses
        }

        results["generators"][model_id] = generator_results

        # Save results for this model
        model_file = output_path / f"{model_id.replace('/', '_')}_results.json"
        with open(model_file, "w") as f:
            json.dump(generator_results, f, indent=2)
        print(f"Saved results to {model_file}")

    # Save full results
    full_results_file = output_path / "full_analysis.json"
    with open(full_results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull analysis saved to {full_results_file}")

    return results


def run_differential_analysis(
    generator1: ResponseGenerator,
    generator2: ResponseGenerator,
    analyzer: SAEAnalyzer,
    prompts: List[str],
    output_dir: str,
    top_k_latents: int = 10,
    generation_kwargs: Dict = None,
    batch_size: int = 8
) -> Dict:
    """
    Compare two generators by diffing their activation vectors.

    For each prompt:
    1. Generate response from both models
    2. Extract activations for both responses
    3. Compute diff = activations1 - activations2
    4. Pass diff through SAE to get latent differences

    Args:
        generator1: First model generator
        generator2: Second model generator
        analyzer: SAEAnalyzer with reader model + SAE
        prompts: List of prompts to test
        output_dir: Where to save results
        top_k_latents: Number of top diff latents to track
        generation_kwargs: Optional kwargs to pass to generate()
        batch_size: Batch size for analysis

    Returns:
        Dictionary with differential analysis results
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)

    if generation_kwargs is None:
        generation_kwargs = {}

    model1_id = generator1.get_model_id()
    model2_id = generator2.get_model_id()

    print(f"\n{'='*80}")
    print(f"Differential Analysis: {model1_id} vs {model2_id}")
    print(f"{'='*80}\n")

    # Stage 1: Generate responses from both models
    print(f"Stage 1: Generating responses from {model1_id}")
    responses1 = generator1.generate_batch(prompts, **generation_kwargs)

    print(f"Stage 1: Generating responses from {model2_id}")
    responses2 = generator2.generate_batch(prompts, **generation_kwargs)

    # Stage 2: Compute activation diffs and analyze with SAE
    print(f"Stage 2: Computing activation diffs and analyzing with SAE (batch_size={batch_size})...")
    analyses = []

    for i in tqdm(range(0, len(prompts), batch_size), desc="Diff Analysis"):
        batch_end = min(i + batch_size, len(prompts))

        for j in range(i, batch_end):
            resp1 = responses1[j]
            resp2 = responses2[j]

            print(f"Prompt: {prompts[j]}")
            print(f"Response1: {resp1.response}")
            print(f"Response2: {resp2.response}")

            # Compute diff latents: activations(text1) - activations(text2) -> SAE
            diff_latents = analyzer.analyze_diff(
                resp1.full_text,
                resp2.full_text,
                top_k=top_k_latents
            )

            analysis = {
                "prompt": prompts[j],
                "model1_id": model1_id,
                "model2_id": model2_id,
                "response1": resp1.response,
                "response2": resp2.response,
                "diff_latents": diff_latents,  # Positive = more in model1, negative = more in model2
            }
            analyses.append(analysis)

        # Clear GPU cache after each batch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results = {
        "model1_id": model1_id,
        "model2_id": model2_id,
        "num_prompts": len(prompts),
        "analyses": analyses
    }

    # Save results
    results_file = output_path / f"differential_analysis_{model1_id.replace('/', '_')}_vs_{model2_id.replace('/', '_')}.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDifferential analysis saved to {results_file}")

    return results


def compare_generators(results: Dict, output_dir: str = None) -> Dict:
    """
    Compare latent activations across different generators/checkpoints.

    Identifies:
    - Latents that increase in frequency over generators
    - Latents that decrease in frequency
    - Latents with sudden changes (phase transitions)

    Args:
        results: Results from run_analysis
        output_dir: Optional directory to save comparison

    Returns:
        Comparison analysis
    """
    generator_ids = list(results["generators"].keys())

    latent_frequency = {}
    latent_activations = {}

    for gen_id in generator_ids:
        gen_data = results["generators"][gen_id]

        for analysis in gen_data["analyses"]:
            for latent_idx, activation_val in analysis["top_latents"]:
                if latent_idx not in latent_frequency:
                    latent_frequency[latent_idx] = {gid: 0 for gid in generator_ids}
                    latent_activations[latent_idx] = {gid: [] for gid in generator_ids}

                latent_frequency[latent_idx][gen_id] += 1
                latent_activations[latent_idx][gen_id].append(activation_val)

    comparison = {
        "generator_ids": generator_ids,
        "increasing_frequency": [],
        "decreasing_frequency": [],
        "phase_transitions": [],
        "most_active_by_generator": {}
    }

    for latent_idx, freq_dict in latent_frequency.items():
        freqs = [freq_dict[gid] for gid in generator_ids]

        if len(freqs) < 2:
            continue

        if freqs[-1] > freqs[0] * 2 and freqs[0] > 0:
            comparison["increasing_frequency"].append({
                "latent": latent_idx,
                "trajectory": freqs,
                "start_freq": freqs[0],
                "end_freq": freqs[-1],
                "ratio": freqs[-1] / max(freqs[0], 1)
            })

        if freqs[0] > freqs[-1] * 2 and freqs[-1] > 0:
            comparison["decreasing_frequency"].append({
                "latent": latent_idx,
                "trajectory": freqs,
                "start_freq": freqs[0],
                "end_freq": freqs[-1],
                "ratio": freqs[0] / max(freqs[-1], 1)
            })

        if len(freqs) > 2:
            import numpy as np
            diffs = np.diff(freqs)
            if len(diffs) > 0:
                max_jump_idx = np.argmax(np.abs(diffs))
                max_jump = diffs[max_jump_idx]

                mean_abs_diff = np.mean(np.abs(diffs))
                if abs(max_jump) > mean_abs_diff * 3:
                    comparison["phase_transitions"].append({
                        "latent": latent_idx,
                        "transition_between": [generator_ids[max_jump_idx], generator_ids[max_jump_idx + 1]],
                        "jump_size": int(max_jump),
                        "trajectory": freqs
                    })

    for gen_id in generator_ids:
        top_latents_for_gen = sorted(
            latent_frequency.items(),
            key=lambda x: x[1][gen_id],
            reverse=True
        )[:20]

        comparison["most_active_by_generator"][gen_id] = [
            {"latent": lat, "frequency": freq[gen_id]}
            for lat, freq in top_latents_for_gen
        ]

    comparison["increasing_frequency"].sort(key=lambda x: x["ratio"], reverse=True)
    comparison["decreasing_frequency"].sort(key=lambda x: x["ratio"], reverse=True)
    comparison["phase_transitions"].sort(key=lambda x: abs(x["jump_size"]), reverse=True)

    if output_dir:
        output_path = Path(output_dir)
        comparison_file = output_path / "comparison_analysis.json"
        with open(comparison_file, "w") as f:
            json.dump(comparison, f, indent=2)
        print(f"Comparison saved to {comparison_file}")

    return comparison


def print_comparison_summary(comparison: Dict):
    """Print a summary of the comparison analysis."""
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)

    print(f"\nGenerators compared: {len(comparison['generator_ids'])}")
    for i, gen_id in enumerate(comparison['generator_ids']):
        print(f"  {i+1}. {gen_id}")

    print(f"\nLatents with increasing frequency: {len(comparison['increasing_frequency'])}")
    if comparison['increasing_frequency']:
        print("  Top 5:")
        for i, item in enumerate(comparison['increasing_frequency'][:5]):
            print(f"    {i+1}. Latent {item['latent']}: {item['start_freq']} -> {item['end_freq']} ({item['ratio']:.2f}x)")

    print(f"\nLatents with decreasing frequency: {len(comparison['decreasing_frequency'])}")
    if comparison['decreasing_frequency']:
        print("  Top 5:")
        for i, item in enumerate(comparison['decreasing_frequency'][:5]):
            print(f"    {i+1}. Latent {item['latent']}: {item['start_freq']} -> {item['end_freq']} ({item['ratio']:.2f}x)")

    print(f"\nPhase transitions detected: {len(comparison['phase_transitions'])}")
    if comparison['phase_transitions']:
        print("  Top 5:")
        for i, item in enumerate(comparison['phase_transitions'][:5]):
            print(f"    {i+1}. Latent {item['latent']}: jump of {item['jump_size']} between {item['transition_between'][0]} and {item['transition_between'][1]}")

    print("="*80)
