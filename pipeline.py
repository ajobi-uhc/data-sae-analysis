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
from tqdm import tqdm
from datasets import load_dataset

from core import ResponseGenerator, SAEAnalyzer, ResponseData


def load_lmsys_prompts(num_prompts: int = 100) -> List[str]:
    """
    Load prompts from LMSYS Chat dataset.

    Args:
        num_prompts: Number of prompts to load

    Returns:
        List of prompts
    """
    print(f"Loading {num_prompts} prompts from LMSYS...")

    dataset = load_dataset("lmsys/lmsys-chat-1m", split="train", streaming=True)

    prompts = []
    for i, example in enumerate(dataset):
        if i >= num_prompts:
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
    generation_kwargs: Dict = None
) -> Dict:
    """
    Main pipeline: run multiple generators on prompts and analyze with SAE.

    Args:
        generators: List of ResponseGenerator instances (e.g., different checkpoints or models)
        analyzer: SAEAnalyzer with reader model + SAE
        prompts: List of prompts to test
        output_dir: Where to save results
        top_k_latents: Number of top latents to track
        generation_kwargs: Optional kwargs to pass to generate()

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

        generator_results = {
            "model_id": model_id,
            "analyses": []
        }

        # Use batch generation if available
        if hasattr(generator, 'generate_batch'):
            print(f"Using batch generation for {model_id}")
            response_data_list = generator.generate_batch(prompts, **generation_kwargs)

            # Batch SAE analysis if available
            if hasattr(analyzer, 'analyze_batch'):
                print(f"Using batch SAE analysis...")
                texts = [rd.full_text for rd in response_data_list]
                latents_list = analyzer.analyze_batch(texts, top_k=top_k_latents, batch_size=8)

                for response_data, latents in zip(response_data_list, latents_list):
                    analysis = {
                        "model_id": response_data.model_id,
                        "prompt": response_data.prompt,
                        "response": response_data.response,
                        "top_latents": latents
                    }
                    generator_results["analyses"].append(analysis)
            else:
                # Fall back to sequential SAE analysis
                print(f"Analyzing responses with SAE...")
                for response_data in tqdm(response_data_list, desc=f"SAE Analysis"):
                    analysis = analyzer.analyze_response(response_data, top_k=top_k_latents)
                    generator_results["analyses"].append(analysis)
        else:
            # Fall back to sequential generation
            for prompt in tqdm(prompts, desc=f"Analyzing {model_id}"):
                response = generator.generate(prompt, **generation_kwargs)

                response_data = ResponseData(
                    prompt=prompt,
                    response=response,
                    model_id=model_id
                )

                analysis = analyzer.analyze_response(response_data, top_k=top_k_latents)
                generator_results["analyses"].append(analysis)

        results["generators"][model_id] = generator_results

        model_file = output_path / f"{model_id.replace('/', '_')}_results.json"
        with open(model_file, "w") as f:
            json.dump(generator_results, f, indent=2)
        print(f"Saved results to {model_file}")

        if hasattr(generator, 'cleanup'):
            generator.cleanup()

    full_results_file = output_path / "full_analysis.json"
    with open(full_results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull analysis saved to {full_results_file}")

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
