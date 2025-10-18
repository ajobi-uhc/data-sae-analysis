"""
Differential comparison of Gemini 2.0 Flash vs 2.5 Flash using activation diffs.

This script:
1. Loads prompts from LMSYS
2. Generates responses from both Gemini models
3. For each prompt pair:
   - Extracts activations from Llama 8B layer 19 for both responses
   - Computes diff = activations(response1) - activations(response2)
   - Passes diff through SAE to get differential latents
4. Analyzes which latents show the biggest differences between models
"""

import os
from core import load_sae_analyzer
from generators import OpenRouterGenerator
from pipeline import load_lmsys_prompts, run_differential_analysis
from dotenv import load_dotenv

load_dotenv()

def main():
    # Set your OpenRouter API key
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Please set OPENROUTER_API_KEY environment variable")

    print("="*80)
    print("Gemini 2.0 Flash vs 2.5 Flash - Differential Analysis")
    print("="*80)

    # Load prompts from LMSYS
    prompts = load_lmsys_prompts(num_prompts=500)
    print(f"\nLoaded {len(prompts)} prompts from LMSYS")

    # Create generators for both Gemini models
    print("\nSetting up Gemini generators...")
    generator1 = OpenRouterGenerator("google/gemini-2.0-flash-001", api_key=api_key)
    generator2 = OpenRouterGenerator("google/gemini-2.5-flash", api_key=api_key)

    print(f"Model 1: {generator1.get_model_id()}")
    print(f"Model 2: {generator2.get_model_id()}")

    # Load reader model (Llama 8B) + SAE
    print("\nLoading reader model (Llama 8B) and SAE...")
    analyzer = load_sae_analyzer(
        reader_model_name="meta-llama/Llama-3.1-8B-Instruct",
        sae_repo="Goodfire/Llama-3.1-8B-Instruct-SAE-l19",
        layer_idx=19,
        device="cuda"
    )

    # Run differential analysis
    print("\nRunning differential analysis...")
    results = run_differential_analysis(
        generator1=generator1,
        generator2=generator2,
        analyzer=analyzer,
        prompts=prompts,
        output_dir="./results_gemini_diff_comparison",
        top_k_latents=20,
        generation_kwargs={"max_tokens": 400, "temperature": 1.0},
        batch_size=8
    )

    # Analyze which latents appear most frequently
    print("\n" + "="*80)
    print("TOP DIFFERENTIAL LATENTS")
    print("="*80)

    latent_frequencies = {}
    latent_values = {}

    for analysis in results["analyses"]:
        for latent_idx, value in analysis["diff_latents"]:
            if latent_idx not in latent_frequencies:
                latent_frequencies[latent_idx] = 0
                latent_values[latent_idx] = []
            latent_frequencies[latent_idx] += 1
            latent_values[latent_idx].append(value)

    # Sort by frequency
    top_latents = sorted(latent_frequencies.items(), key=lambda x: x[1], reverse=True)[:20]

    print(f"\nMost frequently different latents (positive = more in {generator1.get_model_id()}):")
    for i, (latent_idx, freq) in enumerate(top_latents):
        avg_value = sum(latent_values[latent_idx]) / len(latent_values[latent_idx])
        print(f"{i+1:2d}. Latent {latent_idx:6d}: appears in {freq:3d}/{len(prompts)} prompts, avg value: {avg_value:+.4f}")

    print("\n" + "="*80)
    print("Analysis complete!")
    print(f"Results saved to: ./results_gemini_diff_comparison")
    print("="*80)


if __name__ == "__main__":
    main()
