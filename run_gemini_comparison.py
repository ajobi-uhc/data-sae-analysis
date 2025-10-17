"""
Compare Gemini 2.0 Flash vs 2.5 Flash using SAE latent analysis.

This script:
1. Loads 100 prompts from LMSYS
2. Generates responses from both Gemini models via OpenRouter
3. Passes responses through Llama 8B (reader model) to extract layer 19 activations
4. Encodes activations with Goodfire SAE to get latents
5. Analyzes and visualizes differences between the two models
"""

import os
from core import load_sae_analyzer
from generators import OpenRouterGenerator
from pipeline import load_lmsys_prompts, run_analysis, compare_generators, print_comparison_summary
from interactive_viewer import create_interactive_viewer
from dotenv import load_dotenv

load_dotenv()

def main():
    # Set your OpenRouter API key
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Please set OPENROUTER_API_KEY environment variable")

    print("="*80)
    print("Gemini 2.0 Flash vs 2.5 Flash Comparison")
    print("="*80)

    # Load prompts from LMSYS
    prompts = load_lmsys_prompts(num_prompts=100)
    print(f"\nLoaded {len(prompts)} prompts from LMSYS")

    # Create generators for both Gemini models
    print("\nSetting up Gemini generators...")
    generators = [
        OpenRouterGenerator("google/gemini-2.0-flash-001", api_key=api_key),
        OpenRouterGenerator("google/gemini-2.5-flash", api_key=api_key),  # This is 2.5
    ]

    print("Generators created:")
    for gen in generators:
        print(f"  - {gen.get_model_id()}")

    # Load reader model (Llama 8B) + SAE
    print("\nLoading reader model (Llama 8B) and SAE...")
    analyzer = load_sae_analyzer(
        reader_model_name="meta-llama/Llama-3.1-8B-Instruct",
        sae_repo="Goodfire/Llama-3.1-8B-Instruct-SAE-l19",
        layer_idx=19,
        device="cuda"
    )

    # Run analysis pipeline
    print("\nRunning analysis pipeline...")
    results = run_analysis(
        generators=generators,
        analyzer=analyzer,
        prompts=prompts,
        output_dir="./results_gemini_comparison",
        top_k_latents=10,
        generation_kwargs={"max_tokens": 100, "temperature": 1.0}
    )

    # Compare the two models
    print("\nComparing Gemini models...")
    comparison = compare_generators(results, output_dir="./results_gemini_comparison")

    # Print summary
    print_comparison_summary(comparison)

    # Create interactive HTML viewer
    print("\nGenerating interactive viewer...")
    viewer_path = create_interactive_viewer(
        comparison=comparison,
        results=results,
        output_dir="./results_gemini_comparison"
    )

    print("\n" + "="*80)
    print("Analysis complete!")
    print("Results saved to: ./results_gemini_comparison")
    print(f"\n📊 Open the interactive viewer:")
    print(f"   {viewer_path}")
    print("\n   You can open this file in your browser to:")
    print("   • Cycle through all prompts with arrow keys or buttons")
    print("   • Click on latents to see where they appear across prompts")
    print("   • Compare responses side-by-side")
    print("   • Explore unique latents for each model")
    print("="*80)


if __name__ == "__main__":
    main()
