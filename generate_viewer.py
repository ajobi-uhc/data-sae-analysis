"""
Generate interactive viewer from existing results.
"""

import json
from pathlib import Path
import sys
from interactive_viewer import create_interactive_viewer


def load_results_from_folder(results_dir: str):
    """Load results and comparison data from a results folder."""
    results_path = Path(results_dir)

    if not results_path.exists():
        raise ValueError(f"Results directory not found: {results_dir}")

    # Load full_analysis.json
    full_analysis_file = results_path / "full_analysis.json"
    if not full_analysis_file.exists():
        raise ValueError(f"full_analysis.json not found in {results_dir}")

    with open(full_analysis_file, 'r') as f:
        full_analysis = json.load(f)

    # Load comparison_analysis.json
    comparison_file = results_path / "comparison_analysis.json"
    if not comparison_file.exists():
        raise ValueError(f"comparison_analysis.json not found in {results_dir}")

    with open(comparison_file, 'r') as f:
        comparison = json.load(f)

    # Extract results from full_analysis
    # The full_analysis has structure: {"generators": {"model_id": {"analyses": [...]}}}}
    results = []
    for generator_id, generator_data in full_analysis.get("generators", {}).items():
        for analysis in generator_data.get("analyses", []):
            results.append(analysis)

    # Calculate overlap stats for comparison
    # Extract unique latents from comparison
    model_ids = comparison.get("generator_ids", [])
    most_active = comparison.get("most_active_by_generator", {})

    # Build unique latents lists
    model1_unique = []
    model2_unique = []

    if len(model_ids) >= 2:
        model1_latents = set(item["latent"] for item in most_active.get(model_ids[0], []))
        model2_latents = set(item["latent"] for item in most_active.get(model_ids[1], []))

        model1_unique = list(model1_latents - model2_latents)
        model2_unique = list(model2_latents - model1_latents)

    # Add overlap calculation
    comparison["model1_unique_latents"] = model1_unique
    comparison["model2_unique_latents"] = model2_unique

    # Calculate average overlap percentage
    total_prompts = full_analysis.get("num_prompts", 0)
    if total_prompts > 0:
        # Simple overlap: shared latents / total unique latents
        all_latents = set(model1_unique) | set(model2_unique)
        shared_latents = model1_latents & model2_latents if len(model_ids) >= 2 else set()
        if all_latents:
            comparison["avg_overlap_percentage"] = (len(shared_latents) / (len(all_latents) + len(shared_latents))) * 100
        else:
            comparison["avg_overlap_percentage"] = 0
    else:
        comparison["avg_overlap_percentage"] = 0

    return results, comparison


def main():
    if len(sys.argv) < 2:
        print("Usage: python generate_viewer.py <results_directory>")
        print("\nExample:")
        print("  python generate_viewer.py ./results_gemini_comparison")
        sys.exit(1)

    results_dir = sys.argv[1]

    print(f"Loading results from: {results_dir}")
    try:
        results, comparison = load_results_from_folder(results_dir)
        print(f"✓ Loaded {len(results)} results")

        print("\nGenerating interactive viewer...")
        viewer_path = create_interactive_viewer(
            comparison=comparison,
            results=results,
            output_dir=results_dir
        )

        print(f"\n✓ Interactive viewer generated!")
        print(f"\n📊 Open in your browser:")
        print(f"   {viewer_path}")
        print("\n   Features:")
        print("   • Navigate with arrow keys or buttons")
        print("   • Click latents to see where they appear")
        print("   • Compare responses side-by-side")
        print("   • Explore unique latents per model")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
