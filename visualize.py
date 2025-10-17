"""
Visualization utilities for latent analysis across model variants.
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List
from pathlib import Path


def plot_latent_trajectories(
    comparison: Dict,
    output_dir: str,
    top_n: int = 10,
    category: str = "increasing_frequency"
):
    """
    Plot trajectories of top latents across generators.

    Args:
        comparison: Results from compare_generators
        output_dir: Directory to save plots
        top_n: Number of top latents to plot
        category: Which category to plot (increasing_frequency, decreasing_frequency, phase_transitions)
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)

    generator_ids = comparison["generator_ids"]
    latents_to_plot = comparison.get(category, [])[:top_n]

    if not latents_to_plot:
        print(f"No latents found in category: {category}")
        return

    fig, ax = plt.subplots(figsize=(12, 6))

    for item in latents_to_plot:
        latent_idx = item["latent"]
        trajectory = item["trajectory"]

        ax.plot(
            range(len(trajectory)),
            trajectory,
            marker='o',
            label=f"Latent {latent_idx}",
            linewidth=2,
            markersize=6
        )

    ax.set_xlabel("Generator Index", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title(f"Top {top_n} Latents - {category.replace('_', ' ').title()}", fontsize=14)
    ax.set_xticks(range(len(generator_ids)))
    ax.set_xticklabels([gid.split('/')[-1] for gid in generator_ids], rotation=45, ha='right')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    plot_file = output_path / f"trajectory_{category}.png"
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    print(f"Saved plot to {plot_file}")
    plt.close()


def plot_phase_transitions(comparison: Dict, output_dir: str, top_n: int = 10):
    """
    Visualize latents with phase transitions.

    Args:
        comparison: Results from compare_generators
        output_dir: Directory to save plots
        top_n: Number of top transitions to plot
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)

    transitions = comparison.get("phase_transitions", [])[:top_n]

    if not transitions:
        print("No phase transitions found")
        return

    generator_ids = comparison["generator_ids"]

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()

    for idx, item in enumerate(transitions):
        if idx >= len(axes):
            break

        ax = axes[idx]
        latent_idx = item["latent"]
        trajectory = item["trajectory"]
        transition_idx = generator_ids.index(item["transition_between"][0])

        ax.plot(range(len(trajectory)), trajectory, marker='o', linewidth=2, markersize=6)
        ax.axvline(x=transition_idx + 0.5, color='red', linestyle='--', alpha=0.7, label='Transition')

        ax.set_title(f"Latent {latent_idx}\nJump: {item['jump_size']}", fontsize=10)
        ax.set_xlabel("Generator", fontsize=9)
        ax.set_ylabel("Frequency", fontsize=9)
        ax.grid(True, alpha=0.3)

        ax.set_xticks(range(len(generator_ids)))
        ax.set_xticklabels([gid.split('/')[-1] for gid in generator_ids], rotation=45, ha='right', fontsize=7)

    for idx in range(len(transitions), len(axes)):
        axes[idx].axis('off')

    plt.suptitle(f"Top {min(top_n, len(transitions))} Phase Transitions", fontsize=16)
    plt.tight_layout()

    plot_file = output_path / "phase_transitions.png"
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    print(f"Saved plot to {plot_file}")
    plt.close()


def plot_latent_heatmap(comparison: Dict, output_dir: str, top_n: int = 20):
    """
    Create a heatmap showing latent frequencies across all generators.

    Args:
        comparison: Results from compare_generators
        output_dir: Directory to save plots
        top_n: Number of top latents to include
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)

    generator_ids = comparison["generator_ids"]

    all_latents = set()
    for category in ["increasing_frequency", "decreasing_frequency", "phase_transitions"]:
        for item in comparison.get(category, [])[:top_n]:
            all_latents.add(item["latent"])

    if not all_latents:
        print("No latents to plot in heatmap")
        return

    all_latents = sorted(all_latents)[:top_n]

    latent_matrix = []
    for latent in all_latents:
        row = []
        for gen_id in generator_ids:
            found = False
            for category in ["increasing_frequency", "decreasing_frequency", "phase_transitions"]:
                for item in comparison.get(category, []):
                    if item["latent"] == latent:
                        gen_idx = generator_ids.index(gen_id)
                        freq = item["trajectory"][gen_idx] if gen_idx < len(item["trajectory"]) else 0
                        row.append(freq)
                        found = True
                        break
                if found:
                    break
            if not found:
                row.append(0)
        latent_matrix.append(row)

    latent_matrix = np.array(latent_matrix)

    fig, ax = plt.subplots(figsize=(12, 8))

    im = ax.imshow(latent_matrix, aspect='auto', cmap='viridis')

    ax.set_xticks(range(len(generator_ids)))
    ax.set_xticklabels([gid.split('/')[-1] for gid in generator_ids], rotation=45, ha='right')
    ax.set_yticks(range(len(all_latents)))
    ax.set_yticklabels([f"Latent {lat}" for lat in all_latents])

    ax.set_xlabel("Generator", fontsize=12)
    ax.set_ylabel("Latent", fontsize=12)
    ax.set_title("Latent Frequency Heatmap", fontsize=14)

    plt.colorbar(im, ax=ax, label='Frequency')
    plt.tight_layout()

    plot_file = output_path / "latent_heatmap.png"
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    print(f"Saved heatmap to {plot_file}")
    plt.close()


def create_all_visualizations(comparison: Dict, output_dir: str):
    """
    Generate all visualizations for a comparison analysis.

    Args:
        comparison: Results from compare_generators
        output_dir: Directory to save plots
    """
    print("\nGenerating visualizations...")

    plot_latent_trajectories(comparison, output_dir, top_n=10, category="increasing_frequency")
    plot_latent_trajectories(comparison, output_dir, top_n=10, category="decreasing_frequency")

    plot_phase_transitions(comparison, output_dir, top_n=10)

    plot_latent_heatmap(comparison, output_dir, top_n=20)

    print(f"\nAll visualizations saved to {output_dir}")
