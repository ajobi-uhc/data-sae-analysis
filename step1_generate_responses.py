"""
Step 1: Generate responses from two models and save to JSONL.

This script:
1. Loads prompts from LMSYS
2. Generates responses from both models
3. Saves results to JSONL (one line per prompt)

Run this first, then run step2_analyze_diff.py
python step1_generate_responses.py google/gemini-2.0-flash-001 google/gemini-2.5-flash \
    --num-prompts 10 --output generations.jsonl --max-tokens 400 --temperature 0 --random-sample
"""

import os
import json
from pathlib import Path
from generators import OpenRouterGenerator

from pipeline import load_lmsys_prompts
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()


def generate_and_save(
    model1_id: str,
    model2_id: str,
    num_prompts: int = 500,
    output_file: str = "./generations.jsonl",
    generation_kwargs: dict = None,
    random_sample: bool = False,
    seed: int = 42
):
    """
    Generate responses from two models and save to JSONL.

    Args:
        model1_id: First model ID (e.g., "google/gemini-2.0-flash-001")
        model2_id: Second model ID (e.g., "google/gemini-2.5-flash")
        num_prompts: Number of prompts to process
        output_file: Where to save JSONL
        generation_kwargs: Generation parameters (max_tokens, temperature, etc.)
        random_sample: If True, randomly sample prompts. If False, take first N.
        seed: Random seed for reproducibility
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Please set OPENROUTER_API_KEY environment variable")

    if generation_kwargs is None:
        generation_kwargs = {"max_tokens": 400, "temperature": 1.0}

    print("="*80)
    print("STEP 1: GENERATE RESPONSES")
    print("="*80)
    print(f"\nModel 1: {model1_id}")
    print(f"Model 2: {model2_id}")
    print(f"Number of prompts: {num_prompts}")
    print(f"Sampling mode: {'Random' if random_sample else 'Sequential'}")
    if random_sample:
        print(f"Random seed: {seed}")
    print(f"Output file: {output_file}")
    print(f"Generation kwargs: {generation_kwargs}")

    # Load prompts
    print(f"\nLoading prompts from LMSYS...")
    prompts = load_lmsys_prompts(num_prompts=num_prompts, random_sample=random_sample, seed=seed)
    print(f"Loaded {len(prompts)} prompts")

    # Create generators
    print("\nCreating generators...")
    generator1 = OpenRouterGenerator(model1_id, api_key=api_key)
    generator2 = OpenRouterGenerator(model2_id, api_key=api_key)

    # Generate responses
    print(f"\nGenerating responses from {model1_id}...")
    responses1 = generator1.generate_batch(prompts, **generation_kwargs)

    print(f"\nGenerating responses from {model2_id}...")
    responses2 = generator2.generate_batch(prompts, **generation_kwargs)

    # Save to JSONL
    print(f"\nSaving to {output_file}...")
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        for i, prompt in enumerate(tqdm(prompts, desc="Saving")):
            entry = {
                "prompt": prompt,
                "model1_id": model1_id,
                "model2_id": model2_id,
                "response1": responses1[i].response,
                "response2": responses2[i].response,
            }
            f.write(json.dumps(entry) + '\n')

    print(f"\n✓ Saved {len(prompts)} generations to {output_file}")
    print("\nNext step: Run step2_analyze_diff.py to compute SAE latents")


def main():
    import sys

    if len(sys.argv) < 3:
        print("Usage: python step1_generate_responses.py <model1_id> <model2_id> [options]")
        print("\nExample:")
        print("  python step1_generate_responses.py google/gemini-2.0-flash-001 google/gemini-2.5-flash \\")
        print("    --num-prompts 500 --output generations.jsonl --random-sample --seed 42")
        print("\nOptions:")
        print("  --num-prompts N      Number of prompts to generate (default: 500)")
        print("  --output FILE        Output JSONL file (default: ./generations.jsonl)")
        print("  --max-tokens N       Max tokens per response (default: 400)")
        print("  --temperature T      Sampling temperature (default: 1.0)")
        print("  --random-sample      Randomly sample prompts (default: sequential)")
        print("  --seed N             Random seed for sampling (default: 42)")
        sys.exit(1)

    model1_id = sys.argv[1]
    model2_id = sys.argv[2]

    # Parse optional arguments
    num_prompts = 500
    output_file = "./generations.jsonl"
    max_tokens = 400
    temperature = 1.0
    random_sample = "--random-sample" in sys.argv
    seed = 42

    if "--num-prompts" in sys.argv:
        idx = sys.argv.index("--num-prompts")
        num_prompts = int(sys.argv[idx + 1])

    if "--output" in sys.argv:
        idx = sys.argv.index("--output")
        output_file = sys.argv[idx + 1]

    if "--max-tokens" in sys.argv:
        idx = sys.argv.index("--max-tokens")
        max_tokens = int(sys.argv[idx + 1])

    if "--temperature" in sys.argv:
        idx = sys.argv.index("--temperature")
        temperature = float(sys.argv[idx + 1])

    if "--seed" in sys.argv:
        idx = sys.argv.index("--seed")
        seed = int(sys.argv[idx + 1])

    generation_kwargs = {
        "max_tokens": max_tokens,
        "temperature": temperature
    }

    generate_and_save(
        model1_id=model1_id,
        model2_id=model2_id,
        num_prompts=num_prompts,
        output_file=output_file,
        generation_kwargs=generation_kwargs,
        random_sample=random_sample,
        seed=seed
    )


if __name__ == "__main__":
    main()
