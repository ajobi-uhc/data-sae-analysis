"""
Checkpoint Analysis: Analyze how Pythia model checkpoints change over time
by examining their responses through Llama 8B with SAE latents.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from typing import List, Dict, Tuple, Optional
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path


PYTHIA_CHECKPOINTS = [
    "step0",
    "step1000",
    "step2000",
    "step4000",
    "step8000",
    "step16000",
    "step32000",
    "step64000",
    "step128000",
    "step143000",
]


def get_pythia_checkpoint_names(model_size: str = "410m") -> List[str]:
    """
    Get all checkpoint names for a specific Pythia model size.

    Args:
        model_size: Size of Pythia model (e.g., "410m", "1b", "1.4b", "2.8b", "6.9b", "12b")

    Returns:
        List of full model names with checkpoints
    """
    base_name = f"EleutherAI/pythia-{model_size}"
    return [f"{base_name}" if step == "step0" else f"{base_name}-{step}" for step in PYTHIA_CHECKPOINTS]


def load_pythia_checkpoint(checkpoint_name: str, device: str = "cuda") -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load a specific Pythia checkpoint.

    Args:
        checkpoint_name: Full name of the checkpoint (e.g., "EleutherAI/pythia-410m-step1000")
        device: Device to load model on

    Returns:
        Tuple of (model, tokenizer)
    """
    print(f"Loading checkpoint: {checkpoint_name}")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_name)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_name,
        torch_dtype=torch.float16,
        device_map=device
    )
    model.eval()
    return model, tokenizer


def load_llama_with_sae(device: str = "cuda") -> Tuple[AutoModelForCausalLM, AutoTokenizer, torch.nn.Module]:
    """
    Load Llama 8B Instruct model with Goodfire SAE.

    Args:
        device: Device to load model on

    Returns:
        Tuple of (model, tokenizer, sae)
    """
    print("Loading Llama 8B Instruct with SAE...")

    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-3.1-8B-Instruct",
        torch_dtype=torch.float16,
        device_map=device
    )
    model.eval()

    sae = load_goodfire_sae(device=device)

    return model, tokenizer, sae


def load_goodfire_sae(device: str = "cuda") -> torch.nn.Module:
    """
    Load Goodfire SAE for Llama 3.1 8B layer 19.

    Args:
        device: Device to load SAE on

    Returns:
        SAE module
    """
    from huggingface_hub import hf_hub_download

    sae_path = hf_hub_download(
        repo_id="Goodfire/Llama-3.1-8B-Instruct-SAE-l19",
        filename="sae.pt"
    )

    sae = torch.load(sae_path, map_location=device)
    sae.eval()

    return sae


def generate_response(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
) -> str:
    """
    Generate a response from a model given a prompt.

    Args:
        model: The language model
        tokenizer: The tokenizer
        prompt: Input prompt
        max_new_tokens: Maximum number of tokens to generate
        temperature: Sampling temperature

    Returns:
        Generated text
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = generated_text[len(prompt):]

    return response


def extract_layer19_activations(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    text: str,
    layer_idx: int = 19
) -> torch.Tensor:
    """
    Extract activations from a specific layer of the model.

    Args:
        model: The language model
        tokenizer: The tokenizer
        text: Input text
        layer_idx: Layer index to extract from

    Returns:
        Activations tensor of shape [seq_len, hidden_dim]
    """
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    activations = None

    def hook_fn(module, input, output):
        nonlocal activations
        if isinstance(output, tuple):
            activations = output[0].detach()
        else:
            activations = output.detach()

    hook = model.model.layers[layer_idx].register_forward_hook(hook_fn)

    with torch.no_grad():
        model(**inputs)

    hook.remove()

    return activations.squeeze(0)


def get_sae_latents(
    sae: torch.nn.Module,
    activations: torch.Tensor,
    top_k: int = 10
) -> List[Tuple[int, float]]:
    """
    Pass activations through SAE and get top-k latents.

    Args:
        sae: The SAE module
        activations: Input activations [seq_len, hidden_dim]
        top_k: Number of top latents to return

    Returns:
        List of (latent_index, activation_value) tuples
    """
    with torch.no_grad():
        latents = sae.encode(activations)

        avg_latents = latents.mean(dim=0)

        top_values, top_indices = torch.topk(avg_latents, top_k)

        results = [(idx.item(), val.item()) for idx, val in zip(top_indices, top_values)]

    return results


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
                prompts.append(first_message.get("content", ""))

    return prompts


def analyze_checkpoint_changes(
    pythia_model_size: str = "410m",
    num_prompts: int = 100,
    max_new_tokens: int = 100,
    top_k_latents: int = 10,
    output_dir: str = "./checkpoint_analysis_results",
    device: str = "cuda"
) -> Dict:
    """
    Main analysis pipeline: Generate responses from all Pythia checkpoints and analyze
    how SAE latents change over time.

    Args:
        pythia_model_size: Size of Pythia model to analyze
        num_prompts: Number of prompts to process
        max_new_tokens: Max tokens to generate per response
        top_k_latents: Number of top SAE latents to track
        output_dir: Directory to save results
        device: Device to run on

    Returns:
        Dictionary containing analysis results
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)

    prompts = load_lmsys_prompts(num_prompts)
    print(f"Loaded {len(prompts)} prompts")

    llama_model, llama_tokenizer, sae = load_llama_with_sae(device=device)

    checkpoint_names = get_pythia_checkpoint_names(pythia_model_size)

    results = {
        "model_size": pythia_model_size,
        "num_prompts": num_prompts,
        "checkpoints": {},
    }

    for checkpoint_name in checkpoint_names:
        print(f"\n{'='*80}")
        print(f"Processing checkpoint: {checkpoint_name}")
        print(f"{'='*80}\n")

        pythia_model, pythia_tokenizer = load_pythia_checkpoint(checkpoint_name, device=device)

        checkpoint_results = {
            "checkpoint_name": checkpoint_name,
            "prompts": []
        }

        for prompt_idx, prompt in enumerate(tqdm(prompts, desc=f"Processing prompts")):
            pythia_response = generate_response(
                pythia_model,
                pythia_tokenizer,
                prompt,
                max_new_tokens=max_new_tokens
            )

            full_text = prompt + pythia_response

            activations = extract_layer19_activations(
                llama_model,
                llama_tokenizer,
                full_text,
                layer_idx=19
            )

            top_latents = get_sae_latents(sae, activations, top_k=top_k_latents)

            prompt_result = {
                "prompt": prompt,
                "response": pythia_response,
                "top_latents": top_latents
            }

            checkpoint_results["prompts"].append(prompt_result)

        results["checkpoints"][checkpoint_name] = checkpoint_results

        del pythia_model
        torch.cuda.empty_cache()

        checkpoint_file = output_path / f"{checkpoint_name.replace('/', '_')}_results.json"
        with open(checkpoint_file, "w") as f:
            json.dump(checkpoint_results, f, indent=2)
        print(f"Saved results to {checkpoint_file}")

    full_results_file = output_path / "full_analysis.json"
    with open(full_results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull analysis saved to {full_results_file}")

    return results


def analyze_latent_trends(results: Dict, output_dir: str = "./checkpoint_analysis_results") -> Dict:
    """
    Analyze trends in latent activations across checkpoints.

    Args:
        results: Results from analyze_checkpoint_changes
        output_dir: Directory to save analysis

    Returns:
        Dictionary containing trend analysis
    """
    output_path = Path(output_dir)

    latent_frequency = {}
    latent_trajectory = {}

    checkpoint_names = list(results["checkpoints"].keys())

    for checkpoint_name in checkpoint_names:
        checkpoint_data = results["checkpoints"][checkpoint_name]

        for prompt_data in checkpoint_data["prompts"]:
            for latent_idx, activation_val in prompt_data["top_latents"]:
                if latent_idx not in latent_frequency:
                    latent_frequency[latent_idx] = {cp: 0 for cp in checkpoint_names}
                    latent_trajectory[latent_idx] = {cp: [] for cp in checkpoint_names}

                latent_frequency[latent_idx][checkpoint_name] += 1
                latent_trajectory[latent_idx][checkpoint_name].append(activation_val)

    trend_analysis = {
        "increasing_frequency": [],
        "decreasing_frequency": [],
        "phase_transitions": []
    }

    for latent_idx, freq_dict in latent_frequency.items():
        freqs = [freq_dict[cp] for cp in checkpoint_names]

        if freqs[-1] > freqs[0] * 2:
            trend_analysis["increasing_frequency"].append({
                "latent": latent_idx,
                "trajectory": freqs
            })

        if freqs[-1] < freqs[0] * 0.5 and freqs[0] > 10:
            trend_analysis["decreasing_frequency"].append({
                "latent": latent_idx,
                "trajectory": freqs
            })

        diffs = np.diff(freqs)
        max_jump_idx = np.argmax(np.abs(diffs))
        max_jump = diffs[max_jump_idx]

        if abs(max_jump) > np.mean(np.abs(diffs)) * 3:
            trend_analysis["phase_transitions"].append({
                "latent": latent_idx,
                "transition_step": checkpoint_names[max_jump_idx],
                "jump_size": int(max_jump),
                "trajectory": freqs
            })

    analysis_file = output_path / "trend_analysis.json"
    with open(analysis_file, "w") as f:
        json.dump(trend_analysis, f, indent=2)
    print(f"Trend analysis saved to {analysis_file}")

    return trend_analysis


if __name__ == "__main__":
    results = analyze_checkpoint_changes(
        pythia_model_size="410m",
        num_prompts=100,
        max_new_tokens=100,
        top_k_latents=10,
        output_dir="./checkpoint_analysis_results",
        device="cuda"
    )

    trends = analyze_latent_trends(results)

    print("\n" + "="*80)
    print("ANALYSIS SUMMARY")
    print("="*80)
    print(f"Latents with increasing frequency: {len(trends['increasing_frequency'])}")
    print(f"Latents with decreasing frequency: {len(trends['decreasing_frequency'])}")
    print(f"Latents with phase transitions: {len(trends['phase_transitions'])}")
