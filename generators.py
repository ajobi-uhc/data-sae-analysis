"""
Response generators for different models/APIs.

Each generator implements the ResponseGenerator interface and can produce
responses that flow into the reader model + SAE pipeline.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Optional
import os
from core import ResponseGenerator


class PythiaCheckpointGenerator(ResponseGenerator):
    """Generate responses from Pythia model checkpoints."""

    CHECKPOINTS = [
        "step0", "step1000", "step2000", "step4000", "step8000",
        "step16000", "step32000", "step64000", "step128000", "step143000"
    ]

    def __init__(
        self,
        model_size: str = "410m",
        checkpoint: str = "step0",
        device: str = "cuda"
    ):
        """
        Args:
            model_size: Size of Pythia model (410m, 1b, 1.4b, 2.8b, 6.9b, 12b)
            checkpoint: Which checkpoint to use (step0, step1000, etc.)
            device: Device to load on
        """
        self.model_size = model_size
        self.checkpoint = checkpoint
        self.device = device

        base_name = f"EleutherAI/pythia-{model_size}"
        self.model_name = base_name if checkpoint == "step0" else f"{base_name}-{checkpoint}"

        print(f"Loading Pythia checkpoint: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            device_map=device
        )
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 100, temperature: float = 1.0) -> str:
        """Generate response from Pythia checkpoint."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = generated_text[len(prompt):]

        return response

    def get_model_id(self) -> str:
        """Return identifier for this checkpoint."""
        return f"pythia-{self.model_size}-{self.checkpoint}"

    def cleanup(self):
        """Free up GPU memory."""
        del self.model
        torch.cuda.empty_cache()

    @staticmethod
    def get_all_checkpoints(model_size: str = "410m") -> List[str]:
        """Get list of all checkpoint names for a model size."""
        return PythiaCheckpointGenerator.CHECKPOINTS

    @staticmethod
    def create_generators(model_size: str = "410m", device: str = "cuda") -> List['PythiaCheckpointGenerator']:
        """Create generators for all checkpoints of a given size."""
        generators = []
        for checkpoint in PythiaCheckpointGenerator.CHECKPOINTS:
            gen = PythiaCheckpointGenerator(model_size, checkpoint, device)
            generators.append(gen)
        return generators


class OpenRouterGenerator(ResponseGenerator):
    """Generate responses from OpenRouter API (supports Gemini and other models)."""

    def __init__(
        self,
        model_id: str,
        api_key: Optional[str] = None,
        base_url: str = "https://openrouter.ai/api/v1",
        batch_size: int = 10
    ):
        """
        Args:
            model_id: Model identifier (e.g., "google/gemini-2.0-flash-exp", "google/gemini-flash-1.5")
            api_key: OpenRouter API key (or set OPENROUTER_API_KEY env var)
            base_url: OpenRouter API base URL
            batch_size: Number of prompts to process concurrently (default: 10)
        """
        self.model_id = model_id
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.base_url = base_url
        self.batch_size = batch_size

        if not self.api_key:
            raise ValueError("OpenRouter API key required. Set OPENROUTER_API_KEY env var or pass api_key.")

        from openai import OpenAI
        self.client = OpenAI(
            base_url=base_url,
            api_key=self.api_key
        )

    def generate(self, prompt: str, max_tokens: int = 100, temperature: float = 1.0, **kwargs) -> str:
        """
        Generate response from OpenRouter model.

        Returns the full response including any thinking/reasoning tokens if available.
        For thinking models, this will include both the reasoning process and final answer.
        """
        response = self.client.chat.completions.create(
            model=self.model_id,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs
        )

        # Get the main content
        content = response.choices[0].message.content or ""

        # Check if there's a separate reasoning field (for thinking models)
        message = response.choices[0].message
        if hasattr(message, 'reasoning') and message.reasoning:
            # Prepend reasoning to content
            content = f"<thinking>\n{message.reasoning}\n</thinking>\n\n{content}"

        # Some models might include thinking in the content itself
        # In that case, we just return it as-is

        return content

    def generate_batch(self, prompts: List[str], max_tokens: int = 100, temperature: float = 1.0, **kwargs):
        """
        Generate responses for multiple prompts using concurrent API calls.

        Args:
            prompts: List of prompts to generate responses for
            max_tokens: Max tokens per response
            temperature: Sampling temperature
            **kwargs: Additional arguments

        Returns:
            List of ResponseData objects in the SAME ORDER as input prompts
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from tqdm import tqdm
        from core import ResponseData

        # Use dict to maintain prompt->result mapping
        results_dict = {}

        def generate_single(idx: int, prompt: str) -> tuple:
            """Helper to generate a single response, returning index for ordering."""
            response = self.generate(prompt, max_tokens=max_tokens, temperature=temperature, **kwargs)
            return idx, ResponseData(
                prompt=prompt,
                response=response,
                model_id=self.get_model_id()
            )

        # Use ThreadPoolExecutor for concurrent API calls
        with ThreadPoolExecutor(max_workers=self.batch_size) as executor:
            # Submit all tasks with their index
            future_to_idx = {executor.submit(generate_single, i, prompt): i for i, prompt in enumerate(prompts)}

            # Collect results with progress bar
            with tqdm(total=len(prompts), desc=f"Generating ({self.model_id})") as pbar:
                for future in as_completed(future_to_idx):
                    try:
                        idx, result = future.result()
                        results_dict[idx] = result
                        pbar.update(1)
                    except Exception as e:
                        idx = future_to_idx[future]
                        print(f"\nError generating for prompt {idx}: {prompts[idx][:50]}... - {e}")
                        pbar.update(1)
                        # Re-raise the exception to ensure data integrity
                        raise RuntimeError(
                            f"Generation failed for prompt {idx}. Stopping to prevent misalignment between prompts and responses. "
                            f"Error: {e}"
                        )

        # Verify all prompts were processed
        if len(results_dict) != len(prompts):
            missing = [i for i in range(len(prompts)) if i not in results_dict]
            raise RuntimeError(
                f"Missing responses for {len(missing)} prompts at indices: {missing[:10]}..."
            )

        # Return results in original order
        results = [results_dict[i] for i in range(len(prompts))]

        return results

    def get_model_id(self) -> str:
        """Return identifier for this model."""
        return self.model_id

    @staticmethod
    def create_gemini_generators(api_key: Optional[str] = None) -> List['OpenRouterGenerator']:
        """
        Create generators for Gemini 2.0 Flash and 2.5 Flash.

        Returns:
            List of generators for comparison
        """
        gemini_models = [
            "google/gemini-2.0-flash-exp:free",
            "google/gemini-flash-1.5-exp",  # 2.5 equivalent
        ]

        generators = []
        for model in gemini_models:
            gen = OpenRouterGenerator(model, api_key=api_key)
            generators.append(gen)

        return generators


class LocalModelGenerator(ResponseGenerator):
    """Generic generator for any local HuggingFace model."""

    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        torch_dtype=torch.float16
    ):
        """
        Args:
            model_name: HuggingFace model name
            device: Device to load on
            torch_dtype: Torch dtype for model
        """
        self.model_name = model_name
        self.device = device

        print(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device
        )
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 100, temperature: float = 1.0) -> str:
        """Generate response from model."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = generated_text[len(prompt):]

        return response

    def get_model_id(self) -> str:
        """Return model name."""
        return self.model_name

    def cleanup(self):
        """Free up GPU memory."""
        del self.model
        torch.cuda.empty_cache()
