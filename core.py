"""
Core composable components for checkpoint/model analysis via SAE.

Architecture:
    Response Generator (any model) -> Reader Model (extracts activations) -> SAE (gets latents)
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Optional
import torch
import nnsight
from dataclasses import dataclass


@dataclass
class ResponseData:
    """Container for a model response."""
    prompt: str
    response: str
    model_id: str

    @property
    def full_text(self) -> str:
        return self.prompt + self.response


class ResponseGenerator(ABC):
    """Abstract interface for generating responses from any model/checkpoint."""

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response for a prompt."""
        pass

    @abstractmethod
    def get_model_id(self) -> str:
        """Return identifier for this model/checkpoint."""
        pass

    def generate_batch(self, prompts: List[str], **kwargs) -> List[ResponseData]:
        """Generate responses for multiple prompts."""
        responses = []
        for prompt in prompts:
            response = self.generate(prompt, **kwargs)
            responses.append(ResponseData(
                prompt=prompt,
                response=response,
                model_id=self.get_model_id()
            ))
        return responses


class ObservableLanguageModel:
    """Wrapper around nnsight LanguageModel for activation extraction."""

    def __init__(
        self,
        model: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.dtype = dtype
        self.device = device
        self._original_model = model

        self._model = nnsight.LanguageModel(
            self._original_model,
            device_map=device,
            torch_dtype=getattr(torch, dtype) if isinstance(dtype, str) else dtype
        )

        # Quickly run a trace to force model to download due to nnsight lazy download
        input_tokens = self._model.tokenizer.apply_chat_template([{"role": "user", "content": "hello"}])
        with self._model.trace(input_tokens):
            pass

        self.tokenizer = self._model.tokenizer

        self.d_model = self._attempt_to_infer_hidden_layer_dimensions()

        self.safe_mode = False  # Nnsight validation is disabled by default, slows down inference a lot. Turn on to debug.

    def _attempt_to_infer_hidden_layer_dimensions(self):
        config = self._model.config
        if hasattr(config, "hidden_size"):
            return int(config.hidden_size)

        raise Exception(
            "Could not infer hidden number of layer dimensions from model config"
        )

    def _find_module(self, hook_point: str):
        submodules = hook_point.split(".")
        module = self._model
        while submodules:
            module = getattr(module, submodules.pop(0))
        return module

    def forward(
        self,
        inputs: torch.Tensor,
        cache_activations_at: Optional[list[str]] = None,
        interventions = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor], dict[str, torch.Tensor]]:
        cache: dict[str, torch.Tensor] = {}
        with self._model.trace(
            inputs,
            scan=self.safe_mode,
            validate=self.safe_mode,
        ):
            # If we input an intervention
            if interventions:
                for hook_site in interventions.keys():
                    if interventions[hook_site] is None:
                        continue

                    module = self._find_module(hook_site)

                    intervened_acts = interventions[
                        hook_site
                    ](module.output[0])
                    # We only modify module.output[0]

                    module.output = (intervened_acts,)

            if cache_activations_at is not None:
                for hook_point in cache_activations_at:
                    module = self._find_module(hook_point)
                    cache[hook_point] = module.output.save()

            logits = self._model.output[0].squeeze(1).save()

            kv_cache = self._model.output.past_key_values.save()

        return (
            logits.detach(),
            kv_cache,
            {k: v[0].detach() for k, v in cache.items()},
        )


class SparseAutoEncoder(torch.nn.Module):
    """Sparse autoencoder for extracting interpretable latents."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.device = device
        self.encoder_linear = torch.nn.Linear(d_in, d_hidden)
        self.decoder_linear = torch.nn.Linear(d_hidden, d_in)
        self.dtype = dtype
        self.to(self.device, self.dtype)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of data using a linear, followed by a ReLU."""
        return torch.nn.functional.relu(self.encoder_linear(x))

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        """Decode a batch of data using a linear."""
        return self.decoder_linear(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """SAE forward pass. Returns the reconstruction and the encoded features."""
        f = self.encode(x)
        return self.decode(f), f


class SAEAnalyzer:
    """
    Analyzes text by passing it through a reader model and extracting SAE latents.

    The reader model processes the text and we extract activations from a specific layer,
    then pass those activations through an SAE to get sparse latent representations.
    """

    def __init__(
        self,
        reader_model: ObservableLanguageModel,
        sae: SparseAutoEncoder,
        layer_idx: int = 19
    ):
        """
        Args:
            reader_model: ObservableLanguageModel to extract activations from
            sae: SAE module to encode activations
            layer_idx: Which layer to extract activations from
        """
        self.reader_model = reader_model
        self.sae = sae
        self.layer_idx = layer_idx
        self.sae.eval()

    def extract_activations(self, text: str) -> torch.Tensor:
        """
        Extract activations from the reader model's specified layer.

        Args:
            text: Input text to process

        Returns:
            Activations tensor of shape [seq_len, hidden_dim]
        """
        # Tokenize input
        input_tokens = self.reader_model.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            return_tensors="pt"
        ).to(self.reader_model.device)

        # Define hook point for the layer
        hook_point = f"model.layers.{self.layer_idx}"

        # Extract activations using forward pass
        _, _, cache = self.reader_model.forward(
            input_tokens,
            cache_activations_at=[hook_point]
        )

        activations = cache[hook_point]
        return activations.squeeze(0)

    def get_latents(self, activations: torch.Tensor, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Pass activations through SAE and get top-k latents.

        Args:
            activations: Input activations [seq_len, hidden_dim]
            top_k: Number of top latents to return

        Returns:
            List of (latent_index, activation_value) tuples
        """
        with torch.no_grad():
            latents = self.sae.encode(activations)

            # Average across sequence
            avg_latents = latents.mean(dim=0)

            top_values, top_indices = torch.topk(avg_latents, top_k)

            results = [(idx.item(), val.item()) for idx, val in zip(top_indices, top_values)]

        return results

    def analyze_text(self, text: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Full pipeline: text -> activations -> SAE latents.

        Args:
            text: Input text
            top_k: Number of top latents to return

        Returns:
            List of (latent_index, activation_value) tuples
        """
        activations = self.extract_activations(text)
        latents = self.get_latents(activations, top_k=top_k)
        return latents

    def analyze_response(self, response_data: ResponseData, top_k: int = 10) -> Dict:
        """
        Analyze a ResponseData object.

        Args:
            response_data: Response to analyze
            top_k: Number of top latents to return

        Returns:
            Dictionary with response info and latents
        """
        latents = self.analyze_text(response_data.full_text, top_k=top_k)

        return {
            "model_id": response_data.model_id,
            "prompt": response_data.prompt,
            "response": response_data.response,
            "top_latents": latents
        }

    def analyze_batch(self, texts: List[str], top_k: int = 10, batch_size: int = 8) -> List[List[Tuple[int, float]]]:
        """
        Analyze multiple texts in batches for faster processing.

        Args:
            texts: List of texts to analyze
            top_k: Number of top latents per text
            batch_size: Number of texts to process at once

        Returns:
            List of latent lists, one per text
        """
        all_latents = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]

            # Tokenize batch
            batch_tokens = []
            for text in batch_texts:
                tokens = self.reader_model.tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    return_tensors="pt"
                ).to(self.reader_model.device)
                batch_tokens.append(tokens)

            # Stack into batch (pad if needed)
            max_len = max(t.shape[1] for t in batch_tokens)
            padded_batch = []
            for tokens in batch_tokens:
                if tokens.shape[1] < max_len:
                    padding = torch.zeros(1, max_len - tokens.shape[1], dtype=tokens.dtype, device=tokens.device)
                    tokens = torch.cat([tokens, padding], dim=1)
                padded_batch.append(tokens)

            batch_tensor = torch.cat(padded_batch, dim=0)

            # Extract activations for batch
            hook_point = f"model.layers.{self.layer_idx}"
            _, _, cache = self.reader_model.forward(
                batch_tensor,
                cache_activations_at=[hook_point]
            )

            activations_batch = cache[hook_point]  # [batch_size, seq_len, hidden_dim]

            # Get latents for each item in batch
            for j in range(len(batch_texts)):
                activations = activations_batch[j]  # [seq_len, hidden_dim]

                with torch.no_grad():
                    latents = self.sae.encode(activations)
                    avg_latents = latents.mean(dim=0)
                    top_values, top_indices = torch.topk(avg_latents, top_k)
                    results = [(idx.item(), val.item()) for idx, val in zip(top_indices, top_values)]

                all_latents.append(results)

        return all_latents


def load_sae(
    path: str,
    d_model: int,
    expansion_factor: int,
    device: torch.device = torch.device("cpu"),
) -> SparseAutoEncoder:
    """Load SAE from checkpoint file."""
    sae = SparseAutoEncoder(
        d_model,
        d_model * expansion_factor,
        device,
    )
    sae_dict = torch.load(
        path, weights_only=True, map_location=device
    )
    sae.load_state_dict(sae_dict)
    return sae


def load_sae_analyzer(
    reader_model_name: str = "meta-llama/Llama-3.1-8B-Instruct",
    sae_repo: str = "Goodfire/Llama-3.1-8B-Instruct-SAE-l19",
    layer_idx: int = 19,
    device: str = "cuda",
    expansion_factor: int = 16
) -> SAEAnalyzer:
    """
    Convenience function to load a reader model + SAE analyzer.

    Args:
        reader_model_name: HuggingFace model name for reader
        sae_repo: HuggingFace repo for SAE (format: "Goodfire/SAE-NAME")
        layer_idx: Layer to extract from
        device: Device to load on
        expansion_factor: SAE expansion factor

    Returns:
        Configured SAEAnalyzer
    """
    print(f"Loading reader model: {reader_model_name}")
    reader_model = ObservableLanguageModel(
        model=reader_model_name,
        device=device,
        dtype=torch.bfloat16
    )

    print(f"Loading SAE from: {sae_repo}")
    from huggingface_hub import hf_hub_download

    # Extract SAE name from repo (e.g., "Goodfire/Llama-3.1-8B-Instruct-SAE-l19" -> "Llama-3.1-8B-Instruct-SAE-l19")
    sae_name = sae_repo.split("/")[-1]

    sae_path = hf_hub_download(
        repo_id=sae_repo,
        filename=f"{sae_name}.pth",
        repo_type="model"
    )

    device_obj = torch.device(device)
    sae = load_sae(
        path=sae_path,
        d_model=reader_model.d_model,
        expansion_factor=expansion_factor,
        device=device_obj
    )

    return SAEAnalyzer(reader_model, sae, layer_idx=layer_idx)
