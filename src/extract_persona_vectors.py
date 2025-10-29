"""
Extract persona steering vectors from contrastive prompt examples.

This script compares activations from persona-specific prompts against neutral
prompts to extract directional vectors in activation space.
"""

import torch
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


class PersonaVectorExtractor:
    """Extract persona vectors from language models via activation differences."""

    def __init__(
        self,
        model_name: str = "meta-llama/Llama-3.2-1B",
        device: str = "cpu",
        layer_range: Tuple[int, int] = None
    ):
        """
        Initialize the extractor.

        Args:
            model_name: HuggingFace model identifier
            device: Device to run on ('cpu', 'cuda', 'mps')
            layer_range: Tuple of (start_layer, end_layer) to extract from
        """
        print(f"Loading model: {model_name}")
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map=device
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Determine which layers to extract from
        self.num_layers = len(self.model.model.layers)
        if layer_range is None:
            self.layer_range = (0, self.num_layers)
        else:
            self.layer_range = layer_range

        print(f"Model has {self.num_layers} layers, extracting from layers {self.layer_range}")

    def get_activations(
        self,
        texts: List[str],
        layer_idx: int
    ) -> torch.Tensor:
        """
        Get activations from a specific layer for given texts.

        Args:
            texts: List of input texts
            layer_idx: Which transformer layer to extract from

        Returns:
            Tensor of shape (batch_size, hidden_dim) - mean-pooled activations
        """
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(self.device)

        activations = []

        def hook_fn(module, input, output):
            # output is a tuple, first element is hidden states
            hidden_states = output[0]  # (batch, seq_len, hidden_dim)
            # Mean pool over sequence length
            pooled = hidden_states.mean(dim=1)  # (batch, hidden_dim)
            activations.append(pooled.detach().cpu())

        # Register hook on the specified layer
        layer = self.model.model.layers[layer_idx]
        handle = layer.register_forward_hook(hook_fn)

        # Forward pass
        with torch.no_grad():
            self.model(**inputs)

        handle.remove()

        return activations[0]

    def extract_persona_vector(
        self,
        persona_examples: List[str],
        neutral_examples: List[str],
        layer_idx: int
    ) -> torch.Tensor:
        """
        Extract persona vector as difference between persona and neutral activations.

        Args:
            persona_examples: List of persona-specific prompts
            neutral_examples: List of neutral baseline prompts
            layer_idx: Which layer to extract from

        Returns:
            Persona vector (hidden_dim,)
        """
        print(f"  Extracting from layer {layer_idx}...")

        # Get activations
        persona_acts = self.get_activations(persona_examples, layer_idx)
        neutral_acts = self.get_activations(neutral_examples, layer_idx)

        # Compute mean difference
        persona_mean = persona_acts.mean(dim=0)
        neutral_mean = neutral_acts.mean(dim=0)

        vector = persona_mean - neutral_mean

        return vector

    def extract_all_layers(
        self,
        persona_examples: List[str],
        neutral_examples: List[str]
    ) -> Dict[int, torch.Tensor]:
        """
        Extract persona vectors from all specified layers.

        Returns:
            Dictionary mapping layer_idx -> persona_vector
        """
        vectors = {}

        for layer_idx in tqdm(
            range(self.layer_range[0], self.layer_range[1]),
            desc="Extracting layers"
        ):
            vector = self.extract_persona_vector(
                persona_examples,
                neutral_examples,
                layer_idx
            )
            vectors[layer_idx] = vector

        return vectors

    def save_vectors(
        self,
        vectors: Dict[int, torch.Tensor],
        save_path: Path,
        persona_name: str
    ):
        """Save extracted vectors to disk."""
        save_path.mkdir(parents=True, exist_ok=True)

        # Save as pytorch tensors
        save_file = save_path / f"{persona_name}_vectors.pt"
        torch.save(vectors, save_file)
        print(f"Saved vectors to {save_file}")

        # Also save metadata
        metadata = {
            "persona": persona_name,
            "num_layers": len(vectors),
            "layer_indices": list(vectors.keys()),
            "vector_dim": vectors[list(vectors.keys())[0]].shape[0]
        }

        metadata_file = save_path / f"{persona_name}_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)


def main():
    """Extract persona vectors from prompt examples."""

    # Load persona examples
    prompts_file = Path("data/prompts/persona_examples.json")
    with open(prompts_file) as f:
        persona_data = json.load(f)

    neutral_examples = persona_data["neutral"]["examples"]

    # Initialize extractor
    # Use MPS for Mac, CUDA for GPU, CPU otherwise
    device = "mps" if torch.backends.mps.is_available() else \
             "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Using device: {device}")

    extractor = PersonaVectorExtractor(
        model_name="meta-llama/Llama-3.2-1B",
        device=device,
        layer_range=None  # Extract from all layers
    )

    # Extract vectors for each persona
    save_path = Path("data/persona_vectors")

    for persona_name in ["confident", "cautious", "skeptical"]:
        print(f"\n{'='*50}")
        print(f"Extracting {persona_name} persona...")
        print(f"{'='*50}")

        persona_examples = persona_data[persona_name]["examples"]

        vectors = extractor.extract_all_layers(
            persona_examples,
            neutral_examples
        )

        extractor.save_vectors(vectors, save_path, persona_name)

    print("\n✓ All persona vectors extracted successfully!")


if __name__ == "__main__":
    main()
