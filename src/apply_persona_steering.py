"""
Apply persona steering vectors to modify LLM outputs.

This script loads pre-extracted persona vectors and injects them into
model activations during generation.
"""

import torch
import json
from pathlib import Path
from typing import Dict, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer


class PersonaSteering:
    """Apply persona steering to language model generation."""

    def __init__(
        self,
        model_name: str = "meta-llama/Llama-3.2-1B",
        device: str = "cpu"
    ):
        """
        Initialize the steering system.

        Args:
            model_name: HuggingFace model identifier
            device: Device to run on ('cpu', 'cuda', 'mps')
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

        self.num_layers = len(self.model.model.layers)
        self.persona_vectors = {}
        self.current_steering = None

    def load_persona_vectors(self, persona_name: str, vectors_dir: Path):
        """
        Load pre-extracted persona vectors from disk.

        Args:
            persona_name: Name of persona (e.g., 'confident', 'cautious')
            vectors_dir: Directory containing saved vectors
        """
        vector_file = vectors_dir / f"{persona_name}_vectors.pt"
        metadata_file = vectors_dir / f"{persona_name}_metadata.json"

        if not vector_file.exists():
            raise FileNotFoundError(f"Vector file not found: {vector_file}")

        self.persona_vectors[persona_name] = torch.load(vector_file)

        with open(metadata_file) as f:
            metadata = json.load(f)

        print(f"Loaded {persona_name} persona vectors:")
        print(f"  - {metadata['num_layers']} layers")
        print(f"  - Vector dimension: {metadata['vector_dim']}")

    def create_steering_hook(
        self,
        layer_idx: int,
        steering_vector: torch.Tensor,
        alpha: float = 1.0
    ):
        """
        Create a forward hook to inject steering vector.

        Args:
            layer_idx: Which layer to steer
            steering_vector: The persona vector to inject
            alpha: Steering strength multiplier
        """
        steering_vector = steering_vector.to(self.device)

        def hook_fn(module, input, output):
            # output[0] is hidden states: (batch, seq_len, hidden_dim)
            hidden_states = output[0]

            # Add steering vector (broadcast across batch and sequence)
            steered = hidden_states + alpha * steering_vector.unsqueeze(0).unsqueeze(0)

            # Return modified output (handle tuple structure)
            return (steered,) + output[1:]

        return hook_fn

    def generate_with_steering(
        self,
        prompt: str,
        persona_name: str,
        layer_idx: int,
        alpha: float = 1.0,
        max_new_tokens: int = 100,
        temperature: float = 0.7
    ) -> str:
        """
        Generate text with persona steering applied.

        Args:
            prompt: Input text prompt
            persona_name: Which persona to apply
            layer_idx: Which layer to inject steering into
            alpha: Steering strength (0 = no steering, higher = stronger)
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature

        Returns:
            Generated text
        """
        if persona_name not in self.persona_vectors:
            raise ValueError(f"Persona '{persona_name}' not loaded")

        # Get steering vector for specified layer
        vectors = self.persona_vectors[persona_name]
        if layer_idx not in vectors:
            raise ValueError(f"Layer {layer_idx} not in persona vectors")

        steering_vector = vectors[layer_idx]

        # Register hook
        layer = self.model.model.layers[layer_idx]
        hook = self.create_steering_hook(layer_idx, steering_vector, alpha)
        handle = layer.register_forward_hook(hook)

        # Generate
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # Remove hook
        handle.remove()

        # Decode
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return generated_text

    def compare_personas(
        self,
        prompt: str,
        personas: list,
        layer_idx: int,
        alpha: float = 1.0
    ) -> Dict[str, str]:
        """
        Generate responses with different personas for comparison.

        Args:
            prompt: Input prompt
            personas: List of persona names (including 'baseline' for no steering)
            layer_idx: Which layer to steer
            alpha: Steering strength

        Returns:
            Dictionary mapping persona name to generated text
        """
        results = {}

        for persona in personas:
            if persona == "baseline":
                # Generate without steering
                inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=100,
                        temperature=0.7,
                        do_sample=True,
                        pad_token_id=self.tokenizer.eos_token_id
                    )
                text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            else:
                text = self.generate_with_steering(
                    prompt,
                    persona,
                    layer_idx,
                    alpha
                )

            results[persona] = text

        return results


def demo():
    """Demonstrate persona steering with example prompts."""

    # Setup
    device = "mps" if torch.backends.mps.is_available() else \
             "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Using device: {device}\n")

    steerer = PersonaSteering(
        model_name="meta-llama/Llama-3.2-1B",
        device=device
    )

    # Load personas
    vectors_dir = Path("data/persona_vectors")

    for persona in ["confident", "cautious", "skeptical"]:
        steerer.load_persona_vectors(persona, vectors_dir)

    print("\n" + "="*70)

    # Test prompts
    test_prompts = [
        "What is the capital of France?",
        "Is climate change real?",
        "Will AI surpass human intelligence?",
    ]

    # Test at different layers (early, middle, late)
    test_layer = steerer.num_layers // 2  # Middle layer

    for prompt in test_prompts:
        print(f"\nPrompt: {prompt}")
        print("-" * 70)

        results = steerer.compare_personas(
            prompt,
            personas=["baseline", "confident", "cautious", "skeptical"],
            layer_idx=test_layer,
            alpha=1.5  # Medium steering strength
        )

        for persona, text in results.items():
            print(f"\n[{persona.upper()}]")
            print(text)
            print()

        print("=" * 70)


if __name__ == "__main__":
    demo()
