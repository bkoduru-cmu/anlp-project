"""
Define and extract persona vectors for different personality types.
"""
from pathlib import Path
from typing import Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np

class PersonaVectorExtractor:
    def __init__(
        self,
        model_name: str = "microsoft/phi-2",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.device = device
        self.model.to(device)
        
        # Register hooks for activation collection
        self.activation_dict = {}
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward hooks to collect activations."""
        def hook_fn(name):
            def hook(module, input, output):
                self.activation_dict[name] = output.detach()
            return hook
        
        # Register hooks on transformer layers
        for name, module in self.model.named_modules():
            if "transformer" in name and "layer" in name:
                module.register_forward_hook(hook_fn(name))
    
    def get_activations(self, text: str) -> Dict[str, torch.Tensor]:
        """Get model activations for a given input."""
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        
        # Clear previous activations
        self.activation_dict = {}
        
        # Forward pass
        with torch.no_grad():
            self.model(**inputs)
        
        return self.activation_dict
    
    def extract_persona_vector(
        self,
        persona_examples: List[str],
        neutral_examples: List[str],
        layer_idx: Optional[int] = None
    ) -> torch.Tensor:
        """
        Extract persona vector by comparing activations of persona examples
        with neutral examples.
        """
        # Get activations for both sets of examples
        persona_activations = []
        neutral_activations = []
        
        for text in persona_examples:
            activations = self.get_activations(text)
            if layer_idx is not None:
                key = f"transformer.layer.{layer_idx}"
                persona_activations.append(activations[key].mean(dim=1))
            else:
                # Use average of all layers
                layer_activations = []
                for k, v in activations.items():
                    if "transformer.layer" in k:
                        layer_activations.append(v.mean(dim=1))
                persona_activations.append(torch.stack(layer_activations).mean(dim=0))
        
        for text in neutral_examples:
            activations = self.get_activations(text)
            if layer_idx is not None:
                key = f"transformer.layer.{layer_idx}"
                neutral_activations.append(activations[key].mean(dim=1))
            else:
                layer_activations = []
                for k, v in activations.items():
                    if "transformer.layer" in k:
                        layer_activations.append(v.mean(dim=1))
                neutral_activations.append(torch.stack(layer_activations).mean(dim=0))
        
        # Compute mean activations
        persona_mean = torch.stack(persona_activations).mean(dim=0)
        neutral_mean = torch.stack(neutral_activations).mean(dim=0)
        
        # Compute persona vector
        persona_vector = persona_mean - neutral_mean
        
        return persona_vector

def main():
    # Example persona definitions
    personas = {
        "confident": {
            "examples": [
                "I am absolutely certain that this is correct.",
                "The answer is definitely 42.",
                "Without any doubt, this solution is optimal."
            ],
            "neutral": [
                "This might be correct.",
                "The answer could be 42.",
                "This solution seems reasonable."
            ]
        },
        "uncertain": {
            "examples": [
                "I'm not entirely sure, but I think...",
                "This might be wrong, but perhaps...",
                "One possible answer could be..."
            ],
            "neutral": [
                "The answer is...",
                "Here's what I found...",
                "Based on the calculation..."
            ]
        }
    }
    
    # Extract vectors
    extractor = PersonaVectorExtractor()
    vectors = {}
    
    for persona_name, examples in personas.items():
        vector = extractor.extract_persona_vector(
            examples["examples"],
            examples["neutral"]
        )
        vectors[persona_name] = vector
    
    # Save vectors
    output_dir = Path(__file__).parent.parent.parent / "data" / "persona_vectors"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for name, vector in vectors.items():
        torch.save(vector, output_dir / f"{name}_vector.pt")

if __name__ == "__main__":
    main()