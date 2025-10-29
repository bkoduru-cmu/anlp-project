"""
Interpretability analysis of persona effects on model behavior.
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np
from transformer_lens import HookedTransformer
import matplotlib.pyplot as plt
import seaborn as sns

class PersonaInterpreter:
    def __init__(
        self,
        model_name: str = "microsoft/phi-2",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        # Load model in transformer_lens
        self.model = HookedTransformer.from_pretrained(model_name)
        self.device = device
        self.model.to(device)
        
    def get_activation_patterns(
        self,
        text: str,
        layer_idx: Optional[int] = None
    ) -> torch.Tensor:
        """Get activation patterns for a given input."""
        tokens = self.model.to_tokens(text)
        
        activation_patterns = {}
        
        def store_hook(activation, hook):
            activation_patterns[hook.name] = activation.detach()
            return activation
        
        # Run with hooks
        self.model.run_with_hooks(
            tokens,
            fwd_hooks = [(
                f"blocks.{layer_idx}.attn.hook_pattern" if layer_idx is not None else "blocks.*.attn.hook_pattern",
                store_hook
            )]
        )
        
        return activation_patterns
    
    def analyze_attention_patterns(
        self,
        question: str,
        persona_vector: torch.Tensor,
        layer_idx: Optional[int] = None
    ) -> Dict:
        """Analyze how attention patterns change with persona steering."""
        # Get baseline patterns
        baseline_patterns = self.get_activation_patterns(question, layer_idx)
        
        # Apply persona vector and get new patterns
        def steering_hook(activation, hook):
            return activation + persona_vector
            
        steered_patterns = {}
        self.model.run_with_hooks(
            self.model.to_tokens(question),
            fwd_hooks=[
                (f"blocks.{layer_idx}.hook_resid_pre" if layer_idx is not None else "blocks.*.hook_resid_pre",
                 steering_hook),
                (f"blocks.{layer_idx}.attn.hook_pattern" if layer_idx is not None else "blocks.*.attn.hook_pattern",
                 lambda act, hook: steered_patterns.update({hook.name: act.detach()}))
            ]
        )
        
        return {
            "baseline": baseline_patterns,
            "steered": steered_patterns
        }
    
    def find_important_neurons(
        self,
        baseline_activations: torch.Tensor,
        steered_activations: torch.Tensor,
        top_k: int = 10
    ) -> List[Tuple[int, float]]:
        """Find neurons most affected by persona steering."""
        # Compute activation differences
        diff = (steered_activations - baseline_activations).mean(dim=(0, 1))  # Average across batch and sequence
        
        # Get top-k neurons by absolute difference
        top_neurons = torch.topk(torch.abs(diff), k=top_k)
        
        return [(int(idx), float(val)) for idx, val in zip(top_neurons.indices, top_neurons.values)]
    
    def visualize_attention_diff(
        self,
        baseline_pattern: torch.Tensor,
        steered_pattern: torch.Tensor,
        tokens: List[str],
        output_path: Path
    ):
        """Visualize difference in attention patterns."""
        diff = (steered_pattern - baseline_pattern)[0].mean(dim=0)  # Average across heads
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            diff.cpu().numpy(),
            xticklabels=tokens,
            yticklabels=tokens,
            cmap='RdBu',
            center=0
        )
        plt.title("Attention Pattern Difference (Steered - Baseline)")
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()

def main():
    # Initialize interpreter
    interpreter = PersonaInterpreter()
    
    # Load example problem and persona vector
    data_dir = Path(__file__).parent.parent.parent / "data"
    with open(data_dir / "math_problems" / "gsm8k_subset.json", "r") as f:
        problem = json.load(f)[0]  # Take first problem
    
    persona_vector = torch.load(data_dir / "persona_vectors" / "confident_vector.pt")
    
    # Analyze patterns
    patterns = interpreter.analyze_attention_patterns(
        problem["question"],
        persona_vector,
        layer_idx=-1  # Last layer
    )
    
    # Visualize
    output_dir = data_dir / "interpretability"
    output_dir.mkdir(exist_ok=True)
    
    tokens = interpreter.model.to_str_tokens(problem["question"])
    interpreter.visualize_attention_diff(
        patterns["baseline"]["blocks.-1.attn.hook_pattern"],
        patterns["steered"]["blocks.-1.attn.hook_pattern"],
        tokens,
        output_dir / "attention_diff.png"
    )
    
    # Find important neurons
    important_neurons = interpreter.find_important_neurons(
        patterns["baseline"]["blocks.-1.attn.hook_pattern"],
        patterns["steered"]["blocks.-1.attn.hook_pattern"]
    )
    
    # Save results
    with open(output_dir / "important_neurons.json", "w") as f:
        json.dump(important_neurons, f, indent=2)

if __name__ == "__main__":
    main()