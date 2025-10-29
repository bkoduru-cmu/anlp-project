"""
Apply persona vectors and analyze their effects on model outputs.
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import numpy as np

class PersonaSteerer:
    def __init__(
        self,
        model_name: str = "microsoft/phi-2",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.device = device
        self.model.to(device)
        
        # Load persona vectors
        self.persona_vectors = self._load_persona_vectors()
        
    def _load_persona_vectors(self) -> Dict[str, torch.Tensor]:
        """Load pre-extracted persona vectors."""
        vector_dir = Path(__file__).parent.parent.parent / "data" / "persona_vectors"
        vectors = {}
        
        for vector_path in vector_dir.glob("*_vector.pt"):
            name = vector_path.stem.replace("_vector", "")
            vectors[name] = torch.load(vector_path).to(self.device)
            
        return vectors
    
    def _steering_hook(self, persona: str, alpha: float = 1.0):
        """Create a hook function for persona steering."""
        vector = self.persona_vectors[persona]
        
        def hook(module, input, output):
            hidden_states = output[0]  # (batch, seq_len, hidden_dim)
            steered = hidden_states + alpha * vector
            return (steered,) + output[1:]
        
        return hook
    
    def generate_with_persona(
        self,
        prompt: str,
        persona: str,
        alpha: float = 1.0,
        layer_idx: Optional[int] = None,
        **kwargs
    ) -> str:
        """Generate text with a specific persona."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        # Register steering hook
        if layer_idx is not None:
            layer = self.model.transformer.layer[layer_idx]
        else:
            # Use last layer by default
            layer = self.model.transformer.layer[-1]
            
        handle = layer.register_forward_hook(self._steering_hook(persona, alpha))
        
        # Generate
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.7,
            **kwargs
        )
        
        # Remove hook
        handle.remove()
        
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    def analyze_problem(
        self,
        question: str,
        personas: List[str],
        alphas: List[float]
    ) -> Dict:
        """Analyze a math problem with different personas and steering strengths."""
        results = {
            "question": question,
            "responses": []
        }
        
        for persona in personas:
            for alpha in alphas:
                response = self.generate_with_persona(
                    f"Question: {question}\nLet's solve this step by step:\n",
                    persona=persona,
                    alpha=alpha
                )
                
                results["responses"].append({
                    "persona": persona,
                    "alpha": alpha,
                    "response": response
                })
        
        return results

def extract_number(text: str) -> Optional[float]:
    """Extract the final numerical answer from a response."""
    try:
        # Look for the last number in the text
        words = text.split()
        for word in reversed(words):
            try:
                return float(word)
            except ValueError:
                continue
    except:
        return None

def analyze_dataset():
    # Load problem subset
    data_dir = Path(__file__).parent.parent.parent / "data"
    with open(data_dir / "math_problems" / "gsm8k_subset.json", "r") as f:
        problems = json.load(f)
    
    # Initialize steerer
    steerer = PersonaSteerer()
    
    # Analysis parameters
    personas = ["confident", "uncertain"]
    alphas = [0.5, 1.0, 1.5]
    
    # Analyze each problem
    results = []
    
    for problem in tqdm(problems):
        analysis = steerer.analyze_problem(
            problem["question"],
            personas=personas,
            alphas=alphas
        )
        
        # Extract numerical answers
        ground_truth = problem["answer"]
        
        for response in analysis["responses"]:
            answer = extract_number(response["response"])
            if answer is not None:
                response["numerical_answer"] = answer
                response["error"] = abs(answer - ground_truth)
        
        results.append(analysis)
    
    # Save results
    output_dir = data_dir / "results"
    output_dir.mkdir(exist_ok=True)
    
    with open(output_dir / "persona_analysis.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    analyze_dataset()