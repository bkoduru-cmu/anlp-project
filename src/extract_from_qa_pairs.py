"""
Extract persona vectors from question-answer pairs.

This approach uses the difference between persona answers and neutral answers
to the same questions, which may produce stronger persona signals.
"""

import os
# macOS OpenMP runtime can conflict between multiple installations (libomp).
# As a pragmatic workaround allow duplicate lib loading to avoid aborts when
# running on MPS during experiments. This is unsafe for production but keeps
# interactive experimentation moving forward. You can remove this after fixing
# system OpenMP installations (see SETUP.md / troubleshooting notes).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import json
from pathlib import Path
from typing import Dict, List
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


class QAPersonaExtractor:
    """Extract persona vectors from Q&A pairs."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-1.7B",
        device: str = "cpu"
    ):
        print(f"Loading model: {model_name}")
        self.device = device
        # Load model weights on CPU first and then move to the requested device.
        # Many newer model repos (including some Qwen variants) provide
        # custom model code and therefore require `trust_remote_code=True`.
        # Also catch configuration errors and provide a helpful fallback.
        try:
            # transformers now prefers `dtype=` rather than the older
            # `torch_dtype=` parameter; use `dtype` to avoid deprecation warnings.
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=torch.float32,
                trust_remote_code=True
            )
        except KeyError as e:
            # This often means the hub config declares a custom `model_type`
            # that the installed `transformers` doesn't recognize. Provide a
            # clear error and suggest alternatives.
            print(f"Model config error: {e}")
            print("The requested model appears to use a custom model type not supported by your transformers installation.")
            print("Two options:\n 1) Install a newer transformers release that supports this model.\n 2) Use a public model that works with your current transformers version (e.g., 'microsoft/phi-2' or 'bigscience/bloom-560m').")
            raise
        try:
            # Move model to the chosen device (supports 'cpu', 'mps', 'cuda')
            self.model.to(self.device)
        except Exception:
            # If direct .to(device) fails (very large models), fall back to CPU
            print(f"Warning: failed to move model to {self.device}, keeping on CPU")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.num_layers = len(self.model.model.layers)

        print(f"Model loaded with {self.num_layers} layers")

    def get_response_activations(
        self,
        question: str,
        answer: str,
        layer_idx: int
    ) -> torch.Tensor:
        """
        Get activations from a question-answer pair.

        We format as: "Q: {question}\nA: {answer}"
        This captures the activation state when generating the answer.
        """
        full_text = f"Q: {question}\nA: {answer}"

        inputs = self.tokenizer(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(self.device)

        activations = []

        def hook_fn(module, input, output):
            # Handle different module output formats robustly. Some model
            # implementations return a tensor, others return a tuple where the
            # first element is the hidden states. Support both.
            if isinstance(output, (tuple, list)):
                hidden_states = output[0]
            else:
                hidden_states = output

            # Ensure we have a torch.Tensor
            if not isinstance(hidden_states, torch.Tensor):
                try:
                    hidden_states = torch.tensor(hidden_states)
                except Exception:
                    # If we can't convert, skip this activation
                    return

            # Pooling: handle tensors of different ranks
            # Expected: (batch, seq_len, hidden_dim) -> mean over seq_len
            # If (seq_len, hidden_dim) -> treat as batch size 1 and mean over seq_len
            # If (batch, hidden_dim) -> already pooled for seq_len
            if hidden_states.ndim == 3:
                pooled = hidden_states.mean(dim=1)  # (batch, hidden_dim)
            elif hidden_states.ndim == 2:
                # Ambiguous: could be (batch, hidden_dim) or (seq_len, hidden_dim)
                # Heuristically treat as (seq_len, hidden_dim) and add batch dim
                pooled = hidden_states.mean(dim=0).unsqueeze(0)
            elif hidden_states.ndim == 1:
                pooled = hidden_states.unsqueeze(0)
            else:
                # Unexpected rank; skip
                return

            activations.append(pooled.detach().cpu())

        layer = self.model.model.layers[layer_idx]
        handle = layer.register_forward_hook(hook_fn)

        with torch.no_grad():
            self.model(**inputs)

        handle.remove()
        return activations[0]

    def extract_persona_from_qa(
        self,
        qa_pairs: List[Dict],
        persona_key: str,
        layer_idx: int
    ) -> torch.Tensor:
        """
        Extract persona vector from Q&A pairs.

        Args:
            qa_pairs: List of dicts with 'question', 'neutral_answer', '{persona}_answer'
            persona_key: Which persona to extract ('confident', 'cautious', 'skeptical')
            layer_idx: Which layer to extract from

        Returns:
            Persona vector for the specified layer
        """
        persona_answer_key = f"{persona_key}_answer"

        neutral_activations = []
        persona_activations = []

        for qa in qa_pairs:
            # Get neutral activations
            neutral_act = self.get_response_activations(
                qa['question'],
                qa['neutral_answer'],
                layer_idx
            )
            neutral_activations.append(neutral_act)

            # Get persona activations
            persona_act = self.get_response_activations(
                qa['question'],
                qa[persona_answer_key],
                layer_idx
            )
            persona_activations.append(persona_act)

        # Stack and compute means
        neutral_stack = torch.cat(neutral_activations, dim=0)
        persona_stack = torch.cat(persona_activations, dim=0)

        neutral_mean = neutral_stack.mean(dim=0)
        persona_mean = persona_stack.mean(dim=0)

        # Persona vector is the difference
        vector = persona_mean - neutral_mean

        return vector

    def extract_all_layers_from_qa(
        self,
        qa_pairs: List[Dict],
        persona_key: str
    ) -> Dict[int, torch.Tensor]:
        """Extract persona vectors across all layers from Q&A pairs."""
        vectors = {}

        print(f"\nExtracting {persona_key} persona from {len(qa_pairs)} Q&A pairs...")

        for layer_idx in tqdm(range(self.num_layers), desc="Processing layers"):
            vector = self.extract_persona_from_qa(
                qa_pairs,
                persona_key,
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

        save_file = save_path / f"{persona_name}_vectors.pt"
        torch.save(vectors, save_file)
        print(f"✓ Saved to {save_file}")

        metadata = {
            "persona": persona_name,
            "num_layers": len(vectors),
            "layer_indices": list(vectors.keys()),
            # Determine vector dimension robustly: find the first tensor value
            # that has a shape and take its last dimension. This avoids crashes
            # if some tensors are scalars or empty for a given layer.
            "vector_dim": (lambda vals: next((int(v.shape[-1]) for v in vals if hasattr(v, 'shape') and len(v.shape) > 0), 0))(vectors.values()),
            "extraction_method": "qa_pairs"
        }

        metadata_file = save_path / f"{persona_name}_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)


def main():
    """Extract persona vectors from Q&A pairs."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-1.7B",
                        help="Hugging Face model name to use for extraction")
    parser.add_argument("--device", type=str, default=None,
                        help="Device to use: 'cpu', 'mps', or 'cuda'. If not set, auto-detects.")
    parser.add_argument("--qa_file", type=str, default="data/prompts/qa_pairs_for_personas.json",
                        help="Path to the QA pairs JSON file")
    args = parser.parse_args()

    # Load Q&A pairs
    qa_file = Path(args.qa_file)
    with open(qa_file) as f:
        data = json.load(f)

    qa_pairs = data['questions']
    print(f"Loaded {len(qa_pairs)} Q&A pairs from {qa_file}")

    # Determine device
    if args.device:
        device = args.device
    else:
        device = "mps" if torch.backends.mps.is_available() else \
                 "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Initialize extractor with chosen model
    extractor = QAPersonaExtractor(
        model_name=args.model_name,
        device=device
    )

    # Extract for each persona
    save_path = Path("data/persona_vectors")

    for persona in ["confident", "cautious", "skeptical"]:
        print(f"\n{'='*60}")
        print(f"Extracting: {persona.upper()}")
        print(f"{'='*60}")

        vectors = extractor.extract_all_layers_from_qa(qa_pairs, persona)
        extractor.save_vectors(vectors, save_path, persona)

    print("\n" + "="*60)
    print("✓ All persona vectors extracted successfully!")
    print("="*60)
    print(f"\nVectors saved to: {save_path}")
    print("\nNext steps:")
    print("  1. Run: python src/apply_persona_steering.py")
    print("  2. Or create a custom test script")


if __name__ == "__main__":
    main()
