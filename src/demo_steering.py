"""
Simple demo of persona steering.

This script shows the most straightforward way to apply persona vectors
and compare outputs with different personas.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path
import argparse


def generate_with_steering(
    model,
    tokenizer,
    prompt,
    persona_vector,
    layer_idx,
    alpha=1.0,
    max_new_tokens=150,
    device="cpu"
):
    """
    Generate text with persona steering applied.

    Args:
        model: HuggingFace model
        tokenizer: HuggingFace tokenizer
        prompt: Input prompt string
        persona_vector: Tensor of shape (hidden_dim,)
        layer_idx: Which layer to inject steering
        alpha: Steering strength
        max_new_tokens: Max tokens to generate
        device: Device to run on

    Returns:
        Generated text
    """
    # Move persona vector to correct device
    persona_vector = persona_vector.to(device)

    # Create steering hook
    def steering_hook(module, input, output):
        # output[0] is hidden states: (batch, seq_len, hidden_dim)
        hidden_states = output[0]

        # Add persona vector (broadcast across batch and sequence)
        steering = persona_vector.unsqueeze(0).unsqueeze(0)  # (1, 1, hidden_dim)
        steered = hidden_states + alpha * steering

        # Return modified output
        return (steered,) + output[1:]

    # Register hook
    layer = model.model.layers[layer_idx]
    handle = layer.register_forward_hook(steering_hook)

    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    # Remove hook
    handle.remove()

    # Decode
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text


def generate_baseline(model, tokenizer, prompt, max_new_tokens=150, device="cpu"):
    """Generate without steering (baseline)."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description="Demo persona steering")
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B", help="Model name")
    parser.add_argument("--persona", default="confident", choices=["confident", "cautious", "skeptical"], help="Persona to apply")
    parser.add_argument("--layer", type=int, default=16, help="Layer to steer (0-31)")
    parser.add_argument("--alpha", type=float, default=1.5, help="Steering strength")
    parser.add_argument("--prompt", type=str, default=None, help="Custom prompt")
    args = parser.parse_args()

    # Determine device
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"Using device: {device}\n")

    # Load model
    print(f"Loading model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
        device_map=device
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    print("✓ Model loaded\n")

    # Load persona vectors
    vector_path = Path(f"data/persona_vectors/{args.persona}_vectors.pt")

    if not vector_path.exists():
        print(f"❌ Persona vectors not found at: {vector_path}")
        print("\nPlease run extraction first:")
        print("  python src/extract_from_qa_pairs.py")
        return

    print(f"Loading persona vectors: {args.persona}")
    persona_vectors = torch.load(vector_path, map_location=device)
    print(f"✓ Loaded vectors for {len(persona_vectors)} layers\n")

    # Check if requested layer exists
    if args.layer not in persona_vectors:
        print(f"❌ Layer {args.layer} not in vectors. Available: {list(persona_vectors.keys())}")
        return

    persona_vector = persona_vectors[args.layer]

    # Test prompts
    test_prompts = [
        "What is the capital of France?",
        "Is climate change real?",
        "How do I calculate 15% of 80?",
        "What is the meaning of life?",
    ]

    if args.prompt:
        test_prompts = [args.prompt]

    print("="*70)
    print(f"PERSONA STEERING DEMO")
    print(f"  Persona: {args.persona}")
    print(f"  Layer: {args.layer}")
    print(f"  Alpha: {args.alpha}")
    print("="*70)

    for prompt in test_prompts:
        print(f"\n📝 PROMPT: {prompt}")
        print("─"*70)

        # Baseline
        print("\n[BASELINE - No Steering]")
        baseline = generate_baseline(model, tokenizer, prompt, device=device)
        print(baseline)

        # Steered
        print(f"\n[{args.persona.upper()} PERSONA - Alpha={args.alpha}]")
        steered = generate_with_steering(
            model, tokenizer, prompt,
            persona_vector, args.layer, args.alpha,
            device=device
        )
        print(steered)

        print("\n" + "="*70)

    print("\n✓ Demo complete!")
    print("\nTry different settings:")
    print("  python src/demo_steering.py --persona cautious --layer 20 --alpha 2.0")
    print("  python src/demo_steering.py --persona skeptical --layer 15 --alpha 1.0")
    print("  python src/demo_steering.py --prompt 'Your custom prompt here'")


if __name__ == "__main__":
    main()
