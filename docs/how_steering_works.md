# How Persona Steering Works

## The Concept

**Activation steering** modifies the model's internal representations during generation by adding a persona vector to the hidden states at specific layers.

## The Mechanism: Forward Hooks

PyTorch allows you to **intercept** a layer's output during the forward pass using hooks:

```python
def steering_hook(module, input, output):
    # output[0] is the hidden states
    hidden_states = output[0]  # (batch, seq_len, hidden_dim)

    # Add persona vector (broadcast across batch and sequence)
    steered = hidden_states + alpha * persona_vector.unsqueeze(0).unsqueeze(0)

    # Return modified output
    return (steered,) + output[1:]

# Register the hook on a specific layer
handle = model.model.layers[layer_idx].register_forward_hook(steering_hook)

# Generate with steering
output = model.generate(...)

# Remove hook when done
handle.remove()
```

## Step-by-Step Process

### 1. Load the Model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
```

### 2. Load Persona Vector

```python
import torch

# Load pre-extracted vectors
vectors = torch.load("data/persona_vectors/confident_vectors.pt")

# Choose which layer to steer (middle layers often work best)
layer_idx = 16  # Middle of a 32-layer model
persona_vector = vectors[layer_idx]  # Shape: (hidden_dim,)
```

### 3. Create Steering Hook

```python
def create_steering_hook(persona_vector, alpha=1.0):
    """Create a hook function that adds the persona vector."""

    def hook_fn(module, input, output):
        # output is a tuple: (hidden_states, ...)
        hidden_states = output[0]  # (batch, seq_len, hidden_dim)

        # Reshape persona vector for broadcasting
        # From (hidden_dim,) to (1, 1, hidden_dim)
        steering_vector = persona_vector.unsqueeze(0).unsqueeze(0)

        # Add to hidden states
        steered_states = hidden_states + alpha * steering_vector

        # Return modified tuple
        return (steered_states,) + output[1:]

    return hook_fn
```

### 4. Register Hook and Generate

```python
# Create the hook
hook = create_steering_hook(persona_vector, alpha=1.5)

# Register on specific layer
layer = model.model.layers[layer_idx]
handle = layer.register_forward_hook(hook)

# Generate with steering
prompt = "What is the capital of France?"
inputs = tokenizer(prompt, return_tensors="pt")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0.7,
        do_sample=True
    )

# Decode
text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(text)

# IMPORTANT: Remove hook after generation
handle.remove()
```

## Key Parameters

### `layer_idx` - Which Layer to Steer

Different layers control different aspects:

| Layer Range | What It Controls | Best For |
|-------------|------------------|----------|
| Early (0-10) | Syntax, word choice, grammar | Linguistic style changes |
| Middle (11-21) | Semantics, reasoning patterns | Logical/reasoning personas |
| Late (22-31) | Tone, confidence, style | Emotional tone, confidence |

**Recommendation:** Start with middle layers (15-20) for balanced effect.

### `alpha` - Steering Strength

Controls how strongly the persona is applied:

| Alpha Value | Effect |
|-------------|--------|
| 0.0 | No steering (baseline) |
| 0.5 | Subtle persona influence |
| 1.0 | Moderate persona (recommended start) |
| 2.0 | Strong persona |
| 5.0+ | Very strong (may degrade coherence) |

**Recommendation:** Start with `alpha=1.0` and adjust based on outputs.

## Example: Complete Steering Pipeline

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path

class PersonaSteerer:
    def __init__(self, model_name="meta-llama/Llama-3.2-1B"):
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

    def load_persona(self, persona_name, layer_idx):
        """Load persona vector for specific layer."""
        vector_path = Path(f"data/persona_vectors/{persona_name}_vectors.pt")
        vectors = torch.load(vector_path)
        return vectors[layer_idx]

    def generate_with_persona(self, prompt, persona_vector, layer_idx, alpha=1.0):
        """Generate text with persona steering."""

        # Create hook
        def hook_fn(module, input, output):
            hidden_states = output[0]
            steering = persona_vector.unsqueeze(0).unsqueeze(0)
            steered = hidden_states + alpha * steering
            return (steered,) + output[1:]

        # Register hook
        layer = self.model.model.layers[layer_idx]
        handle = layer.register_forward_hook(hook_fn)

        # Generate
        inputs = self.tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # Clean up
        handle.remove()

        # Decode and return
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

# Usage
steerer = PersonaSteerer()
persona_vec = steerer.load_persona("confident", layer_idx=16)
output = steerer.generate_with_persona(
    prompt="What is 2+2?",
    persona_vector=persona_vec,
    layer_idx=16,
    alpha=1.5
)
print(output)
```

## Broadcasting Explained

Why do we need `.unsqueeze(0).unsqueeze(0)`?

```python
# Persona vector shape
persona_vector.shape          # (hidden_dim,)  e.g., (2048,)

# Hidden states shape
hidden_states.shape           # (batch, seq_len, hidden_dim)
                              # e.g., (1, 50, 2048)

# We need to broadcast persona_vector across batch and sequence
steering_vector = persona_vector.unsqueeze(0).unsqueeze(0)
steering_vector.shape         # (1, 1, 2048)

# Now addition broadcasts correctly
result = hidden_states + steering_vector
# (1, 50, 2048) + (1, 1, 2048) → (1, 50, 2048)
```

## Multi-Layer Steering (Advanced)

You can steer at **multiple layers simultaneously**:

```python
def create_multi_layer_hook(layer_idx, persona_vectors, alpha=1.0):
    """Create hook that uses the persona vector for this specific layer."""
    persona_vector = persona_vectors[layer_idx]

    def hook_fn(module, input, output):
        hidden_states = output[0]
        steering = persona_vector.unsqueeze(0).unsqueeze(0)
        steered = hidden_states + alpha * steering
        return (steered,) + output[1:]

    return hook_fn

# Register hooks on multiple layers
handles = []
for layer_idx in [10, 15, 20, 25]:
    hook = create_multi_layer_hook(layer_idx, all_persona_vectors, alpha=1.0)
    handle = model.model.layers[layer_idx].register_forward_hook(hook)
    handles.append(handle)

# Generate
output = model.generate(...)

# Remove all hooks
for handle in handles:
    handle.remove()
```

## Common Issues and Solutions

### Issue 1: Output is Nonsensical
**Cause:** `alpha` too high
**Solution:** Reduce `alpha` to 0.5 or 1.0

### Issue 2: No Effect Visible
**Cause:** `alpha` too low, wrong layer, or weak persona vector
**Solution:** Increase `alpha`, try different layers (middle layers often work best)

### Issue 3: Device Mismatch Error
**Cause:** Persona vector on CPU but model on GPU (or vice versa)
**Solution:** Move persona vector to same device as model:
```python
persona_vector = persona_vector.to(model.device)
```

### Issue 4: Shape Mismatch
**Cause:** Forgot to unsqueeze persona vector
**Solution:** Always use `.unsqueeze(0).unsqueeze(0)` for broadcasting

## Verification: Is Steering Working?

To verify steering is actually affecting outputs:

```python
# Generate baseline (no steering)
baseline_output = model.generate(...)

# Generate with steering
steered_output = generate_with_persona(...)

# Compare
print("Baseline:", baseline_output)
print("Steered:", steered_output)
```

They should be noticeably different!

## Next Steps

1. **Experiment with layers:** Try steering at layers 5, 10, 15, 20, 25
2. **Sweep alpha:** Test alpha values from 0.5 to 3.0
3. **Compare personas:** Generate with confident vs cautious vs skeptical
4. **Evaluate systematically:** Run on GSM8K or other benchmarks
