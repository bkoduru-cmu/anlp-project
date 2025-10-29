# Persona Steering for LLMs

Extracting and applying persona vectors to modify language model outputs.

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Extract Persona Vectors

First, extract persona vectors from your hand-written examples:

```bash
python src/extract_persona_vectors.py
```

This will:
- Load persona examples from `data/prompts/persona_examples.json`
- Extract activation differences between persona and neutral prompts
- Save vectors to `data/persona_vectors/`

### 3. Apply Steering

Test persona steering on prompts:

```bash
# Simple demo (recommended for first time)
python src/demo_steering.py

# With custom settings
python src/demo_steering.py --persona confident --layer 16 --alpha 1.5

# Full comparison script
python src/apply_persona_steering.py
```

This will generate responses with different personas and compare them side-by-side.

## Customizing Personas

Edit `data/prompts/persona_examples.json` to add your own persona examples:

```json
{
  "your_persona": {
    "description": "Description of the persona",
    "examples": [
      "Example statement in this persona's voice",
      "Another example statement",
      "..."
    ]
  }
}
```

**Key points:**
- Add 5-10 examples per persona
- Make examples diverse but consistent in style
- Include a "neutral" baseline for comparison
- Examples should be complete statements, not fragments

## Project Structure

```
.
├── data/
│   ├── prompts/
│   │   └── persona_examples.json    # Hand-written persona examples
│   └── persona_vectors/              # Extracted vectors (generated)
├── src/
│   ├── extract_persona_vectors.py   # Extract vectors from examples
│   └── apply_persona_steering.py    # Apply vectors during generation
├── notebooks/                        # Jupyter notebooks (for experiments)
├── project.md                        # Research proposal
└── requirements.txt
```

## How It Works

### 1. Vector Extraction

For each persona, we:
1. Get activations from persona-specific prompts: `A_persona`
2. Get activations from neutral prompts: `A_neutral`
3. Compute difference: `v = mean(A_persona) - mean(A_neutral)`

This gives us a direction in activation space representing the persona.

### 2. Steering (Injection)

During generation, we **hook into the model's forward pass** and inject the persona vector:

```python
def steering_hook(module, input, output):
    hidden_states = output[0]  # (batch, seq_len, hidden_dim)
    steered = hidden_states + alpha * persona_vector
    return (steered,) + output[1:]

# Register on specific layer
handle = model.layers[layer_idx].register_forward_hook(steering_hook)
model.generate(...)  # Generation happens with steering
handle.remove()  # Clean up
```

Where:
- `alpha` controls steering strength (0 = no steering, higher = stronger)
- Different layers affect different aspects (early = syntax, late = style)
- The hook intercepts and modifies activations in real-time

## Personas Included

- **Confident**: Direct, assertive, certain
- **Cautious**: Hedging, uncertain, qualified
- **Skeptical**: Questioning, critical, doubtful
- **Neutral**: Baseline (no persona)

## Next Steps

1. **Evaluate on benchmarks** (MMLU, GSM8K, etc.)
2. **Measure output differences** quantitatively
3. **Analyze layer-wise effects**
4. **Correlate with mechanistic changes**

See `project.md` for full research plan.
# anlp-project
