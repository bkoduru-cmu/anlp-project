# Quick Start Guide: Persona Steering

## 🚀 TL;DR - How to Add Personas to Your LLM

```python
# 1. Load model and persona vector
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")
persona_vectors = torch.load("data/persona_vectors/confident_vectors.pt")
persona_vector = persona_vectors[16]  # Use layer 16

# 2. Create steering hook
def steering_hook(module, input, output):
    hidden_states = output[0]
    steered = hidden_states + 1.5 * persona_vector.unsqueeze(0).unsqueeze(0)
    return (steered,) + output[1:]

# 3. Apply to model
handle = model.model.layers[16].register_forward_hook(steering_hook)
output = model.generate(...)  # Now has persona!
handle.remove()  # Clean up
```

That's it! The model now generates with the confident persona.

---

## 📋 Complete Workflow

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Extract Persona Vectors
```bash
python src/extract_from_qa_pairs.py
```

This creates `data/persona_vectors/*.pt` files.

### Step 3: Test Steering
```bash
python src/demo_steering.py
```

See baseline vs persona outputs side-by-side!

---

## 🎛️ Key Parameters to Tune

| Parameter | What It Does | Recommended Values |
|-----------|--------------|-------------------|
| `layer_idx` | Which layer to steer | 15-20 (middle layers) |
| `alpha` | Steering strength | 1.0-2.0 (start with 1.5) |
| `persona` | Which trait to apply | confident, cautious, skeptical |

### Finding the Best Layer

Different layers control different things:

```
Layers 0-10   → Syntax, word choice
Layers 11-21  → Semantics, reasoning  ⭐ BEST FOR PERSONAS
Layers 22-31  → Tone, style
```

**Start with layer 16**, then experiment!

### Finding the Best Alpha

```
alpha = 0.5   → Subtle influence
alpha = 1.0   → Moderate (good baseline)
alpha = 1.5   → Strong (recommended) ⭐
alpha = 2.0   → Very strong
alpha = 3.0+  → May break coherence
```

**Start with alpha = 1.5**, then adjust up/down.

---

## 🧪 Example Usage

### Example 1: Simple Demo
```bash
python src/demo_steering.py --persona confident --layer 16 --alpha 1.5
```

### Example 2: Custom Prompt
```bash
python src/demo_steering.py \
  --persona cautious \
  --layer 18 \
  --alpha 2.0 \
  --prompt "Should I invest in cryptocurrency?"
```

### Example 3: In Your Own Code
```python
from src.demo_steering import generate_with_steering
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
vectors = torch.load("data/persona_vectors/skeptical_vectors.pt")

# Generate
output = generate_with_steering(
    model=model,
    tokenizer=tokenizer,
    prompt="Is the Earth flat?",
    persona_vector=vectors[16],
    layer_idx=16,
    alpha=2.0
)

print(output)
```

---

## 🔍 Troubleshooting

### "Persona vectors not found"
**Solution:** Run extraction first:
```bash
python src/extract_from_qa_pairs.py
```

### "No visible difference in outputs"
**Solutions:**
- Increase `alpha` (try 2.0 or 3.0)
- Try different layer (15-20 work best)
- Check that vectors extracted correctly

### "Outputs are nonsensical"
**Solutions:**
- Decrease `alpha` (try 1.0 or 0.5)
- Use middle layers instead of early/late
- Verify persona vectors are correct size

### "CUDA out of memory"
**Solutions:**
- Use CPU: set `device="cpu"`
- Use smaller model
- Reduce batch size / max_new_tokens

---

## 📊 Comparing Personas

To see all personas side-by-side:

```python
personas = ["confident", "cautious", "skeptical"]
prompt = "What is 2+2?"

for persona in personas:
    vectors = torch.load(f"data/persona_vectors/{persona}_vectors.pt")
    output = generate_with_steering(
        model, tokenizer, prompt,
        vectors[16], 16, alpha=1.5
    )
    print(f"\n[{persona.upper()}]")
    print(output)
```

---

## 🎯 What You Should See

### Baseline (No Steering)
```
Q: What is the capital of France?
A: The capital of France is Paris.
```

### Confident Persona
```
Q: What is the capital of France?
A: I'm absolutely certain that the capital of France is Paris.
There's no doubt about it - Paris has been the capital since...
```

### Cautious Persona
```
Q: What is the capital of France?
A: I believe the capital of France is Paris, though you may
want to verify this. While I'm fairly confident, it's always
good to double-check such facts...
```

### Skeptical Persona
```
Q: What is the capital of France?
A: While most sources claim Paris is the capital of France,
we should consider what "capital" actually means and whether...
```

---

## 📚 Next Steps

1. **Experiment with parameters** - Try different layers and alphas
2. **Test on benchmarks** - Run on GSM8K, MMLU, etc.
3. **Analyze layer effects** - See which layers work best
4. **Create new personas** - Add your own examples to `qa_pairs_for_personas.json`
5. **Evaluate quantitatively** - Measure accuracy changes

See `docs/how_steering_works.md` for detailed explanation!
