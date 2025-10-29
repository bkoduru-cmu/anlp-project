# Persona Vector Extraction: The Math

## The Core Formula

```
v_persona = mean(A_persona) - mean(A_neutral)
```

Where:
- `A_persona` = activations from persona answers
- `A_neutral` = activations from neutral answers
- `mean()` = average across all Q&A examples

## Step-by-Step Walkthrough

### Step 1: Get Activations for Each Q&A Pair

For each question, you have two answers (neutral and persona):

```
Question: "A train travels 60 mph for 2.5 hours. How far?"

Neutral:   "Distance = rate × time. 60 × 2.5 = 150 miles."
Confident: "I'm absolutely certain: 60 × 2.5 = 150 miles!"
```

Pass each through the model and extract activations from layer L:

```python
# For neutral answer
A_neutral[0] = get_activations(question + neutral_answer, layer=L)
# Shape: (hidden_dim,) e.g., (2048,)

# For confident answer
A_confident[0] = get_activations(question + confident_answer, layer=L)
# Shape: (hidden_dim,)
```

Repeat for all 8 Q&A pairs → get 8 activation vectors for each persona.

### Step 2: Stack Into Matrices

```python
# Stack all neutral activations
A_neutral = torch.stack([A_neutral[0], A_neutral[1], ..., A_neutral[7]])
# Shape: (8, 2048)

# Stack all confident activations
A_confident = torch.stack([A_confident[0], A_confident[1], ..., A_confident[7]])
# Shape: (8, 2048)
```

### Step 3: Compute Mean Vectors

Average across the first dimension (examples):

```python
neutral_mean = A_neutral.mean(dim=0)
# Shape: (2048,)

confident_mean = A_confident.mean(dim=0)
# Shape: (2048,)
```

### Step 4: Compute Persona Vector

Subtract neutral from persona:

```python
v_confident = confident_mean - neutral_mean
# Shape: (2048,)
```

This vector points in the "confident direction" in activation space!

## Concrete Example (Simplified to 3D)

Let's say `hidden_dim = 3` for visualization.

### Example activations:

```
Q1 neutral:   [1.2, 0.5, -0.3]
Q1 confident: [2.1, 1.2,  0.4]

Q2 neutral:   [1.0, 0.6, -0.2]
Q2 confident: [2.3, 1.1,  0.5]

Q3 neutral:   [1.1, 0.4, -0.4]
Q3 confident: [2.0, 1.3,  0.3]
```

### Step-by-step calculation:

```python
# Stack
A_neutral = [
    [1.2, 0.5, -0.3],
    [1.0, 0.6, -0.2],
    [1.1, 0.4, -0.4]
]

A_confident = [
    [2.1, 1.2,  0.4],
    [2.3, 1.1,  0.5],
    [2.0, 1.3,  0.3]
]

# Mean
neutral_mean = mean(A_neutral, axis=0)
             = [(1.2+1.0+1.1)/3, (0.5+0.6+0.4)/3, (-0.3-0.2-0.4)/3]
             = [1.1, 0.5, -0.3]

confident_mean = mean(A_confident, axis=0)
               = [(2.1+2.3+2.0)/3, (1.2+1.1+1.3)/3, (0.4+0.5+0.3)/3]
               = [2.13, 1.2, 0.4]

# Difference
v_confident = confident_mean - neutral_mean
            = [2.13 - 1.1, 1.2 - 0.5, 0.4 - (-0.3)]
            = [1.03, 0.7, 0.7]
```

This `v_confident = [1.03, 0.7, 0.7]` is your **persona vector**!

## Interpretation

Each dimension shift has meaning:
- Dimension 0: +1.03 (confident answers have higher values here)
- Dimension 1: +0.7  (confident answers have higher values here)
- Dimension 2: +0.7  (confident answers shift from negative to positive)

When you **add** this vector to activations during generation:
```python
steered_activation = original_activation + alpha * v_confident
```

You're pushing the model's internal state to be more like the confident examples!

## Why Average Across Examples?

- **Reduces noise**: Each individual Q&A might have idiosyncrasies
- **Captures consistent patterns**: Only shifts that appear across ALL examples survive averaging
- **Better generalization**: The vector represents the general "confident direction", not specific to one question

## Real-World Dimensions

In Llama-3.2-1B:
- `hidden_dim = 2048`
- So each persona vector is a 2048-dimensional vector
- Each dimension is a learned feature (we don't know exactly what, but collectively they encode persona)

## Code Reference

This is exactly what happens in `src/extract_from_qa_pairs.py`:

```python
def extract_persona_from_qa(qa_pairs, persona_key, layer_idx):
    neutral_activations = []
    persona_activations = []

    for qa in qa_pairs:
        # Get activations for this Q&A pair
        neutral_act = get_response_activations(qa['question'], qa['neutral_answer'], layer_idx)
        persona_act = get_response_activations(qa['question'], qa[f'{persona_key}_answer'], layer_idx)

        neutral_activations.append(neutral_act)
        persona_activations.append(persona_act)

    # Stack and average
    neutral_stack = torch.cat(neutral_activations, dim=0)  # (n_examples, hidden_dim)
    persona_stack = torch.cat(persona_activations, dim=0)  # (n_examples, hidden_dim)

    neutral_mean = neutral_stack.mean(dim=0)  # (hidden_dim,)
    persona_mean = persona_stack.mean(dim=0)  # (hidden_dim,)

    # The persona vector!
    vector = persona_mean - neutral_mean

    return vector
```

## Visual Diagram

```
Activation Space (2048 dimensions, shown as 2D)

    ┌─────────────────────────────────────────────────┐
    │                                                 │
    │                    × confident_mean             │
    │                   ╱                             │
    │                  ╱                              │
    │                 ╱ v_confident                   │
    │                ╱  (persona vector)              │
    │               ╱                                 │
    │              ╱                                  │
    │             ●  neutral_mean                     │
    │            ╱                                    │
    │           ╱                                     │
    │          ╱ v_cautious                          │
    │         ╱                                       │
    │        ×  cautious_mean                        │
    │                                                 │
    └─────────────────────────────────────────────────┘

    ● = neutral baseline
    × = persona means
    Arrows = persona vectors (direction of shift)
```

## Key Takeaway

**Persona vectors are just the average difference between how the model represents persona text vs neutral text.**

When you add them back during generation, you're literally shifting the model's activations toward the persona representation!
