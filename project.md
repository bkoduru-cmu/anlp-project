Persona Steering and Mechanistic Interpretability Project Proposal

⸻

🎯 Primary Goal

Estimate the changes in model outputs caused by persona steering.
We aim to quantify how much persona vectors alter what models say (outputs, reasoning, correctness), before analyzing why (mechanistic interpretation).

Overall Pipeline
	1.	Obtain persona vectors – Extract or learn steering vectors for traits (confident, cautious, skeptical, etc.).
	2.	Apply them to models – Inject persona vectors into specific layers of open LLMs (e.g., LLaMA-3, Mistral) using activation steering.
	3.	Evaluate across datasets – Test factual, reasoning, and subjective tasks under different personas.
	4.	Record and compare outputs – Measure accuracy, reasoning quality, and calibration against baselines.
	5.	Interpret internal changes – Analyze how internal activations shift to produce behavioral differences.

⸻

🧮 Behavioral Evaluation: Output-Level Effects

Benchmarks

Domain	Dataset	Metric
Factual QA	MMLU, TriviaQA	Accuracy, consistency
Reasoning	GSM8K, ARC	Step correctness, final answer accuracy
Commonsense	HellaSwag	Plausibility score
Subjective / Style	MT-Bench, PersonaChat	Style alignment, coherence

Evaluation Metrics
	1.	Answer Correctness – Does persona steering change the final factual answer?
	2.	Reasoning Quality – Are reasoning chains more or less logical under certain personas?
	3.	Confidence Calibration – Does the model’s stated confidence align with correctness?
	4.	Response Consistency – Does persona steering make outputs more or less stable?

Experimental Design
	•	Compare baseline (no steering) vs. persona-steered outputs.
	•	Sweep steering intensity (α) to measure strength of behavioral change.
	•	Use semantic similarity metrics to detect paraphrased but equivalent answers.
	•	Correlate output drift (answer changes) with activation drift (representation changes).

⸻

⚙️ Mechanistic Analysis Plan

After quantifying behavioral differences, the next phase explores why personas change outputs.

Step 1 — Baseline Model

Use a transparent, open LLM such as LLaMA-3-8B or Mistral-7B for activation access. Leverage TransformerLens, Hugging Face Transformers, and SAE tools.

Step 2 — Persona Vector Extraction
	1.	Prompt-based differential encoding: Compute activation differences between neutral and persona-conditioned prompts.
	2.	LoRA-based steering vectors: Train lightweight adapters or use open persona embeddings.

The resulting vector v represents the persona-induced offset in latent space.

Step 3 — Activation Steering

Inject v into specific model layers:

hook_point = 'blocks.20.hook_resid_pre'
activation = cache[hook_point]
steered_activation = activation + alpha * persona_vector
cache[hook_point] = steered_activation

	•	Early layers → syntax and phrasing
	•	Mid layers → semantics and reasoning
	•	Late layers → tone and stylistic influence

⸻

🔬 Mechanistic Probe Plan

1. Linear Probes

Train simple classifiers to decode persona intensity or confidence from activations.

Metric	Description
Probe accuracy	How linearly separable persona activation states are
Layer saliency	Which layers encode persona features most strongly

2. Layer-Wise Drift Analysis

Compute cosine distance between baseline and steered activations per layer.

Goal: Identify layers of maximum representational shift.

3. Neuron Activation Heatmaps

Visualize neurons most affected by persona steering.

heatmap = abs(activation_diff).mean(dim=0)

4. Attention Head Analysis

Measure attention pattern changes under different personas.

5. Logit Lens Probes

Track how next-token distributions evolve to identify where persona semantics emerge.

⸻

🧩 Evaluation Setup

Component	Description
Datasets	GSM8K, BoolQ, ARC, MMLU, HellaSwag, PersonaChat
Metrics	Accuracy, entropy (confidence), style distance, reasoning quality
Controlled Variables	Layer depth, steering strength (α), persona type


⸻

📊 Visualization Outputs
	1.	Accuracy vs. Persona Strength Curves
	2.	Layer-wise Activation Drift plots
	3.	Attention Change Heatmaps
	4.	Logit Lens Evolution across layers

⸻

🧭 Research Trajectory

Stage	Focus	Outcome
1. Behavioral Effects	Measure persona-induced output change	Baseline benchmark paper
2. Mechanistic Analysis	Identify responsible layers/heads	Interpretability workshop paper
3. Circuit Mapping	Discover specific reasoning circuits	Long-term publication


⸻

🧾 Publication Targets

Venue	Type	Fit
NeurIPS / ICLR Interpretability Workshops	Workshop	✅ Strong fit
EMNLP / ACL Findings	Journal-tier	⚪ Possible if extended
TMLR	Rolling	✅ Great for empirical interpretability work
ArXiv	Preprint	✅ For visibility and dataset release


⸻

📈 Expected Contributions
	1.	Quantitative evidence of persona-induced output drift.
	2.	Correlation between behavioral and mechanistic changes.
	3.	A reproducible evaluation benchmark for persona safety.
	4.	Visualization toolkit linking behavior to internal mechanisms.

⸻

💬 Summary

This project will first measure how persona vectors change model outputs (accuracy, reasoning, confidence), and then trace those behavioral shifts to internal activations. By combining behavioral benchmarking and mechanistic probing, it bridges output-level effects with representation-level understanding of how personas reshape LLM reasoning.