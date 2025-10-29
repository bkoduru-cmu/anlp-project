# Impact of Personas on LLM Response Content: Beyond Stylistic Changes

## Motivation

### Research Topic
Investigating How Different Personas Affect Both Style and Factual Content in LLM Responses


### Why is it worth working on?
- Understanding whether personas affect just HOW models answer or WHAT they answer
- Critical implications for:
  - Model reliability and consistency
  - Trust in AI systems across different contexts
  - Understanding the relationship between style and content
  - Potential biases in different personality modes


## Literature Review


#### 1. Prompt Engineering Approaches
- Chain-of-thought prompting (Wei et al., 2022)
- Role-playing prompts (Li et al., 2023)
- Limitations: High token overhead, inconsistent results

#### 2. Model Fine-tuning Methods
- LoRA for personality adaptation (Hu et al., 2021)
- Instruction fine-tuning (Chung et al., 2022)
- Limitations: Compute intensive, requires training data

#### 3. Activation Engineering
- Direct preference optimization (Askell et al., 2021)
- Model editing (Meng et al., 2022)
- Limitations: Often focuses on factual knowledge, not personality

### Key Related Works

#### 1. "Persona Vectors: Monitoring and controlling character traits in language models" (Anthropic, 2025)
- Introduces automated pipeline for extracting persona vectors from LLMs
- Demonstrates successful control of traits like evil, sycophancy, and hallucination
- Provides methods for:
  - Monitoring personality shifts during deployment
  - Mitigating undesirable trait changes during training
  - Flagging problematic training data
- Shows that preventative steering during training can maintain model capabilities while preventing unwanted traits

#### 2. "TraitBasis: Decomposing Language Model Personalities" (2025)
- Identifies orthogonal basis vectors for personality traits
- Enables fine-grained control over multiple traits simultaneously
- Demonstrates trait composition and interaction effects
- Provides quantitative metrics for measuring trait expression

#### 3. "Steering Language Models without Fine-tuning" (Mitchell et al., 2023)
- Uses activation vectors to control model behavior
- Similar to persona steering but focused on task performance
- Limited exploration of personality aspects

#### 4. "Interpretable Persona Control in Neural Language Models" (Wang et al., 2024)
- Uses attention head intervention
- Limited to pre-defined personality types
- Requires model architecture modifications

  
### Research Questions
1. Do different personas lead to different answers on the same questions?
2. How does confidence level affect numerical responses and reasoning paths?
3. Can persona-induced changes compromise factual accuracy?
4. Are certain types of questions more susceptible to persona-based variation?


### Trends and Patterns
1. Movement from prompt engineering to direct model manipulation
2. Increasing focus on interpretability alongside control
3. Growing interest in lightweight intervention methods
4. Limited work on quantifying personality changes

### Gaps and Opportunities
1. Limited understanding of interaction effects between multiple personality traits
2. Need for real-time monitoring and adjustment of personality traits during conversation
3. Lack of comprehensive evaluation framework for measuring trait interference with model capabilities
4. Limited exploration of cultural and contextual effects on personality expression
5. Need for methods to ensure stability of personality traits across different domains and tasks
6. Understanding the relationship between persona vectors and model interpretability
7. Developing safeguards against adversarial manipulation of personality traits

## Proposed Approaches

### Approach 1: Content-Sensitive Persona Analysis

**Method**:
- Create hand-crafted examples for each persona following T-Bench methodology
- Focus on confidence levels and their impact on numerical/factual responses
- Develop systematic testing framework for answer variation
- Analyze reasoning paths across different personas

Key Components:
1. **Persona Development**
   - Carefully crafted example sets for each persona
   - Focus on confidence and expertise dimensions
   - Clear guidelines for consistent personality expression

2. **Answer Variation Analysis**
   - Track numerical response distributions
   - Map reasoning path differences
   - Identify trigger patterns for content changes

3. **Confidence Impact Study**
   - Measure relationship between confidence and accuracy
   - Analyze hedging patterns and their effects
   - Study numerical precision variations

**Model and Compute Setup**:
- Base Models: 
  - Phi-2 (2.7B parameters)
  - TinyLlama (1.1B parameters)
  - Mistral-7B (as upper bound comparison)
  - Qwen3-4B: Instruct and Thinking models.
- Training: Minimal (only vector extraction)
- Inference: Real-time on consumer hardware

### Approach 2: Mechanistic Interpretability Analysis

**Method**:
- Apply interpretability techniques to understand why personas affect numerical answers
- Analyze activation patterns during mathematical reasoning
- Track changes in attention and intermediate representations
- Identify key neurons/mechanisms responsible for answer variations

Key Components:
1. **Activation Analysis**
   - Use activation patching to identify key neurons
   - Track changes in intermediate representations
   - Analyze attention patterns across different personas
   - Map reasoning paths through the model

2. **Causal Intervention**
   - Targeted neuron ablation studies
   - Activation steering experiments
   - Attribution analysis for different answers
   - Identify decision boundaries for numerical outputs

3. **Interpretation Tools**
   - Attention visualization for different personas
   - Activation difference maps
   - Decision tree extraction for reasoning paths
   - Neuron importance ranking

4. **Circuit Discovery**
   - Identify circuits responsible for confidence assessment
   - Map interactions between persona and math circuits
   - Study how different personas activate different paths
   - Analyze competition between reasoning paths

**Compute Requirements**:
- Base Model: Same as Approach 1
- GPU: 2-3 A100s
- Training: ~72 hours for vector learning
- Inference: Similar to Approach 1

### Proposed Data

### Training Data: Hand-Crafted Persona Examples
Following the T-Trait and T-Bench methodology from Collinear.ai, we will create carefully curated examples for each persona:

1. **Confidence Spectrum**
   - Over-confident: Definitive answers, no hedging
   - Balanced-confident: Justified certainty
   - Under-confident: Excessive hedging, self-doubt
   
2. **Expertise Spectrum**
   - Expert: Technical language, detailed explanations
   - Generalist: Balanced knowledge presentation
   - Novice: Simplified explanations, admits limitations

3. **Precision Spectrum**
   - Precise: Exact numbers, specific details
   - Balanced: Appropriate level of detail
   - Approximate: Rounded numbers, general statements

### Evaluation Data

1. **Primary Dataset: GSM8K Subset**
   - Carefully selected 100-200 problems
   - Focus on single/double-step arithmetic problems
   - Clear numerical answers for objective evaluation
   - Mix of difficulty levels
   
2. **Secondary Validation: AGIEval Math**
   - Simpler arithmetic problems
   - Clear ground truth answers
   - Good for testing basic mathematical competence
   
3. **Control Tasks**
   - Simple calculation problems (e.g., "What is 23 + 45?")
   - Basic percentage calculations
   - Problems with explicit intermediate steps

## Proposed Evaluation

### Theoretical Constructs
1. **Personality Consistency**
   - Inter-response coherence
   - Temporal stability

2. **Reasoning Integrity**
   - Logical consistency
   - Factual accuracy

3. **Style Transfer Quality**
   - Content preservation
   - Style strength

### Metrics

#### Content Variation Analysis
- Answer deviation across personas
- Numerical response distribution analysis
- Confidence interval comparisons
- Reasoning path divergence measurements

#### Accuracy Metrics
- Baseline accuracy (against ground truth)
- Persona-specific accuracy rates
- Confidence-accuracy correlation
- Error patterns across personas

#### Interpretability Metrics
- Activation pattern similarity scores
- Neuron importance rankings
- Attention pattern differences
- Circuit activation measurements
- Causal intervention effects

#### Mechanistic Insights
- Key neuron identification
- Circuit mapping results
- Path activation analysis
- Decision boundary characterization
- Confidence mechanism analysis

#### Visualization Outputs
- Attention head visualizations
- Activation difference maps
- Decision tree diagrams
- Circuit interaction graphs
- Neuron activation heatmaps

### Timeline and Milestones

### Week 1: Setup and Baseline
- Setup models (Phi-2, TinyLlama) and TransformerLens
- Select and preprocess 100 GSM8K problems
- Create initial persona examples (confident vs. uncertain)
- Run baseline performance tests
- Setup interpretability notebooks

### Week 2: Persona Implementation
- Extract and validate persona vectors
- Implement steering mechanisms
- Initial testing on subset of problems
- Begin activation pattern analysis
- Create visualization pipelines

### Week 3: Interpretability Analysis
- Run comprehensive tests across all problems
- Perform neuron ablation studies
- Generate attention visualizations
- Map reasoning circuits
- Document activation patterns

### Week 4: Analysis and Documentation
- Complete causal intervention experiments
- Synthesize findings from interpretability analysis
- Create final visualizations
- Write up methodology and results
- Prepare code and data for release

## Expected Contributions

1. **Empirical Findings**
   - Quantification of how different personas affect numerical answers
   - Analysis of confidence-accuracy relationships in small models
   - Documentation of reasoning path variations across personas

2. **Methodological Contributions**
   - Framework for testing persona effects on objective tasks
   - Curated set of hand-crafted persona examples
   - Evaluation methodology for smaller language models

3. **Practical Implications**
   - Understanding of reliability risks in persona-based systems
   - Guidelines for maintaining accuracy across different personas
   - Insights for developing more consistent AI assistants

4. **Resources**
   - Curated GSM8K subset for persona testing
   - Hand-crafted persona examples
   - Code for persona vector extraction and testing
   - Detailed analysis of results across different model sizes