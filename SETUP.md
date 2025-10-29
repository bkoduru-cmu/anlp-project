# Project Setup Guide

This guide will help you set up and run the persona steering analysis project.

## Prerequisites

- Python 3.9 or higher
- CUDA-capable GPU (recommended)
- Git
- Conda (Miniconda or Anaconda)

## Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd <repository-name>
```

2. **Create and activate the conda environment**
```bash
conda env create -f environment.yml
conda activate persona-steering
```

## Project Structure

```
.
├── data/
│   ├── math_problems/      # GSM8K problem subset
│   ├── persona_vectors/    # Extracted persona vectors
│   ├── results/           # Analysis results
│   └── interpretability/  # Visualization outputs
├── src/
│   ├── data/             # Data preparation scripts
│   ├── personas/         # Persona vector extraction
│   ├── analysis/         # Persona application and analysis
│   └── interpretability/ # Mechanistic analysis
├── environment.yml       # Conda environment specification
└── main.py              # Main execution script
```

## Running the Analysis

### 1. Basic Usage

To run the complete analysis pipeline with default settings:
```bash
python src/main.py
```

This will:
- Sample 100 problems from GSM8K
- Extract persona vectors for confident and uncertain personalities
- Apply personas to solve problems
- Perform interpretability analysis
- Generate visualizations

### 2. Custom Configuration

You can customize the analysis using command-line arguments:

```bash
python src/main.py \
    --model_name microsoft/phi-2 \
    --num_problems 100 \
    --num_interpret 10
```

Parameters:
- `--model_name`: Which model to use (default: microsoft/phi-2)
- `--num_problems`: Number of GSM8K problems to analyze (default: 100)
- `--num_interpret`: Number of problems for detailed interpretability analysis (default: 10)

### 3. Running Individual Components

You can also run individual components separately:

1. **Data Preparation**
```bash
python src/data/prepare_gsm8k.py
```

2. **Persona Vector Extraction**
```bash
python src/personas/extract_vectors.py
```

3. **Persona Application Analysis**
```bash
python src/analysis/apply_personas.py
```

4. **Interpretability Analysis**
```bash
python src/interpretability/analyze_mechanisms.py
```

## Output Structure

After running the analysis, you'll find the following outputs:

1. **Math Problems** (`data/math_problems/`)
   - `gsm8k_subset.json`: Selected problems with solutions

2. **Persona Vectors** (`data/persona_vectors/`)
   - `confident_vector.pt`: Extracted confident persona vector
   - `uncertain_vector.pt`: Extracted uncertain persona vector

3. **Analysis Results** (`data/results/`)
   - `persona_analysis.json`: Detailed analysis of persona effects

4. **Interpretability** (`data/interpretability/`)
   - Attention pattern visualizations
   - Neuron importance analysis
   - Per-problem analysis folders

## Monitoring Progress

- The main script provides progress logging
- Check the terminal output for status updates
- Results are saved incrementally, so you can inspect partial results

## Common Issues and Solutions

1. **CUDA Out of Memory**
   - Reduce `num_problems`
   - Use a smaller model
   - Process problems in batches

2. **Slow Performance**
   - Ensure you're using GPU acceleration
   - Reduce the number of interpretation samples
   - Use a smaller model

3. **Missing Dependencies**
   - Run `conda env update -f environment.yml`
   - Check CUDA/PyTorch compatibility

## Extending the Analysis

To add new personas:
1. Edit `src/personas/extract_vectors.py`
2. Add new example statements in the `personas` dictionary
3. Rerun the analysis

To add new interpretability metrics:
1. Edit `src/interpretability/analyze_mechanisms.py`
2. Add new analysis methods to `PersonaInterpreter` class
3. Update visualization code as needed

## Getting Help

If you encounter any issues:
1. Check the logs in the terminal output
2. Verify your environment setup
3. Ensure all data files are in the correct locations
4. Check GPU memory usage
5. Try running with a smaller subset of problems first