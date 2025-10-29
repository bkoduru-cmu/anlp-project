"""
Prepare and preprocess GSM8K dataset for persona testing.
"""
import json
import random
from pathlib import Path
from typing import List, Dict

import datasets

def load_gsm8k_subset(num_problems: int = 100, seed: int = 42) -> List[Dict]:
    """
    Load and sample a subset of GSM8K problems.
    
    Args:
        num_problems: Number of problems to sample
        seed: Random seed for reproducibility
    
    Returns:
        List of selected problems with their solutions
    """
    # Load GSM8K dataset
    dataset = datasets.load_dataset("gsm8k", "main")
    
    # Sample problems
    random.seed(seed)
    problems = []
    
    for item in random.sample(list(dataset["train"]), num_problems):
        # Extract numerical answer from solution
        solution_lines = item["solution"].split("\n")
        final_answer = solution_lines[-1].split("#### ")[-1]
        
        problems.append({
            "question": item["question"],
            "solution": item["solution"],
            "answer": float(final_answer),
            "steps": solution_lines[:-1]
        })
    
    return problems

def save_problems(problems: List[Dict], output_dir: Path):
    """Save selected problems to JSON file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / "gsm8k_subset.json", "w") as f:
        json.dump(problems, f, indent=2)

def main():
    base_dir = Path(__file__).parent.parent.parent
    data_dir = base_dir / "data" / "math_problems"
    
    # Load and save problems
    problems = load_gsm8k_subset(num_problems=100)
    save_problems(problems, data_dir)

if __name__ == "__main__":
    main()