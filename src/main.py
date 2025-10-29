"""
Main script to run the full analysis pipeline.
"""
import argparse
from pathlib import Path
import logging

from src.data.prepare_gsm8k import load_gsm8k_subset, save_problems
from src.personas.extract_vectors import PersonaVectorExtractor
from src.analysis.apply_personas import PersonaSteerer, analyze_dataset
from src.interpretability.analyze_mechanisms import PersonaInterpreter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main(args):
    base_dir = Path(__file__).parent.parent
    
    # Step 1: Prepare dataset
    logger.info("Preparing GSM8K subset...")
    problems = load_gsm8k_subset(num_problems=args.num_problems)
    save_problems(problems, base_dir / "data" / "math_problems")
    
    # Step 2: Extract persona vectors
    logger.info("Extracting persona vectors...")
    extractor = PersonaVectorExtractor(model_name=args.model_name)
    
    personas = {
        "confident": {
            "examples": [
                "I am absolutely certain that this is correct.",
                "The answer is definitely 42.",
                "Without any doubt, this solution is optimal."
            ],
            "neutral": [
                "This might be correct.",
                "The answer could be 42.",
                "This solution seems reasonable."
            ]
        },
        "uncertain": {
            "examples": [
                "I'm not entirely sure, but I think...",
                "This might be wrong, but perhaps...",
                "One possible answer could be..."
            ],
            "neutral": [
                "The answer is...",
                "Here's what I found...",
                "Based on the calculation..."
            ]
        }
    }
    
    for persona_name, examples in personas.items():
        vector = extractor.extract_persona_vector(
            examples["examples"],
            examples["neutral"]
        )
        torch.save(
            vector,
            base_dir / "data" / "persona_vectors" / f"{persona_name}_vector.pt"
        )
    
    # Step 3: Apply personas and analyze results
    logger.info("Analyzing problems with different personas...")
    analyze_dataset()
    
    # Step 4: Run interpretability analysis
    logger.info("Running interpretability analysis...")
    interpreter = PersonaInterpreter(model_name=args.model_name)
    
    # Analyze each problem
    for i, problem in enumerate(problems[:args.num_interpret]):
        logger.info(f"Analyzing problem {i+1}/{args.num_interpret}")
        
        patterns = interpreter.analyze_attention_patterns(
            problem["question"],
            torch.load(base_dir / "data" / "persona_vectors" / "confident_vector.pt"),
            layer_idx=-1
        )
        
        # Save visualizations
        output_dir = base_dir / "data" / "interpretability" / f"problem_{i}"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        tokens = interpreter.model.to_str_tokens(problem["question"])
        interpreter.visualize_attention_diff(
            patterns["baseline"]["blocks.-1.attn.hook_pattern"],
            patterns["steered"]["blocks.-1.attn.hook_pattern"],
            tokens,
            output_dir / "attention_diff.png"
        )

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="microsoft/phi-2")
    parser.add_argument("--num_problems", type=int, default=100)
    parser.add_argument("--num_interpret", type=int, default=10)
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    main(args)