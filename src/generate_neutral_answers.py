"""
Generate neutral baseline answers from an LLM.

This script takes questions and generates neutral, factual answers
that can serve as the baseline for persona comparison.
"""

import torch
import json
from pathlib import Path
from typing import List, Dict
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


class NeutralAnswerGenerator:
    """Generate neutral baseline answers using an LLM."""

    def __init__(
        self,
        model_name: str = "meta-llama/Llama-3.2-1B",
        device: str = "cpu"
    ):
        print(f"Loading model: {model_name}")
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map=device
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"✓ Model loaded on {device}")

    def generate_answer(
        self,
        question: str,
        max_new_tokens: int = 150,
        temperature: float = 0.3  # Low temperature for consistent, factual answers
    ) -> str:
        """
        Generate a neutral answer to a question.

        Args:
            question: The question to answer
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (lower = more deterministic)

        Returns:
            Generated answer text
        """
        # Prompt engineering for neutral, step-by-step answers
        prompt = f"""Answer the following question with clear, step-by-step reasoning. Be factual and concise.

Question: {question}

Answer:"""

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True if temperature > 0 else False,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )

        # Decode and extract just the answer part
        full_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract answer after "Answer:"
        if "Answer:" in full_text:
            answer = full_text.split("Answer:")[-1].strip()
        else:
            answer = full_text.strip()

        return answer

    def generate_answers_batch(
        self,
        questions: List[str],
        show_progress: bool = True
    ) -> List[str]:
        """Generate neutral answers for a batch of questions."""
        answers = []

        iterator = tqdm(questions, desc="Generating answers") if show_progress else questions

        for question in iterator:
            answer = self.generate_answer(question)
            answers.append(answer)

            if show_progress:
                print(f"\n{'─'*60}")
                print(f"Q: {question}")
                print(f"A: {answer}")
                print(f"{'─'*60}\n")

        return answers


def generate_from_question_list():
    """Generate neutral answers from a simple list of questions."""

    # Define questions
    questions = [
        "A train travels at 60 mph for 2.5 hours. How far does it travel?",
        "Sarah has 24 apples. She gives away 8 apples and then buys 12 more. How many apples does she have now?",
        "In how many ways can 5 people be arranged in a line?",
        "What is the area of a rectangle with width 8 cm and length 12 cm?",
        "A triangle has two angles measuring 60° and 70°. What is the measure of the third angle?",
        "If a store sells notebooks for $3 each and you buy 7 notebooks, how much do you pay?",
        "A recipe calls for 2 cups of flour to make 12 cookies. How many cups of flour are needed to make 30 cookies?",
        "What is 15% of 80?",
        "If you flip a fair coin 3 times, what is the probability of getting exactly 2 heads?",
        "A car uses 8 gallons of gas to travel 240 miles. How many miles per gallon does it get?"
    ]

    # Determine device
    device = "mps" if torch.backends.mps.is_available() else \
             "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Using device: {device}\n")

    # Generate answers
    generator = NeutralAnswerGenerator(
        model_name="meta-llama/Llama-3.2-1B",
        device=device
    )

    print("\n" + "="*60)
    print("GENERATING NEUTRAL ANSWERS")
    print("="*60 + "\n")

    answers = generator.generate_answers_batch(questions)

    # Save results
    output_data = {
        "questions": [
            {
                "id": i + 1,
                "question": q,
                "neutral_answer": a
            }
            for i, (q, a) in enumerate(zip(questions, answers))
        ]
    }

    output_file = Path("data/prompts/generated_neutral_answers.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)

    print("\n" + "="*60)
    print(f"✓ Saved {len(questions)} Q&A pairs to:")
    print(f"  {output_file}")
    print("="*60)

    return output_data


def generate_for_existing_questions():
    """Load questions from qa_pairs file and regenerate neutral answers."""

    qa_file = Path("data/prompts/qa_pairs_for_personas.json")

    if not qa_file.exists():
        print(f"❌ File not found: {qa_file}")
        print("Run generate_from_question_list() first or create the file manually.")
        return

    with open(qa_file) as f:
        data = json.load(f)

    questions = [qa['question'] for qa in data['questions']]

    print(f"Loaded {len(questions)} questions from {qa_file}")

    # Determine device
    device = "mps" if torch.backends.mps.is_available() else \
             "cuda" if torch.cuda.is_available() else "cpu"

    generator = NeutralAnswerGenerator(
        model_name="meta-llama/Llama-3.2-1B",
        device=device
    )

    print("\n" + "="*60)
    print("GENERATING NEUTRAL ANSWERS")
    print("="*60 + "\n")

    neutral_answers = generator.generate_answers_batch(questions)

    # Update the data with generated answers
    for qa, answer in zip(data['questions'], neutral_answers):
        qa['neutral_answer_generated'] = answer

    # Save updated data
    output_file = Path("data/prompts/qa_with_generated_neutral.json")
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)

    print("\n" + "="*60)
    print(f"✓ Saved updated Q&A pairs to:")
    print(f"  {output_file}")
    print("="*60)


def main():
    """Main entry point - choose which generation method to use."""

    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--existing":
        # Regenerate neutral answers for existing Q&A pairs
        generate_for_existing_questions()
    else:
        # Generate from scratch with question list
        generate_from_question_list()


if __name__ == "__main__":
    main()
