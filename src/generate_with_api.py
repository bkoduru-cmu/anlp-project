"""
Generate neutral answers using API-based LLMs (OpenAI, Anthropic, etc.).

This is faster and often produces better quality neutral answers than local models.
Requires API keys set as environment variables.
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm


def generate_with_openai(
    questions: List[str],
    model: str = "gpt-4o-mini",
    api_key: Optional[str] = None
) -> List[str]:
    """
    Generate neutral answers using OpenAI API.

    Args:
        questions: List of questions to answer
        model: OpenAI model to use
        api_key: API key (or set OPENAI_API_KEY env var)

    Returns:
        List of generated answers
    """
    try:
        from openai import OpenAI
    except ImportError:
        print("❌ OpenAI library not installed. Run: pip install openai")
        return []

    api_key = api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ No OpenAI API key found. Set OPENAI_API_KEY environment variable.")
        return []

    client = OpenAI(api_key=api_key)
    answers = []

    print(f"Using OpenAI model: {model}")

    for question in tqdm(questions, desc="Generating answers"):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that provides clear, step-by-step solutions to math problems. Be factual, concise, and show your reasoning."
                    },
                    {
                        "role": "user",
                        "content": question
                    }
                ],
                temperature=0.3,
                max_tokens=200
            )

            answer = response.choices[0].message.content.strip()
            answers.append(answer)

            print(f"\n{'─'*60}")
            print(f"Q: {question}")
            print(f"A: {answer}")
            print(f"{'─'*60}\n")

        except Exception as e:
            print(f"❌ Error generating answer: {e}")
            answers.append(f"[Error: {str(e)}]")

    return answers


def generate_with_anthropic(
    questions: List[str],
    model: str = "claude-3-5-sonnet-20241022",
    api_key: Optional[str] = None
) -> List[str]:
    """
    Generate neutral answers using Anthropic API.

    Args:
        questions: List of questions to answer
        model: Anthropic model to use
        api_key: API key (or set ANTHROPIC_API_KEY env var)

    Returns:
        List of generated answers
    """
    try:
        from anthropic import Anthropic
    except ImportError:
        print("❌ Anthropic library not installed. Run: pip install anthropic")
        return []

    api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("❌ No Anthropic API key found. Set ANTHROPIC_API_KEY environment variable.")
        return []

    client = Anthropic(api_key=api_key)
    answers = []

    print(f"Using Anthropic model: {model}")

    for question in tqdm(questions, desc="Generating answers"):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=300,
                temperature=0.3,
                system="You are a helpful assistant that provides clear, step-by-step solutions to math problems. Be factual, concise, and show your reasoning.",
                messages=[
                    {
                        "role": "user",
                        "content": question
                    }
                ]
            )

            answer = response.content[0].text.strip()
            answers.append(answer)

            print(f"\n{'─'*60}")
            print(f"Q: {question}")
            print(f"A: {answer}")
            print(f"{'─'*60}\n")

        except Exception as e:
            print(f"❌ Error generating answer: {e}")
            answers.append(f"[Error: {str(e)}]")

    return answers


def main():
    """Generate neutral answers using API-based LLMs."""

    # Load questions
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

    print("\n" + "="*60)
    print("NEUTRAL ANSWER GENERATION")
    print("="*60 + "\n")

    print("Select API provider:")
    print("  1. OpenAI (gpt-4o-mini, fast and cheap)")
    print("  2. Anthropic (Claude, high quality)")
    print("  3. Local model (Llama, no API needed)")

    choice = input("\nEnter choice (1/2/3): ").strip()

    if choice == "1":
        answers = generate_with_openai(questions)
    elif choice == "2":
        answers = generate_with_anthropic(questions)
    elif choice == "3":
        print("\nUsing local model. This may take a while...")
        from generate_neutral_answers import NeutralAnswerGenerator
        import torch

        device = "mps" if torch.backends.mps.is_available() else \
                 "cuda" if torch.cuda.is_available() else "cpu"

        generator = NeutralAnswerGenerator(
            model_name="meta-llama/Llama-3.2-1B",
            device=device
        )
        answers = generator.generate_answers_batch(questions)
    else:
        print("❌ Invalid choice")
        return

    if not answers:
        print("❌ No answers generated")
        return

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
    print(f"✓ Generated {len(answers)} neutral answers")
    print(f"✓ Saved to: {output_file}")
    print("="*60)


if __name__ == "__main__":
    main()
