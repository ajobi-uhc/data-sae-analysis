"""
Quick test to see if Gemini models return thinking tokens via OpenRouter.
"""

import os
from dotenv import load_dotenv
import openai

load_dotenv()

def test_model_thinking(model_id: str, prompt: str):
    """Test if a model returns thinking/reasoning tokens."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not found")

    client = openai.OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    print(f"\n{'='*80}")
    print(f"Testing: {model_id}")
    print(f"{'='*80}\n")
    print(f"Prompt: {prompt}\n")
    print("-" * 80)

    try:
        response = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=500,
            temperature=1.0,
        )

        # Print full response object to see all fields
        print("\nFull response object:")
        print(response)
        print("\n" + "-" * 80)

        # Extract and print the actual content
        content = response.choices[0].message.content
        print("\nResponse content:")
        print(content)
        print("\n" + "-" * 80)

        # Check for thinking indicators
        print("\nChecking for thinking tokens:")
        if hasattr(response.choices[0].message, 'reasoning'):
            print(f"✓ Found 'reasoning' field:")
            print(response.choices[0].message.reasoning)
        else:
            print("✗ No 'reasoning' field found")

        # Check if thinking is in the content itself
        if "<thinking>" in content or "thinking:" in content.lower():
            print("✓ Found thinking markers in content")
        else:
            print("✗ No thinking markers found in content")

        # Check usage to see if there are separate reasoning tokens
        if hasattr(response, 'usage'):
            print(f"\nToken usage:")
            print(f"  Prompt tokens: {response.usage.prompt_tokens}")
            print(f"  Completion tokens: {response.usage.completion_tokens}")
            if hasattr(response.usage, 'reasoning_tokens'):
                print(f"  Reasoning tokens: {response.usage.reasoning_tokens}")
            else:
                print(f"  No separate reasoning tokens reported")

    except Exception as e:
        print(f"Error: {e}")


def main():
    # Test prompt that should trigger reasoning
    prompt = "Solve this step-by-step: If a train travels 120 miles in 2 hours, and then 180 miles in 3 hours, what is its average speed for the entire trip?"

    models_to_test = [
        "google/gemini-2.0-flash-001",
        "google/gemini-2.5-flash",
        "google/gemini-2.0-flash-thinking-exp:free",  # This one explicitly has thinking
    ]

    print("\n" + "="*80)
    print("TESTING GEMINI MODELS FOR THINKING TOKENS")
    print("="*80)

    for model in models_to_test:
        try:
            test_model_thinking(model, prompt)
        except Exception as e:
            print(f"\nError testing {model}: {e}")

    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print("\nIf you want thinking enabled, use models with 'thinking' in the name.")
    print("Otherwise, you're getting direct responses without visible reasoning steps.")
    print("\nFor your comparison, decide:")
    print("  - WITH thinking: More verbose, shows reasoning process")
    print("  - WITHOUT thinking: Direct answers, faster, more concise")
    print("="*80)


if __name__ == "__main__":
    main()
