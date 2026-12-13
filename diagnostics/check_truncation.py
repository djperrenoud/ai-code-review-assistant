"""
One-off diagnostic: prove or disprove the character-offset slicing bug in
generate_review, without needing a GPU or the adapter.

Run with:
    uv run modal run src/check_truncation.py
"""

import modal

app = modal.App("code-review-truncation-check")

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "transformers",
    "torch",
).add_local_python_source("src")

MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"


@app.function(image=image, timeout=600)
def check():
    from transformers import AutoTokenizer

    from src.pipeline import REVIEW_PROMPT_TEMPLATE

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    # A diff long enough to push the prompt past max_length=1200.
    long_diff = "\n".join(
        f"+    some_variable_{i} = compute_something(argument_{i}, other_argument_{i})"
        for i in range(300)
    )

    for label, diff in [("SHORT DIFF", "+def f():\n+    return 1"), ("LONG DIFF", long_diff)]:
        prompt = REVIEW_PROMPT_TEMPLATE.format(
            retrieved_context="- [Injection]: some guideline text here.",
            file_path="src/example.py",
            diff_context=diff,
        )

        untruncated = tokenizer(prompt)["input_ids"]
        truncated = tokenizer(prompt, truncation=True, max_length=1200)["input_ids"]
        decoded_prompt = tokenizer.decode(truncated, skip_special_tokens=True)

        # Simulate what generate() + decode() produces.
        fake_review = "The user input is concatenated directly into a SQL query, which is an injection risk."
        decoded_full = decoded_prompt + fake_review

        survived = decoded_full[len(prompt):]

        print("=" * 70)
        print(label)
        print("=" * 70)
        print(f"  prompt characters              : {len(prompt)}")
        print(f"  prompt tokens (untruncated)    : {len(untruncated)}")
        print(f"  prompt tokens (after truncate) : {len(truncated)}")
        print(f"  decoded prompt characters      : {len(decoded_prompt)}")
        print(f"  overshoot (chars eaten)        : {len(prompt) - len(decoded_prompt)}")
        print()
        print(f"  review the model 'generated'   : {fake_review!r}")
        print(f"  what [len(prompt):] survives   : {survived!r}")
        print()


@app.local_entrypoint()
def main():
    check.remote()