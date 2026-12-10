"""
Evaluate the full pipeline on a batch of held-out test examples, measuring:
- On positive examples: did the pipeline produce a non-empty issues list?
  (a proxy for whether it correctly caught that there WAS something to flag)
- On negative examples: did the pipeline correctly produce an empty list?
  (a proxy for whether it correctly recognized clean code)
Prints each example's actual output for qualitative review alongside the
summary numbers.
"""

import modal

app = modal.App("code-review-evaluation")

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch",
    "transformers",
    "datasets",
    "peft",
    "bitsandbytes",
    "accelerate",
    "outlines",
    "chromadb",
    "sentence-transformers",
).add_local_python_source("src")

adapter_volume = modal.Volume.from_name("code-review-adapter-v3", create_if_missing=False)
chroma_volume = modal.Volume.from_name("code-review-chroma", create_if_missing=True)

ADAPTER_DIR = "/adapter"
CHROMA_DIR = "/chroma_db"

N_POSITIVE_EVAL = 10
N_NEGATIVE_EVAL = 10


@app.function(
    gpu="A10G",
    image=image,
    volumes={ADAPTER_DIR: adapter_volume, CHROMA_DIR: chroma_volume},
    timeout=1200,
)
def run_evaluation():
    import outlines
    from datasets import load_dataset

    from src.pipeline import load_knowledge_base_collection, load_model_and_adapter, review_diff

    print("Loading held-out test examples...")
    full_dataset = load_dataset("ronantakizawa/github-codereview")
    test_split = full_dataset["test"]
    language_filtered = test_split.filter(lambda x: x["language"] == "Python")
    quality_filtered = language_filtered.filter(lambda x: x["quality_score"] >= 0.5)

    positives = quality_filtered.filter(lambda x: not x["is_negative"]).shuffle(seed=99).select(range(N_POSITIVE_EVAL))
    negatives = quality_filtered.filter(lambda x: x["is_negative"]).shuffle(seed=99).select(range(N_NEGATIVE_EVAL))

    print("Loading model, adapter, and knowledge base...")
    base_model, model, tokenizer = load_model_and_adapter()
    outlines_model = outlines.from_transformers(base_model, tokenizer)
    collection = load_knowledge_base_collection()

    print("\n" + "=" * 80)
    print("POSITIVE EXAMPLES (should produce non-empty issues)")
    print("=" * 80)
    positive_correct = 0
    for row in positives:
        result = review_diff(
            base_model, model, tokenizer, outlines_model, collection, row["file_path"], row["diff_context"]
        )
        has_issues = len(result["structured"]["issues"]) > 0
        positive_correct += has_issues
        print(f"\nFile: {row['file_path']}")
        print(f"Expected human comment: {row['reviewer_comment'][:100]}")
        print(f"Generated review: {result['review_text'][:200]}")
        print(f"Structured: {result['structured']}")
        print(f"Flagged something: {has_issues}")

    print("\n" + "=" * 80)
    print("NEGATIVE EXAMPLES (should produce empty issues)")
    print("=" * 80)
    negative_correct = 0
    for row in negatives:
        result = review_diff(
            base_model, model, tokenizer, outlines_model, collection, row["file_path"], row["diff_context"]
        )
        is_empty = len(result["structured"]["issues"]) == 0
        negative_correct += is_empty
        print(f"\nFile: {row['file_path']}")
        print(f"Generated review: {result['review_text'][:200]}")
        print(f"Structured: {result['structured']}")
        print(f"Correctly empty: {is_empty}")

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Positive examples correctly flagged: {positive_correct}/{N_POSITIVE_EVAL}")
    print(f"Negative examples correctly left empty: {negative_correct}/{N_NEGATIVE_EVAL}")
    total_correct = positive_correct + negative_correct
    total = N_POSITIVE_EVAL + N_NEGATIVE_EVAL
    print(f"Overall: {total_correct}/{total} ({100 * total_correct / total:.1f}%)")


@app.local_entrypoint()
def main():
    run_evaluation.remote()