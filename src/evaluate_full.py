"""
Scaled-up evaluation: 50 positive + 50 negative held-out examples, run
through the full production pipeline (review_diff), to get a tighter
confidence interval than the original 20-example eval.

Points at the v4 adapter. Results are written to eval_results_v4.json so
the v3 baseline stays intact for comparison.

Each example is wrapped in a try/except so a single generation failure
(e.g. the structuring step running out of token budget on an unusually
long review) logs an error and is recorded as incorrect, rather than
crashing the entire batch and losing all prior progress.
"""

import json

import modal

app = modal.App("code-review-eval-full")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers",
        "datasets",
        "peft",
        "bitsandbytes",
        "accelerate",
        "outlines",
        "chromadb",
        "sentence-transformers",
    )
    .add_local_python_source("src")
)

adapter_volume = modal.Volume.from_name("code-review-adapter-v4", create_if_missing=False)
chroma_volume = modal.Volume.from_name("code-review-chroma", create_if_missing=True)

ADAPTER_DIR = "/adapter"
CHROMA_DIR = "/chroma_db"

N_POSITIVE_EVAL = 50
N_NEGATIVE_EVAL = 50

RESULTS_PATH = "eval_results_v4.json"


@app.function(
    gpu="A10G",
    image=image,
    volumes={ADAPTER_DIR: adapter_volume, CHROMA_DIR: chroma_volume},
    timeout=5400,
)
def run_full_evaluation():
    import outlines
    from datasets import load_dataset

    from src.pipeline import load_knowledge_base_collection, load_model_and_adapter, review_diff

    print("Loading held-out test examples...")
    full_dataset = load_dataset("ronantakizawa/github-codereview")
    test_split = full_dataset["test"]
    language_filtered = test_split.filter(lambda x: x["language"] == "Python")
    quality_filtered = language_filtered.filter(lambda x: x["quality_score"] >= 0.5)

    positive_rows = (
        quality_filtered.filter(lambda x: not x["is_negative"]).shuffle(seed=42).select(range(N_POSITIVE_EVAL))
    )
    negative_rows = (
        quality_filtered.filter(lambda x: x["is_negative"]).shuffle(seed=42).select(range(N_NEGATIVE_EVAL))
    )

    print("Loading model, adapter, and knowledge base...")
    base_model, model, tokenizer = load_model_and_adapter()
    outlines_model = outlines.from_transformers(base_model, tokenizer)
    collection = load_knowledge_base_collection()

    results = []

    print(f"\n--- Evaluating {len(positive_rows)} positive examples ---")
    for i, row in enumerate(positive_rows):
        try:
            result = review_diff(
                base_model, model, tokenizer, outlines_model, collection, row["file_path"], row["diff_context"]
            )
        except Exception as e:
            print(f"[{i + 1}/{N_POSITIVE_EVAL}] {row['file_path']} - ERROR: {e}")
            results.append({
                "category": "positive", "file_path": row["file_path"],
                "expected_comment": row["reviewer_comment"], "error": str(e), "correct": False,
            })
            continue

        has_issues = len(result["structured"]["issues"]) > 0
        correct = has_issues
        print(f"[{i + 1}/{N_POSITIVE_EVAL}] {row['file_path']} - {'OK' if correct else 'MISS'}")
        if not correct:
            print(f"  expected: {row['reviewer_comment'][:200]}")
            print(f"  got review_text: {result['review_text'][:200]}")
            print(f"  got structured: {result['structured']}")

        results.append({
            "category": "positive", "file_path": row["file_path"],
            "expected_comment": row["reviewer_comment"], "review_text": result["review_text"],
            "structured": result["structured"], "correct": correct,
        })

    print(f"\n--- Evaluating {len(negative_rows)} negative examples ---")
    for i, row in enumerate(negative_rows):
        try:
            result = review_diff(
                base_model, model, tokenizer, outlines_model, collection, row["file_path"], row["diff_context"]
            )
        except Exception as e:
            print(f"[{i + 1}/{N_NEGATIVE_EVAL}] {row['file_path']} - ERROR: {e}")
            results.append({
                "category": "negative", "file_path": row["file_path"],
                "expected_comment": row["reviewer_comment"], "error": str(e), "correct": False,
            })
            continue

        has_issues = len(result["structured"]["issues"]) > 0
        correct = not has_issues
        print(f"[{i + 1}/{N_NEGATIVE_EVAL}] {row['file_path']} - {'OK' if correct else 'MISS'}")
        if not correct:
            print(f"  got review_text: {result['review_text'][:200]}")
            print(f"  got structured: {result['structured']}")

        results.append({
            "category": "negative", "file_path": row["file_path"],
            "expected_comment": row["reviewer_comment"], "review_text": result["review_text"],
            "structured": result["structured"], "correct": correct,
        })

    n_correct = sum(r["correct"] for r in results)
    n_total = len(results)
    n_errors = sum(1 for r in results if "error" in r)
    n_pos_correct = sum(r["correct"] for r in results if r["category"] == "positive")
    n_neg_correct = sum(r["correct"] for r in results if r["category"] == "negative")

    print(f"\n=== POSITIVES: {n_pos_correct}/{N_POSITIVE_EVAL} ({100 * n_pos_correct / N_POSITIVE_EVAL:.0f}%) ===")
    print(f"=== NEGATIVES: {n_neg_correct}/{N_NEGATIVE_EVAL} ({100 * n_neg_correct / N_NEGATIVE_EVAL:.0f}%) ===")
    print(f"=== FINAL: {n_correct}/{n_total} correct ({100 * n_correct / n_total:.1f}%), {n_errors} errors ===")

    return results


@app.local_entrypoint()
def main():
    results = run_full_evaluation.remote()
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {len(results)} results to {RESULTS_PATH}")