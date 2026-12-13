"""
One-off diagnostic: figure out what is_negative actually means in the
dataset. If "negative" diffs still carry substantive reviewer comments,
then expecting the model to say "No issues found." on them is asking it
to predict what a human happened to write, not a property of the code.

CPU only. Run with:
    uv run modal run src/check_negatives.py
"""

import modal

app = modal.App("code-review-negatives-check")

image = modal.Image.debian_slim(python_version="3.12").pip_install("datasets")

DIFF_PREVIEW_CHARS = 700


@app.function(image=image, timeout=900)
def check():
    from collections import Counter

    from datasets import load_dataset

    full = load_dataset("ronantakizawa/github-codereview")
    test = full["test"]

    python_only = test.filter(lambda x: x["language"] == "Python")
    filtered = python_only.filter(lambda x: x["quality_score"] >= 0.5)

    negatives = filtered.filter(lambda x: x["is_negative"])
    positives = filtered.filter(lambda x: not x["is_negative"])

    print("=" * 72)
    print("COUNTS (test split, Python, quality_score >= 0.5)")
    print("=" * 72)
    print(f"  negatives : {len(negatives)}")
    print(f"  positives : {len(positives)}")

    print()
    print("=" * 72)
    print("comment_type DISTRIBUTION")
    print("=" * 72)
    print("  negatives :", Counter(negatives["comment_type"]).most_common())
    print("  positives :", Counter(positives["comment_type"]).most_common())

    print()
    print("=" * 72)
    print("DO NEGATIVES CARRY A REVIEWER COMMENT AT ALL?")
    print("=" * 72)
    empty = sum(1 for c in negatives["reviewer_comment"] if not (c or "").strip())
    print(f"  negatives with an empty reviewer_comment : {empty} / {len(negatives)}")
    lengths = sorted(len((c or "").strip()) for c in negatives["reviewer_comment"])
    if lengths:
        print(f"  reviewer_comment length  min={lengths[0]}  "
              f"median={lengths[len(lengths) // 2]}  max={lengths[-1]}")

    print()
    print("=" * 72)
    print("10 NEGATIVE EXAMPLES IN FULL")
    print("=" * 72)
    for i, row in enumerate(negatives.shuffle(seed=42).select(range(min(10, len(negatives)))), start=1):
        print()
        print(f"--- NEGATIVE {i} " + "-" * 50)
        print(f"  file_path     : {row['file_path']}")
        print(f"  quality_score : {row['quality_score']}")
        print(f"  comment_type  : {row['comment_type']}")
        print(f"  reviewer_comment:")
        print(f"      {(row['reviewer_comment'] or '').strip()[:600]}")
        print(f"  diff_context (first {DIFF_PREVIEW_CHARS} chars):")
        for line in (row["diff_context"] or "")[:DIFF_PREVIEW_CHARS].splitlines():
            print(f"      {line}")

    print()
    print("=" * 72)
    print("3 POSITIVE EXAMPLES, FOR CONTRAST")
    print("=" * 72)
    for i, row in enumerate(positives.shuffle(seed=42).select(range(min(3, len(positives)))), start=1):
        print()
        print(f"--- POSITIVE {i} " + "-" * 50)
        print(f"  file_path     : {row['file_path']}")
        print(f"  comment_type  : {row['comment_type']}")
        print(f"  reviewer_comment:")
        print(f"      {(row['reviewer_comment'] or '').strip()[:600]}")


@app.local_entrypoint()
def main():
    check.remote()