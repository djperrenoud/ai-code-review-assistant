"""
One-off diagnostic: how many high-value (bug/security/performance/refactor)
positive examples actually exist in the TRAIN split, and what they look like.
Determines whether v4 can filter hard on comment_type or needs synthetic
examples to fill the gap.

CPU only. Run with:
    uv run modal run src/check_train_split.py
"""

import modal

app = modal.App("code-review-train-split-check")

image = modal.Image.debian_slim(python_version="3.12").pip_install("datasets")

HIGH_VALUE = {"bug", "security", "performance", "refactor"}
DIFF_PREVIEW_CHARS = 500


@app.function(image=image, timeout=900)
def check():
    from collections import Counter

    from datasets import load_dataset

    train = load_dataset("ronantakizawa/github-codereview")["train"]
    print(f"train rows (all languages)        : {len(train)}")

    python_only = train.filter(lambda x: x["language"] == "Python")
    print(f"after language == Python          : {len(python_only)}")

    for threshold in (0.5, 0.8):
        filtered = python_only.filter(lambda x: x["quality_score"] >= threshold)
        negatives = filtered.filter(lambda x: x["is_negative"])
        positives = filtered.filter(lambda x: not x["is_negative"])
        counts = Counter(positives["comment_type"])
        high_value = sum(counts[c] for c in HIGH_VALUE)

        print()
        print("=" * 72)
        print(f"quality_score >= {threshold}")
        print("=" * 72)
        print(f"  total      : {len(filtered)}")
        print(f"  negatives  : {len(negatives)}")
        print(f"  positives  : {len(positives)}")
        print()
        for comment_type, n in counts.most_common():
            marker = "  <-- high value" if comment_type in HIGH_VALUE else ""
            print(f"    {comment_type:<14} {n:>6}{marker}")
        print()
        print(f"  HIGH VALUE TOTAL (bug/security/performance/refactor): {high_value}")

    # Sample the categories we'd actually want to train on.
    best = python_only.filter(lambda x: x["quality_score"] >= 0.8 and not x["is_negative"])

    for category in ("security", "bug"):
        subset = best.filter(lambda x: x["comment_type"] == category)
        print()
        print("=" * 72)
        print(f"3 SAMPLE '{category}' EXAMPLES (quality >= 0.8)   [pool size: {len(subset)}]")
        print("=" * 72)
        for i, row in enumerate(subset.shuffle(seed=42).select(range(min(3, len(subset)))), start=1):
            print()
            print(f"--- {category.upper()} {i} " + "-" * 45)
            print(f"  file_path : {row['file_path']}")
            print(f"  comment   :")
            print(f"      {(row['reviewer_comment'] or '').strip()[:500]}")
            print(f"  diff (first {DIFF_PREVIEW_CHARS} chars):")
            for line in (row["diff_context"] or "")[:DIFF_PREVIEW_CHARS].splitlines():
                print(f"      {line}")


@app.local_entrypoint()
def main():
    check.remote()