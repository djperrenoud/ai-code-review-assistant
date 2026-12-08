"""
Load and filter the ronantakizawa/github-codereview dataset down to a
Python-only subset with both positive (flagged issue) and negative (clean
code, no issues) examples, for fine-tuning a code review model.
"""

from datasets import load_dataset

DATASET_NAME = "ronantakizawa/github-codereview"
LANGUAGE = "Python"
MIN_QUALITY_SCORE = 0.5
N_POSITIVE = 3000
N_NEGATIVE = 1000
SEED = 17


def load_filtered_dataset(
    language=LANGUAGE,
    min_quality=MIN_QUALITY_SCORE,
    n_positive=N_POSITIVE,
    n_negative=N_NEGATIVE,
    seed=SEED,
):
    """
    Load the full dataset, filter to a single language and minimum quality
    score, then take a stratified subset preserving both positive (flagged
    issue) and negative (clean, no issues) examples.
    """
    full_dataset = load_dataset(DATASET_NAME)
    train = full_dataset["train"]

    language_filtered = train.filter(lambda x: x["language"] == language)
    quality_filtered = language_filtered.filter(lambda x: x["quality_score"] >= min_quality)

    positives = quality_filtered.filter(lambda x: not x["is_negative"])
    negatives = quality_filtered.filter(lambda x: x["is_negative"])

    positives = positives.shuffle(seed=seed).select(range(min(n_positive, len(positives))))
    negatives = negatives.shuffle(seed=seed).select(range(min(n_negative, len(negatives))))

    return positives, negatives


if __name__ == "__main__":  # pragma: no cover
    positives, negatives = load_filtered_dataset()
    print(f"Positive examples (flagged issues): {len(positives)}")
    print(f"Negative examples (clean code): {len(negatives)}")
    print("\nSample positive example:")
    print(positives[0])
    print("\nSample negative example:")
    print(negatives[0])