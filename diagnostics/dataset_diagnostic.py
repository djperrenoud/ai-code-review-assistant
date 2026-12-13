"""
Dataset diagnostic: quantify two suspected quality issues in the training
data - (1) how much of it is non-application-code Python (build/config
files), and (2) how often reviewer comments reference things outside
the visible diff (URLs, cross-file/cross-repo references).
"""

import modal

app = modal.App("dataset-diagnostic")

image = modal.Image.debian_slim().pip_install("datasets")


@app.function(image=image, timeout=600)
def diagnose():
    import re
    from datasets import load_dataset

    full_dataset = load_dataset("ronantakizawa/github-codereview")
    train_split = full_dataset["train"]

    language_filtered = train_split.filter(lambda x: x["language"] == "Python")
    quality_filtered = language_filtered.filter(lambda x: x["quality_score"] >= 0.5)

    positives = quality_filtered.filter(lambda x: not x["is_negative"]).shuffle(seed=17).select(range(3000))
    negatives = quality_filtered.filter(lambda x: x["is_negative"]).shuffle(seed=17).select(range(1000))

    # --- Issue 1: non-application-code file paths ---
    BUILD_CONFIG_NAMES = {
        "conanfile.py", "setup.py", "conftest.py", "manage.py",
        "wsgi.py", "asgi.py", "__main__.py",
    }
    BUILD_CONFIG_HINTS = ("cmake", "conan", "setup", "build", "config", "settings")

    def looks_like_build_config(file_path):
        name = file_path.rsplit("/", 1)[-1].lower()
        if name in BUILD_CONFIG_NAMES:
            return True
        return any(hint in file_path.lower() for hint in BUILD_CONFIG_HINTS)

    build_config_count = sum(1 for row in positives if looks_like_build_config(row["file_path"]))

    # --- Issue 2: comments that reference things outside the diff ---
    URL_PATTERN = re.compile(r"https?://")

    def references_external(comment):
        if URL_PATTERN.search(comment):
            return True
        # Heuristic: comments that mention "convention", "similar to", "like in",
        # "the other", "elsewhere" tend to point outside the diff.
        lowered = comment.lower()
        return any(phrase in lowered for phrase in (
            "similar to", "like in", "the other", "elsewhere", "as in",
            "same as", "see http", "convention",
        ))

    external_ref_count = sum(1 for row in positives if references_external(row["reviewer_comment"]))

    print(f"Sample size (positives): {len(positives)}")
    print(f"Build/config-looking file paths: {build_config_count} ({build_config_count / len(positives):.1%})")
    print(f"Comments referencing something external: {external_ref_count} ({external_ref_count / len(positives):.1%})")

    print("\nExample build/config file paths found:")
    shown = 0
    for row in positives:
        if looks_like_build_config(row["file_path"]) and shown < 5:
            print(f"  - {row['file_path']}")
            shown += 1

    print("\nExample externally-referencing comments found:")
    shown = 0
    for row in positives:
        if references_external(row["reviewer_comment"]) and shown < 5:
            print(f"  - {row['reviewer_comment'][:150]!r}")
            shown += 1


@app.local_entrypoint()
def main():
    diagnose.remote()