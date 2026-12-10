"""
Take the fine-tuned model's free-text code review and structure it into a
JSON schema using Outlines, as a separate step from generation itself.
Uses the BASE model (not the adapter) for structuring, since the adapter
was only trained to write reviews, not to parse/structure text, and
mixing the two tasks on the adapter caused inconsistent results.
"""

import re

import modal

app = modal.App("code-review-structuring-test")

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch",
    "transformers",
    "datasets",
    "peft",
    "bitsandbytes",
    "accelerate",
    "outlines",
)

volume = modal.Volume.from_name("code-review-adapter-v2", create_if_missing=False)

MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"
ADAPTER_DIR = "/adapter"

REVIEW_PROMPT_TEMPLATE = """You are a meticulous senior software engineer conducting a thorough code review. Carefully examine the following diff for bugs, style violations, security issues, and anything else a careful reviewer would flag.

File: {file_path}
Diff:
{diff_context}

Write your review comments. If there are truly no issues after careful review, say "No issues found." """

STRUCTURE_PROMPT_TEMPLATE = """Convert a code review comment into a structured issue. Here is an example:

Review: "Use f-strings instead of % formatting here."
Structured output: {{"issues": [{{"line": 0, "comment": "Use f-strings instead of % formatting here."}}]}}

Now convert this review. Remember: any review text describing a problem or suggestion becomes one issue in the list, using line 0 if no exact line number is given. Only use an empty list if the review explicitly says something like "No issues found."

Review: "{review_text}"
Structured output:"""


def clean_review_text(text):
    """
    Strip empty markdown code fences (```suggestion\n``` with nothing
    inside) that sometimes appear before the actual comment text, which
    were confusing the structuring step into treating the review as empty.
    """
    cleaned = re.sub(r"```\w*\s*```", "", text).strip()
    return cleaned


@app.function(gpu="A10G", image=image, volumes={ADAPTER_DIR: volume}, timeout=600)
def test_structuring():
    import outlines
    import torch
    from datasets import load_dataset
    from peft import PeftModel
    from pydantic import BaseModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    class Issue(BaseModel):
        line: int
        comment: str

    class ReviewIssues(BaseModel):
        issues: list[Issue]

    print("Loading held-out test examples...")
    full_dataset = load_dataset("ronantakizawa/github-codereview")
    test_split = full_dataset["test"]
    language_filtered = test_split.filter(lambda x: x["language"] == "Python")
    quality_filtered = language_filtered.filter(lambda x: x["quality_score"] >= 0.5)
    positives = quality_filtered.filter(lambda x: not x["is_negative"]).shuffle(seed=42).select(range(2))

    print("Loading base model + adapter...")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=quantization_config, device_map="auto"
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)

    # Use the BASE model (not the adapter) for structuring -- the adapter
    # was only trained to write reviews, not parse/structure arbitrary text.
    outlines_model = outlines.from_transformers(base_model, tokenizer)

    for row in positives:
        review_prompt = REVIEW_PROMPT_TEMPLATE.format(file_path=row["file_path"], diff_context=row["diff_context"])
        inputs = tokenizer(review_prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        output_ids = model.generate(
            **inputs, max_new_tokens=200, do_sample=False, repetition_penalty=1.3,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id,
        )
        review_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)[len(review_prompt):].strip()
        cleaned_review_text = clean_review_text(review_text)

        print(f"File: {row['file_path']}")
        print(f"Free-text review (raw): {review_text}")
        print(f"Free-text review (cleaned): {cleaned_review_text}")

        structure_prompt = STRUCTURE_PROMPT_TEMPLATE.format(review_text=cleaned_review_text)
        structured = outlines_model(structure_prompt, ReviewIssues, max_new_tokens=300, do_sample=False)
        print(f"Structured output: {structured}")
        print("-" * 80)


@app.local_entrypoint()
def main():
    test_structuring.remote()