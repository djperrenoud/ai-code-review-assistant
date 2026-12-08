"""
Load the fine-tuned Qwen2.5-Coder-3B adapter (v2, free-text training) from
the Modal Volume and run it on held-out examples to check whether it now
produces real, substantive review comments instead of collapsing to an
empty/trivial response.
"""

import modal

app = modal.App("code-review-inference-test-v2")

image = modal.Image.debian_slim().pip_install(
    "torch",
    "transformers",
    "datasets",
    "peft",
    "bitsandbytes",
    "accelerate",
)

volume = modal.Volume.from_name("code-review-adapter-v2", create_if_missing=False)

MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"
ADAPTER_DIR = "/adapter"

PROMPT_TEMPLATE = """You are a meticulous senior software engineer conducting a thorough code review. Carefully examine the following diff for bugs, style violations, security issues, and anything else a careful reviewer would flag.

File: {file_path}
Diff:
{diff_context}

Write your review comments. If there are truly no issues after careful review, say "No issues found." """


@app.function(gpu="A10G", image=image, volumes={ADAPTER_DIR: volume}, timeout=600)
def test_inference():
    import torch
    from datasets import load_dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print("Loading held-out test examples...")
    full_dataset = load_dataset("ronantakizawa/github-codereview")
    test_split = full_dataset["test"]

    language_filtered = test_split.filter(lambda x: x["language"] == "Python")
    quality_filtered = language_filtered.filter(lambda x: x["quality_score"] >= 0.5)

    positives = quality_filtered.filter(lambda x: not x["is_negative"]).shuffle(seed=42).select(range(3))
    negatives = quality_filtered.filter(lambda x: x["is_negative"]).shuffle(seed=42).select(range(2))

    print("Loading base model + v2 adapter...")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quantization_config,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)

    def generate_review(row):
        prompt = PROMPT_TEMPLATE.format(file_path=row["file_path"], diff_context=row["diff_context"])
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        output_ids = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            repetition_penalty=1.3,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
        full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return full_text[len(prompt):].strip()

    print("\n=== POSITIVE examples (should flag an issue) ===\n")
    for row in positives:
        result = generate_review(row)
        print(f"File: {row['file_path']}")
        print(f"Expected comment: {row['reviewer_comment'][:150]}")
        print(f"Model output: {result}")
        print("-" * 80)

    print("\n=== NEGATIVE examples (should say 'No issues found.') ===\n")
    for row in negatives:
        result = generate_review(row)
        print(f"File: {row['file_path']}")
        print(f"Expected: No issues found.")
        print(f"Model output: {result}")
        print("-" * 80)


@app.local_entrypoint()
def main():
    test_inference.remote()