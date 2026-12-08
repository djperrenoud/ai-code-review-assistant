"""
Strip all structure requirements and just ask the base model, in plain
English, whether this diff has any problems -- to isolate whether the
JSON-only output format itself is causing the "no issues" collapse, or
whether the model genuinely won't engage with the code at all.
"""

import modal

app = modal.App("base-model-plain-test")

image = modal.Image.debian_slim().pip_install(
    "torch", "transformers", "datasets", "bitsandbytes", "accelerate",
)

MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"

PROMPT_TEMPLATE = """Here is a code diff from file {file_path}:

{diff_context}

Does this code have any bugs, style issues, or things a reviewer might comment on? Explain your thinking in plain English, in a few sentences."""


@app.function(gpu="A10G", image=image, timeout=600)
def test_plain():
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    full_dataset = load_dataset("ronantakizawa/github-codereview")
    test_split = full_dataset["test"]
    language_filtered = test_split.filter(lambda x: x["language"] == "Python")
    quality_filtered = language_filtered.filter(lambda x: x["quality_score"] >= 0.5)
    positives = quality_filtered.filter(lambda x: not x["is_negative"]).shuffle(seed=42).select(range(3))

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4",
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=quantization_config, device_map="auto")

    for row in positives:
        prompt = PROMPT_TEMPLATE.format(file_path=row["file_path"], diff_context=row["diff_context"])
        messages = [{"role": "user", "content": prompt}]
        input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=800).to(model.device)

        output_ids = model.generate(
            **inputs, max_new_tokens=200, do_sample=False, repetition_penalty=1.3,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id,
        )
        result = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"File: {row['file_path']}")
        print(f"Model output: {result.strip()}")
        print("-" * 80)


@app.local_entrypoint()
def main():
    test_plain.remote()