"""
Fine-tune Qwen2.5-Coder-3B with QLoRA on a Modal GPU - v3.
Changes from v2: balanced positive/negative ratio (3000/3000 instead of
3000/1000), higher LoRA rank with MLP projections included, 4 epochs
instead of 3 - targeting the "always invents a critique on clean code"
failure mode found in evaluation.
"""

import modal

app = modal.App("code-review-trainer-v3")

image = (
    modal.Image.debian_slim()
    .pip_install(
        "torch",
        "transformers",
        "datasets",
        "peft",
        "bitsandbytes",
        "accelerate",
        "trl",
    )
)

volume = modal.Volume.from_name("code-review-adapter-v3", create_if_missing=True)

MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"
ADAPTER_DIR = "/adapter"

PROMPT_TEMPLATE = """You are a meticulous senior software engineer conducting a thorough code review. Carefully examine the following diff for bugs, style violations, security issues, and anything else a careful reviewer would flag.

File: {file_path}
Diff:
{diff_context}

Write your review comments. If there are truly no issues after careful review, say "No issues found." """


@app.function(gpu="A10G", image=image, volumes={ADAPTER_DIR: volume}, timeout=10800)
def train():
    import torch
    from datasets import load_dataset, concatenate_datasets
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    print("Loading and filtering dataset...")
    full_dataset = load_dataset("ronantakizawa/github-codereview")
    train_split = full_dataset["train"]

    language_filtered = train_split.filter(lambda x: x["language"] == "Python")
    quality_filtered = language_filtered.filter(lambda x: x["quality_score"] >= 0.5)

    # Balanced 1:1 ratio now, up from 3000:1000 - the imbalance was likely
    # why the model almost never learned to say "No issues found."
    positives = quality_filtered.filter(lambda x: not x["is_negative"]).shuffle(seed=17).select(range(3000))
    negatives = quality_filtered.filter(lambda x: x["is_negative"]).shuffle(seed=17).select(range(3000))

    def format_example(row):
        prompt = PROMPT_TEMPLATE.format(file_path=row["file_path"], diff_context=row["diff_context"])
        if row["is_negative"]:
            completion = "No issues found."
        else:
            completion = row["reviewer_comment"].strip()
        return {"prompt": prompt, "completion": completion}

    formatted_positives = positives.map(format_example, remove_columns=positives.column_names)
    formatted_negatives = negatives.map(format_example, remove_columns=negatives.column_names)
    combined = concatenate_datasets([formatted_positives, formatted_negatives]).shuffle(seed=17)

    print(f"Training examples: {len(combined)} ({len(formatted_positives)} positive, {len(formatted_negatives)} negative)")

    print("Loading base model...")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=quantization_config, device_map="auto",
    )

    # Rank 32 (was 16) and MLP projections added (were attention-only) -
    # more capacity to actually learn to suppress the "always say
    # something" bias instead of just mimicking review style.
    lora_config = LoraConfig(
        r=32,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = SFTConfig(
        output_dir="/tmp/training_output",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        max_length=512,
        gradient_checkpointing=True,
        num_train_epochs=4,
        learning_rate=2e-4,
        logging_steps=10,
        save_strategy="no",
        bf16=True,
    )

    trainer = SFTTrainer(model=model, train_dataset=combined, args=training_args)

    print("Starting training...")
    trainer.train()

    print(f"Saving adapter to {ADAPTER_DIR}...")
    model.save_pretrained(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)
    volume.commit()

    print("Training complete.")


@app.local_entrypoint()
def main():
    train.remote()