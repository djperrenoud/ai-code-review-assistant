"""
Fine-tune Qwen2.5-Coder-3B with QLoRA on a Modal GPU - v4.

Changes from v3, all aimed at findings from the v3 evaluation:

1. Retrieved guidelines are now in the TRAINING prompt. v3 trained without
   them and inference injected them, so the block was out of distribution
   and the model learned no reason to attend to it.
2. The chat template is applied. v3 fed raw text to an -Instruct model,
   which showed up as the model continuing the diff instead of reviewing it.
3. Positives are filtered to bug/refactor/performance at quality >= 0.8.
   v3 trained on the raw mix, which is 64% `suggestion` and 14% `question`,
   and the model faithfully learned to produce stylistic chatter.
   `security` is excluded deliberately - inspection showed those labels are
   design discussions and encoding concerns, not vulnerabilities.
4. Synthetic guideline-grounded examples are mixed in, whose completions
   cite the guideline by name. These carry the OWASP coverage the scraped
   data cannot, and teach the model that the retrieved block is load bearing.
"""

import modal

app = modal.App("code-review-trainer-v4")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers",
        "datasets",
        "peft",
        "bitsandbytes",
        "accelerate",
        "trl",
        "chromadb",
        "sentence-transformers",
    )
    .add_local_python_source("src")
)

adapter_volume = modal.Volume.from_name("code-review-adapter-v4", create_if_missing=True)
chroma_volume = modal.Volume.from_name("code-review-chroma", create_if_missing=False)

ADAPTER_DIR = "/adapter"
CHROMA_DIR = "/chroma_db"

MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"

HIGH_VALUE_TYPES = {"bug", "refactor", "performance"}
N_POSITIVES = 3000
N_NEGATIVES = 3000


@app.function(
    gpu="A10G",
    image=image,
    volumes={ADAPTER_DIR: adapter_volume, CHROMA_DIR: chroma_volume},
    timeout=21600,
)
def train():
    import torch
    from datasets import Dataset, concatenate_datasets, load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    from src.knowledge_base import KNOWLEDGE_BASE
    from src.pipeline import REVIEW_PROMPT_TEMPLATE, load_knowledge_base_collection, retrieve_context
    from src.synthetic_data import generate_synthetic_examples

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    collection = load_knowledge_base_collection()
    topic_text = {entry["topic"]: entry["text"] for entry in KNOWLEDGE_BASE}

    def build_prompt(file_path, diff_context, retrieved_context):
        """Must match generate_review() in pipeline.py exactly."""
        body = REVIEW_PROMPT_TEMPLATE.format(
            retrieved_context=retrieved_context,
            file_path=file_path,
            diff_context=diff_context,
        )
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": body}],
            tokenize=False,
            add_generation_prompt=True,
        )

    print("Loading and filtering dataset...")
    train_split = load_dataset("ronantakizawa/github-codereview")["train"]
    python_only = train_split.filter(lambda x: x["language"] == "Python")
    quality_filtered = python_only.filter(lambda x: x["quality_score"] >= 0.8)

    positives = (
        quality_filtered
        .filter(lambda x: not x["is_negative"] and x["comment_type"] in HIGH_VALUE_TYPES)
        .shuffle(seed=17)
    )
    negatives = quality_filtered.filter(lambda x: x["is_negative"]).shuffle(seed=17)

    positives = positives.select(range(min(N_POSITIVES, len(positives))))
    negatives = negatives.select(range(min(N_NEGATIVES, len(negatives))))
    print(f"  scraped positives : {len(positives)}")
    print(f"  scraped negatives : {len(negatives)}")

    print("Retrieving guideline context for scraped examples...")

    def format_scraped(row):
        retrieved = retrieve_context(collection, row["diff_context"])
        completion = "No issues found." if row["is_negative"] else row["reviewer_comment"].strip()
        return {
            "prompt": build_prompt(row["file_path"], row["diff_context"], retrieved),
            "completion": completion,
        }

    formatted_positives = positives.map(format_scraped, remove_columns=positives.column_names)
    formatted_negatives = negatives.map(format_scraped, remove_columns=negatives.column_names)

    print("Building synthetic guideline-grounded examples...")
    synthetic_rows = generate_synthetic_examples()

    def context_for_synthetic(diff_context, topic):
        """
        Retrieve as normal, but guarantee the cited guideline is present.
        Otherwise the completion would reference an entry that isn't in
        context, which teaches the model to invent citations.
        """
        retrieved = retrieve_context(collection, diff_context)
        if f"[{topic}]" in retrieved:
            return retrieved
        target_line = f"- [{topic}]: {topic_text[topic]}"
        keep = [line for line in retrieved.split("\n") if line][:1]
        return "\n".join([target_line] + keep)

    synthetic_formatted = [
        {
            "prompt": build_prompt(
                row["file_path"],
                row["diff_context"],
                context_for_synthetic(row["diff_context"], row["topic"]),
            ),
            "completion": row["review_text"],
        }
        for row in synthetic_rows
    ]
    formatted_synthetic = Dataset.from_list(synthetic_formatted)
    print(f"  synthetic examples : {len(formatted_synthetic)}")

    combined = concatenate_datasets(
        [formatted_positives, formatted_negatives, formatted_synthetic]
    ).shuffle(seed=17)
    print(f"TOTAL training examples: {len(combined)}")
    print()
    print("--- sample prompt ---")
    print(combined[0]["prompt"][:1200])
    print("--- sample completion ---")
    print(combined[0]["completion"][:400])
    print()

    print("Loading base model...")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=quantization_config, device_map="auto",
    )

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
        max_length=1024,          # up from 512 - prompts now carry the guidelines block
        gradient_checkpointing=True,
        num_train_epochs=3,       # down from 4 to offset the longer sequences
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
    adapter_volume.commit()

    print("Training complete.")


@app.local_entrypoint()
def main():
    train.remote()