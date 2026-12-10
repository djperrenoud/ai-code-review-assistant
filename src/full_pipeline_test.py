"""
Full review pipeline: given a code diff, retrieve relevant PEP 8/OWASP
context, generate a grounded free-text review using the fine-tuned model,
then structure that review into JSON using Outlines.
"""

import modal

app = modal.App("code-review-full-pipeline-test")

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch",
    "transformers",
    "datasets",
    "peft",
    "bitsandbytes",
    "accelerate",
    "outlines",
    "chromadb",
    "sentence-transformers",
).add_local_python_source("src")

adapter_volume = modal.Volume.from_name("code-review-adapter-v2", create_if_missing=False)
chroma_volume = modal.Volume.from_name("code-review-chroma", create_if_missing=True)

MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"
ADAPTER_DIR = "/adapter"
CHROMA_DIR = "/chroma_db"

REVIEW_PROMPT_TEMPLATE = """You are a meticulous senior software engineer conducting a thorough code review. Carefully examine the following diff for bugs, style violations, security issues, and anything else a careful reviewer would flag.

Relevant guidelines that may apply to this code:
{retrieved_context}

File: {file_path}
Diff:
{diff_context}

Write your review comments, referencing the relevant guidelines above where applicable. If there are truly no issues after careful review, say "No issues found." """

STRUCTURE_PROMPT_TEMPLATE = """Convert a code review comment into a structured issue. Here is an example:

Review: "Use f-strings instead of % formatting here."
Structured output: {{"issues": [{{"line": 0, "comment": "Use f-strings instead of % formatting here."}}]}}

Now convert this review. Remember: any review text describing a problem or suggestion becomes one issue in the list, using line 0 if no exact line number is given. Only use an empty list if the review explicitly says something like "No issues found."

Review: "{review_text}"
Structured output:"""


@app.function(
    gpu="A10G",
    image=image,
    volumes={ADAPTER_DIR: adapter_volume, CHROMA_DIR: chroma_volume},
    timeout=600,
)
def test_full_pipeline():
    import re

    import chromadb
    import outlines
    import torch
    from chromadb.utils import embedding_functions
    from datasets import load_dataset
    from peft import PeftModel
    from pydantic import BaseModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from src.knowledge_base import KNOWLEDGE_BASE

    class Issue(BaseModel):
        line: int
        comment: str

    class ReviewIssues(BaseModel):
        issues: list[Issue]

    print("Setting up knowledge base in Chroma...")
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    collection = chroma_client.get_or_create_collection(
        name="code_review_knowledge", embedding_function=embedding_function
    )
    if collection.count() == 0:
        documents = [f"{entry['topic']}: {entry['text']}" for entry in KNOWLEDGE_BASE]
        ids = [f"kb_{i}" for i in range(len(KNOWLEDGE_BASE))]
        metadatas = [{"source": entry["source"], "topic": entry["topic"]} for entry in KNOWLEDGE_BASE]
        collection.add(documents=documents, ids=ids, metadatas=metadatas)
        print(f"Loaded {len(KNOWLEDGE_BASE)} knowledge base entries.")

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
    outlines_model = outlines.from_transformers(base_model, tokenizer)

    def clean_review_text(text):
        return re.sub(r"```\w*\s*```", "", text).strip()

    for row in positives:
        print(f"\n{'=' * 80}")
        print(f"File: {row['file_path']}")

        # Step 1: Retrieve relevant knowledge base entries using the diff itself
        query_text = row["diff_context"][:500]  # truncate for embedding efficiency
        retrieval_results = collection.query(query_texts=[query_text], n_results=2)
        retrieved_context = "\n".join(
            f"- [{meta['topic']}]: {doc.split(': ', 1)[1] if ': ' in doc else doc}"
            for doc, meta in zip(retrieval_results["documents"][0], retrieval_results["metadatas"][0])
        )
        print(f"Retrieved context:\n{retrieved_context}")

        # Step 2: Generate review, grounded in retrieved context
        review_prompt = REVIEW_PROMPT_TEMPLATE.format(
            retrieved_context=retrieved_context, file_path=row["file_path"], diff_context=row["diff_context"]
        )
        inputs = tokenizer(review_prompt, return_tensors="pt", truncation=True, max_length=700).to(model.device)
        output_ids = model.generate(
            **inputs, max_new_tokens=200, do_sample=False, repetition_penalty=1.3,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id,
        )
        review_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)[len(review_prompt):].strip()
        cleaned_review_text = clean_review_text(review_text)
        print(f"Generated review: {cleaned_review_text}")

        # Step 3: Structure the review into JSON
        structure_prompt = STRUCTURE_PROMPT_TEMPLATE.format(review_text=cleaned_review_text)
        structured = outlines_model(structure_prompt, ReviewIssues, max_new_tokens=300, do_sample=False)
        print(f"Structured output: {structured}")


@app.local_entrypoint()
def main():
    test_full_pipeline.remote()