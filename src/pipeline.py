"""
The core code review pipeline: given a diff, retrieve relevant PEP 8/OWASP
context, generate a grounded free-text review using the fine-tuned model,
then structure that review into a JSON schema using Outlines.

Kept independent of Modal's decorators so it can be imported both by the
deployment script (src/deploy.py) and by tests, with the model/tokenizer/
collection injected rather than loaded globally.
"""

import re

from pydantic import BaseModel

from src.knowledge_base import KNOWLEDGE_BASE

MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"
ADAPTER_DIR = "/adapter"
CHROMA_DIR = "/chroma_db"
COLLECTION_NAME = "code_review_knowledge"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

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


class Issue(BaseModel):
    line: int
    comment: str


class ReviewIssues(BaseModel):
    issues: list[Issue]


def load_model_and_adapter(model_id=MODEL_ID, adapter_dir=ADAPTER_DIR):  # pragma: no cover
    """Load the base model, attach the fine-tuned adapter, and return both the model and tokenizer."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=quantization_config, device_map="auto"
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    return base_model, model, tokenizer


def load_knowledge_base_collection(chroma_dir=CHROMA_DIR, knowledge_base=KNOWLEDGE_BASE):  # pragma: no cover
    """Load (or build, if empty) the Chroma collection holding the PEP 8/OWASP knowledge base."""
    import chromadb
    from chromadb.utils import embedding_functions

    client = chromadb.PersistentClient(path=chroma_dir)
    embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
    collection = client.get_or_create_collection(name=COLLECTION_NAME, embedding_function=embedding_function)

    if collection.count() == 0:
        documents = [f"{entry['topic']}: {entry['text']}" for entry in knowledge_base]
        ids = [f"kb_{i}" for i in range(len(knowledge_base))]
        metadatas = [{"source": entry["source"], "topic": entry["topic"]} for entry in knowledge_base]
        collection.add(documents=documents, ids=ids, metadatas=metadatas)

    return collection


def retrieve_context(collection, diff_context, n_results=2):
    """Query the knowledge base collection for entries relevant to this diff, formatted for the review prompt."""
    query_text = diff_context[:500]
    results = collection.query(query_texts=[query_text], n_results=n_results)
    lines = []
    for doc, metadata in zip(results["documents"][0], results["metadatas"][0]):
        content = doc.split(": ", 1)[1] if ": " in doc else doc
        lines.append(f"- [{metadata['topic']}]: {content}")
    return "\n".join(lines)


def clean_review_text(text):
    """
    Strip empty markdown code fences (```lang\n``` with nothing inside)
    that sometimes appear before the actual comment text, which were
    confusing the structuring step into treating the review as empty.
    """
    return re.sub(r"```\w*\s*```", "", text).strip()


def generate_review(model, tokenizer, file_path, diff_context, retrieved_context, max_new_tokens=200):  # pragma: no cover
    """Generate a free-text code review, grounded in retrieved context, using the fine-tuned model."""
    prompt = REVIEW_PROMPT_TEMPLATE.format(
        retrieved_context=retrieved_context, file_path=file_path, diff_context=diff_context
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=700).to(model.device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.3,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )
    raw_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)[len(prompt):].strip()
    return clean_review_text(raw_text)


def structure_review(outlines_model, review_text, max_new_tokens=300):  # pragma: no cover
    """Structure a free-text review into the ReviewIssues JSON schema, using the base model (not the adapter)."""
    prompt = STRUCTURE_PROMPT_TEMPLATE.format(review_text=review_text)
    return outlines_model(prompt, ReviewIssues, max_new_tokens=max_new_tokens, do_sample=False)


def review_diff(base_model, model, tokenizer, outlines_model, collection, file_path, diff_context):  # pragma: no cover
    """
    The full pipeline: retrieve relevant context, generate a grounded
    free-text review, then structure it into JSON. This is the single
    function the deployment endpoint and frontend call.
    """
    retrieved_context = retrieve_context(collection, diff_context)
    review_text = generate_review(model, tokenizer, file_path, diff_context, retrieved_context)
    structured = structure_review(outlines_model, review_text)
    return {
        "file_path": file_path,
        "retrieved_context": retrieved_context,
        "review_text": review_text,
        "structured": structured.model_dump(),
    }