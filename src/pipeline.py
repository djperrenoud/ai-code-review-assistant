"""
The core code review pipeline: given a diff, retrieve relevant PEP 8/OWASP
context, generate a grounded free-text review using the fine-tuned model,
then structure that review into a JSON schema using Outlines.

Kept independent of Modal's decorators so it can be imported both by the
deployment script (src/deploy.py) and by tests, with the model/tokenizer/
collection injected rather than loaded globally.
"""

import re

from pydantic import BaseModel, ValidationError

from src.knowledge_base import KNOWLEDGE_BASE

MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"
ADAPTER_DIR = "/adapter"
CHROMA_DIR = "/chroma_db"
COLLECTION_NAME = "code_review_knowledge"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

PYTHON_EXTENSIONS = (".py", ".pyi")

REVIEW_PROMPT_TEMPLATE = """You are a meticulous senior software engineer conducting a thorough code review. Carefully examine the following diff for bugs, style violations, security issues, and anything else a careful reviewer would flag.

Relevant guidelines that may apply to this code:
{retrieved_context}

File: {file_path}
Diff:
{diff_context}

Write your review comments, referencing the relevant guidelines above where applicable. If there are truly no issues after careful review, say "No issues found." """

STRUCTURE_PROMPT_TEMPLATE = """Convert a code review comment into a structured issue. Here are some examples:

Review: "Use f-strings instead of % formatting here."
Structured output: {{"issues": [{{"line": 0, "comment": "Use f-strings instead of % formatting here."}}]}}

Review: "Why not use `typing` here? I think it's more idiomatic."
Structured output: {{"issues": [{{"line": 0, "comment": "Why not use `typing` here? I think it's more idiomatic."}}]}}

Review: "I think it might be better to have a single function that does the slicing and then call it from each thread."
Structured output: {{"issues": [{{"line": 0, "comment": "I think it might be better to have a single function that does the slicing and then call it from each thread."}}]}}

Review: "1. The function name is too generic.\\n2. Consider adding input validation for division by zero.\\n3. Document the integer vs float division behavior."
Structured output: {{"issues": [{{"line": 0, "comment": "The function name is too generic."}}, {{"line": 0, "comment": "Consider adding input validation for division by zero."}}, {{"line": 0, "comment": "Document the integer vs float division behavior."}}]}}

Review: "No issues found."
Structured output: {{"issues": []}}

Now convert this review. Remember: ANY review text that raises a question, makes a suggestion, or points out a problem becomes one issue in the list, using line 0 if no exact line number is given — this includes comments phrased as questions, opinions, and NUMBERED LISTS (each numbered point becomes its own separate issue in the list, not just the first one). Only use an empty list if the review explicitly says something like "No issues found."

Review: "{review_text}"
Structured output:"""


class Issue(BaseModel):
    line: int
    comment: str


class ReviewIssues(BaseModel):
    issues: list[Issue]


def is_python_file(file_path):
    return file_path.endswith(PYTHON_EXTENSIONS)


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


MAX_RETRIEVAL_QUERIES = 20  # cap embedding cost on large diffs


def retrieve_context(collection, diff_context, n_results=5):
    """
    Hybrid retrieval: embed the whole diff, then each added line separately,
    and round-robin merge the results.

    Embedding the diff as a single vector lets a semantically dominant line
    (a SQL string, say) crowd out guidelines triggered by lexical patterns
    elsewhere in the same diff. Measured on three test diffs, whole-blob
    retrieval surfaced a bare `except:` guideline 0 times out of 1 even at
    n=5, while per-line retrieval surfaced it reliably. The blob query is
    kept first so this never returns less than the previous approach did.
    """
    queries = [diff_context[:500]]
    queries += [
        line[1:].strip()
        for line in diff_context.splitlines()
        if line.startswith("+") and line[1:].strip()
    ]

    ranked_per_query = []
    for query in queries[:MAX_RETRIEVAL_QUERIES]:
        results = collection.query(query_texts=[query], n_results=2)
        ranked_per_query.append(list(zip(results["documents"][0], results["metadatas"][0])))

    lines = []
    seen = set()
    for rank in range(2):
        for ranked in ranked_per_query:
            if rank >= len(ranked):
                continue
            doc, metadata = ranked[rank]
            topic = metadata["topic"]
            if topic in seen:
                continue
            seen.add(topic)
            content = doc.split(": ", 1)[1] if ": " in doc else doc
            lines.append(f"- [{topic}]: {content}")
            if len(lines) >= n_results:
                return "\n".join(lines)

    return "\n".join(lines)


def clean_review_text(text):
    """
    Strip empty markdown code fences with nothing inside, which sometimes
    appear before the actual comment text and were confusing the
    structuring step into treating the review as empty.
    """
    return re.sub(r"```\w*\s*```", "", text).strip()


def build_review_prompt(tokenizer, file_path, diff_context, retrieved_context):
    """
    Assemble the review prompt and wrap it in the model's chat template.

    MUST stay identical to build_prompt() in train_v4.py. v3 fed raw text to
    an -Instruct model, which showed up at inference as the model continuing
    the diff instead of reviewing it.
    """
    body = REVIEW_PROMPT_TEMPLATE.format(
        retrieved_context=retrieved_context, file_path=file_path, diff_context=diff_context
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": body}],
        tokenize=False,
        add_generation_prompt=True,
    )


def generate_review(model, tokenizer, file_path, diff_context, retrieved_context, max_new_tokens=200):  # pragma: no cover
    """
    Generate a free-text code review, grounded in retrieved context, using
    the fine-tuned model.

    Generated tokens are sliced by token position rather than by character
    offset into the decoded string. Slicing by len(prompt) silently ate the
    start of the review whenever the prompt itself hit max_length, since the
    decoded prompt was then shorter than the original prompt string.
    """
    prompt = build_review_prompt(tokenizer, file_path, diff_context, retrieved_context)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1200).to(model.device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.1,   # was 1.3 — 1.3 was causing degenerate/garbled output
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    raw_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return clean_review_text(raw_text)


def structure_review(outlines_model, review_text, max_new_tokens=600):  # pragma: no cover
    """
    Structure a free-text review into the ReviewIssues JSON schema, using
    the base model (not the adapter). Falls back gracefully if the
    constrained generation runs out of token budget before producing
    valid JSON (can happen on unusually long/verbose reviews) instead of
    crashing the whole pipeline.
    """
    prompt = STRUCTURE_PROMPT_TEMPLATE.format(review_text=review_text)
    raw_output = outlines_model(prompt, ReviewIssues, max_new_tokens=max_new_tokens, do_sample=False)
    try:
        return ReviewIssues.model_validate_json(raw_output)
    except ValidationError:
        # Retry once with double the budget in case it was simply truncated.
        raw_output_retry = outlines_model(prompt, ReviewIssues, max_new_tokens=max_new_tokens * 2, do_sample=False)
        try:
            return ReviewIssues.model_validate_json(raw_output_retry)
        except ValidationError:
            return ReviewIssues(issues=[])


def review_diff(base_model, model, tokenizer, outlines_model, collection, file_path, diff_context):  # pragma: no cover
    """
    The full pipeline: retrieve relevant context, generate a grounded
    free-text review, then structure it into JSON. This is the single
    function the deployment endpoint and frontend call.
    """
    if not is_python_file(file_path):
        return {
            "file_path": file_path,
            "retrieved_context": "",
            "review_text": "Skipped: this tool reviews Python code only, and this file isn't Python.",
            "structured": {"issues": []},
        }

    retrieved_context = retrieve_context(collection, diff_context)
    review_text = generate_review(model, tokenizer, file_path, diff_context, retrieved_context)
    structured = structure_review(outlines_model, review_text)
    return {
        "file_path": file_path,
        "retrieved_context": retrieved_context,
        "review_text": review_text,
        "structured": structured.model_dump(),
    }