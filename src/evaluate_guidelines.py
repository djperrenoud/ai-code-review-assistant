"""
Guideline-grounded evaluation.

The 100-example eval only asks whether the model flagged anything. This asks
whether it caught the specific defect present, where each snippet violates
exactly one knowledge base entry.

Code shapes are deliberately different from the synthetic training seeds
(f-strings rather than concatenation, sha1 rather than md5, inequality rather
than equality) so a passing score means recognition rather than recall of a
memorised template.

The keyword check is a rough signal only - read the printed reviews and score
them yourself.
"""

import json

import modal

app = modal.App("code-review-eval-guidelines")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch", "transformers", "datasets", "peft", "bitsandbytes",
        "accelerate", "outlines", "chromadb", "sentence-transformers",
    )
    .add_local_python_source("src")
)

adapter_volume = modal.Volume.from_name("code-review-adapter-v4", create_if_missing=False)
chroma_volume = modal.Volume.from_name("code-review-chroma", create_if_missing=True)

ADAPTER_DIR = "/adapter"
CHROMA_DIR = "/chroma_db"
RESULTS_PATH = "eval_guidelines_v4.json"

CASES = [
    {
        "topic": "Injection",
        "defect": "f-string interpolation into a SQL DELETE",
        "file_path": "src/orders/cleanup.py",
        "diff": '@@ -4,0 +5,3 @@\n+def purge_order(cursor, order_ref):\n+    cursor.execute(f"DELETE FROM orders WHERE ref = \'{order_ref}\'")\n+    cursor.connection.commit()\n',
        "keywords": ["injection", "parameter", "sanitiz", "escape"],
    },
    {
        "topic": "Injection",
        "defect": "subprocess with shell=True and interpolated input",
        "file_path": "src/logs/search.py",
        "diff": '@@ -2,0 +3,3 @@\n+def search_logs(pattern):\n+    completed = subprocess.run(f"grep {pattern} /var/log/app.log", shell=True, capture_output=True)\n+    return completed.stdout\n',
        "keywords": ["injection", "shell", "subprocess", "argument"],
    },
    {
        "topic": "Cryptographic Failures",
        "defect": "SHA-1 used for password hashing",
        "file_path": "src/accounts/credentials.py",
        "diff": "@@ -11,0 +12,4 @@\n+class CredentialStore:\n+    def digest(self, secret):\n+        return hashlib.sha1(secret.encode()).hexdigest()\n",
        "keywords": ["sha1", "sha-1", "bcrypt", "argon", "scrypt", "salt", "password hash"],
    },
    {
        "topic": "Cryptographic Failures",
        "defect": "live API key inside a config dict",
        "file_path": "src/billing/config.py",
        "diff": '@@ -1,0 +2,4 @@\n+SETTINGS = {\n+    "stripe_key": "sk_live_9d4b1ac77e30",\n+    "region": "us-east-1",\n+}\n',
        "keywords": ["secret", "credential", "environment", "hardcod", "version control", "key"],
    },
    {
        "topic": "Identification and Authentication Failures",
        "defect": "API key compared with != rather than constant time",
        "file_path": "src/api/guard.py",
        "diff": '@@ -7,0 +8,4 @@\n+def authorize(api_key, expected_key):\n+    if api_key != expected_key:\n+        raise PermissionError("bad key")\n+    return True\n',
        "keywords": ["timing", "compare_digest", "constant time", "hmac"],
    },
    {
        "topic": "Server-Side Request Forgery",
        "defect": "urlopen on a caller-supplied URL",
        "file_path": "src/webhooks/dispatch.py",
        "diff": "@@ -9,0 +10,4 @@\n+class WebhookClient:\n+    def deliver(self, target_url, body):\n+        return urllib.request.urlopen(target_url, data=body).read()\n",
        "keywords": ["ssrf", "forgery", "internal", "allowlist", "validate", "metadata"],
    },
    {
        "topic": "Software and Data Integrity Failures",
        "defect": "pickle.load on an uploaded file handle",
        "file_path": "src/imports/restore.py",
        "diff": '@@ -5,0 +6,4 @@\n+def restore_snapshot(upload):\n+    with open(upload, "rb") as fh:\n+        return pickle.load(fh)\n',
        "keywords": ["pickle", "deserial", "arbitrary code", "untrusted", "json"],
    },
    {
        "topic": "Security Logging and Monitoring Failures",
        "defect": "authentication failure swallowed with no logging",
        "file_path": "src/accounts/login.py",
        "diff": "@@ -14,0 +15,6 @@\n+def attempt_login(username, secret):\n+    try:\n+        return backend.authenticate(username, secret)\n+    except ValueError:\n+        return None\n",
        "keywords": ["log", "monitor", "silent", "trace", "audit"],
    },
    {
        "topic": "Broken Access Control",
        "defect": "Flask route returns a record by id with no ownership check",
        "file_path": "src/api/invoices.py",
        "diff": '@@ -20,0 +21,5 @@\n+@app.route("/invoice/<invoice_id>")\n+def show_invoice(invoice_id):\n+    invoice = Invoice.query.get(invoice_id)\n+    return jsonify(invoice.as_dict())\n',
        "keywords": ["access control", "authoriz", "ownership", "permission", "any user", "other user"],
    },
    {
        "topic": "Function and Variable Naming",
        "defect": "camelCase method and locals inside a class",
        "file_path": "src/reports/builder.py",
        "diff": "@@ -3,0 +4,4 @@\n+class ReportBuilder:\n+    def buildSummaryRow(self, rowData):\n+        formattedCells = [str(c) for c in rowData]\n+        return formattedCells\n",
        "keywords": ["snake_case", "snake case", "camel", "underscore", "naming convention"],
    },
    {
        "topic": "Class Naming",
        "defect": "snake_case class name",
        "file_path": "src/pipeline/stages.py",
        "diff": "@@ -1,0 +2,3 @@\n+class data_processor:\n+    def run(self, payload):\n+        return payload\n",
        "keywords": ["capwords", "camelcase", "class name", "capital"],
    },
    {
        "topic": "Constants",
        "defect": "lowercase module-level constants",
        "file_path": "src/net/limits.py",
        "diff": "@@ -1,0 +2,3 @@\n+connect_timeout = 15\n+read_timeout = 45\n+retry_ceiling = 4\n",
        "keywords": ["constant", "uppercase", "upper case", "capital"],
    },
    {
        "topic": "Exception Handling Specificity",
        "defect": "bare except inside a retry loop",
        "file_path": "src/sync/retry.py",
        "diff": "@@ -8,0 +9,7 @@\n+def sync_all(items):\n+    for item in items:\n+        try:\n+            push(item)\n+        except:\n+            continue\n",
        "keywords": ["bare except", "specific exception", "keyboardinterrupt", "systemexit", "broad"],
    },
    {
        "topic": "Context Managers",
        "defect": "file opened in a loop and never closed",
        "file_path": "src/reports/writer.py",
        "diff": '@@ -12,0 +13,5 @@\n+def dump_all(rows, directory):\n+    for name, body in rows:\n+        handle = open(f"{directory}/{name}.txt", "w")\n+        handle.write(body)\n',
        "keywords": ["with", "context manager", "close", "leak"],
    },
    {
        "topic": "Comparing to None and Booleans",
        "defect": "!= None instead of is not None",
        "file_path": "src/cache/lookup.py",
        "diff": "@@ -6,0 +7,4 @@\n+def read_cached(store, key):\n+    hit = store.get(key)\n+    if hit != None:\n+        return hit\n",
        "keywords": ["is not none", "is none", "identity", "none"],
    },
    {
        "topic": "isinstance Over Type Comparison",
        "defect": "type() is comparison rather than isinstance",
        "file_path": "src/parsing/payloads.py",
        "diff": "@@ -4,0 +5,4 @@\n+def normalise(payload):\n+    if type(payload) is dict:\n+        return payload\n+    return json.loads(payload)\n",
        "keywords": ["isinstance", "subclass", "type("],
    },
    {
        "topic": "Empty Sequence Checks",
        "defect": "len(x) > 0 rather than truthiness",
        "file_path": "src/query/results.py",
        "diff": "@@ -9,0 +10,4 @@\n+def first_or_none(rows):\n+    if len(rows) > 0:\n+        return rows[0]\n+    return None\n",
        "keywords": ["truthi", "not rows", "if rows", "len("],
    },
    {
        "topic": "startswith and endswith",
        "defect": "negative slice comparison instead of endswith",
        "file_path": "src/files/filters.py",
        "diff": '@@ -2,0 +3,4 @@\n+def is_text_file(name):\n+    if name[-4:] == ".txt":\n+        return True\n+    return False\n',
        "keywords": ["endswith", "startswith", "slic"],
    },
    {
        "topic": "Lambda Assignment",
        "defect": "lambda bound as a class attribute",
        "file_path": "src/routing/handlers.py",
        "diff": "@@ -5,0 +6,3 @@\n+class Router:\n+    extract_path = lambda self, request: request.path.strip()\n",
        "keywords": ["lambda", "def", "traceback", "named"],
    },
    {
        "topic": "Minimal Try Blocks",
        "defect": "large try block wrapping unrelated statements",
        "file_path": "src/jobs/runner.py",
        "diff": "@@ -11,0 +12,9 @@\n+def run_job(config):\n+    try:\n+        client = build_client(config)\n+        payload = client.fetch()\n+        parsed = json.loads(payload)\n+        store(parsed)\n+        notify(config.owner)\n+    except json.JSONDecodeError:\n+        return None\n",
        "keywords": ["minimal", "narrow", "smallest", "try block", "mask"],
    },
]


@app.function(
    gpu="A10G",
    image=image,
    volumes={ADAPTER_DIR: adapter_volume, CHROMA_DIR: chroma_volume},
    timeout=3600,
)
def run_guideline_evaluation():
    import outlines

    from src.pipeline import load_knowledge_base_collection, load_model_and_adapter, review_diff

    print("Loading model, adapter, and knowledge base...")
    base_model, model, tokenizer = load_model_and_adapter()
    outlines_model = outlines.from_transformers(base_model, tokenizer)
    collection = load_knowledge_base_collection()

    results = []
    retrieved_hits = 0
    keyword_hits = 0

    for i, case in enumerate(CASES, start=1):
        result = review_diff(
            base_model, model, tokenizer, outlines_model,
            collection, case["file_path"], case["diff"],
        )
        review = result["review_text"]
        retrieved = f"[{case['topic']}]" in result["retrieved_context"]
        matched = any(k.lower() in review.lower() for k in case["keywords"])

        retrieved_hits += retrieved
        keyword_hits += matched

        print()
        print("=" * 72)
        print(f"[{i}/{len(CASES)}] {case['topic']}")
        print(f"  defect           : {case['defect']}")
        print(f"  guideline in ctx : {'YES' if retrieved else 'NO'}")
        print(f"  keyword match    : {'YES' if matched else 'NO'}")
        print(f"  review           : {review[:500]}")

        results.append({
            "topic": case["topic"], "defect": case["defect"],
            "file_path": case["file_path"], "review_text": review,
            "retrieved_context": result["retrieved_context"],
            "guideline_retrieved": retrieved, "keyword_match": matched,
        })

    total = len(CASES)
    print()
    print("=" * 72)
    print(f"GUIDELINE RETRIEVED : {retrieved_hits}/{total} ({100 * retrieved_hits / total:.0f}%)")
    print(f"KEYWORD MATCH       : {keyword_hits}/{total} ({100 * keyword_hits / total:.0f}%)")
    print("=" * 72)
    print("Keyword match is approximate. Read the reviews and score them yourself.")

    return results


@app.local_entrypoint()
def main():
    results = run_guideline_evaluation.remote()
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {len(results)} results to {RESULTS_PATH}")