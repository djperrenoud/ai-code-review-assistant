"""
One-off diagnostic: compare retrieval strategies on diffs whose relevant
guidelines the current whole-blob approach fails to surface.

The current retrieve_context embeds diff_context[:500] as a single vector,
so whatever dominates semantically wins and lexically-triggered guidelines
(camelCase identifiers, a bare except:) get washed out.

CPU only. Run with:
    uv run modal run src/check_retrieval_strategies.py
"""

import modal

app = modal.App("code-review-retrieval-strategies")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("chromadb", "sentence-transformers", "pydantic")
    .add_local_python_source("src")
)

chroma_volume = modal.Volume.from_name("code-review-chroma", create_if_missing=False)
CHROMA_DIR = "/chroma_db"

MIXED = """@@ -1,0 +2,9 @@
+def getUserData(userId, cache={}):
+    query = "SELECT * FROM users WHERE id = '" + userId + "'"
+    try:
+        result = db.execute(query)
+    except:
+        pass
+    cache[userId] = result
+    return cache
"""

NAMING_ONLY = """@@ -1,0 +2,4 @@
+def computeTotalPrice(itemList, taxRate):
+    totalValue = sum(itemList) * taxRate
+    return totalValue
"""

EXCEPT_ONLY = """@@ -1,0 +2,6 @@
+def load_settings(path):
+    try:
+        return json.loads(open(path).read())
+    except:
+        return {}
"""

CASES = [
    ("MIXED (injection + naming + bare except)", MIXED,
     ["Injection", "Function and Variable Naming", "Exception Handling Specificity"]),
    ("NAMING ONLY", NAMING_ONLY, ["Function and Variable Naming"]),
    ("EXCEPT ONLY", EXCEPT_ONLY, ["Exception Handling Specificity"]),
]


def topics_from(collection, query, n_results):
    results = collection.query(query_texts=[query], n_results=n_results)
    return [m["topic"] for m in results["metadatas"][0]]


def added_lines(diff):
    return [
        line[1:].strip()
        for line in diff.splitlines()
        if line.startswith("+") and line[1:].strip()
    ]


def windows(diff, size=3):
    lines = added_lines(diff)
    if len(lines) <= size:
        return ["\n".join(lines)]
    return ["\n".join(lines[i:i + size]) for i in range(len(lines) - size + 1)]


def merge(collection, queries, per_query, limit):
    """Round-robin merge so no single query monopolises the slots."""
    per_query_results = [topics_from(collection, q, per_query) for q in queries]
    merged = []
    for rank in range(per_query):
        for topics in per_query_results:
            if rank < len(topics) and topics[rank] not in merged:
                merged.append(topics[rank])
                if len(merged) >= limit:
                    return merged
    return merged


@app.function(image=image, volumes={CHROMA_DIR: chroma_volume}, timeout=900)
def check():
    from src.pipeline import load_knowledge_base_collection

    collection = load_knowledge_base_collection()

    for label, diff, wanted in CASES:
        print()
        print("=" * 72)
        print(label)
        print(f"  want: {wanted}")
        print("=" * 72)

        strategies = {
            "current (whole blob, n=2)": topics_from(collection, diff[:500], 2),
            "whole blob, n=5": topics_from(collection, diff[:500], 5),
            "per added line, 1 each, cap 5": merge(collection, added_lines(diff), 1, 5),
            "per added line, 2 each, cap 5": merge(collection, added_lines(diff), 2, 5),
            "3-line windows, 2 each, cap 5": merge(collection, windows(diff), 2, 5),
            "blob + per line, cap 5": merge(collection, [diff[:500]] + added_lines(diff), 2, 5),
        }

        for name, topics in strategies.items():
            hits = [t for t in wanted if t in topics]
            score = f"{len(hits)}/{len(wanted)}"
            print(f"  [{score}] {name}")
            print(f"         {topics}")


@app.local_entrypoint()
def main():
    check.remote()