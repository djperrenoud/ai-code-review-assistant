"""
One-off diagnostic: inspect what the retrieval step actually surfaces for a
given diff, and what's in the knowledge base at all.

Not part of the production pipeline. Run with:
    uv run modal run src/check_retrieval.py
"""

import modal

app = modal.App("code-review-retrieval-check")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "chromadb",
        "sentence-transformers",
        "pydantic",
    )
    .add_local_python_source("src")
)

chroma_volume = modal.Volume.from_name("code-review-chroma", create_if_missing=False)
CHROMA_DIR = "/chroma_db"

DIFF = """--- a/src/user_lookup.py
+++ b/src/user_lookup.py
@@ -1,0 +2,9 @@
+def getUserData(userId, cache={}):
+    query = "SELECT * FROM users WHERE id = '" + userId + "'"
+    try:
+        result = db.execute(query)
+    except:
+        pass
+    cache[userId] = result
+    return cache
"""


@app.function(image=image, volumes={CHROMA_DIR: chroma_volume}, timeout=600)
def check():
    from src.pipeline import load_knowledge_base_collection, retrieve_context

    collection = load_knowledge_base_collection()

    print("=" * 70)
    print(f"KNOWLEDGE BASE SIZE: {collection.count()} entries")
    print("=" * 70)

    everything = collection.get()
    for doc, meta in zip(everything["documents"], everything["metadatas"]):
        print(f"  [{meta.get('source')}] {meta.get('topic')}")

    for n in (2, 5, 8):
        marker = "   <-- PRODUCTION DEFAULT" if n == 2 else ""
        print()
        print("=" * 70)
        print(f"RETRIEVED CONTEXT (n_results={n}){marker}")
        print("=" * 70)
        print(retrieve_context(collection, DIFF, n_results=n))


@app.local_entrypoint()
def main():
    check.remote()