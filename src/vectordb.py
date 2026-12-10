"""
Build a Chroma vector database from the PEP 8 + OWASP knowledge base, for
retrieval during code review generation.
"""

import chromadb
from chromadb.utils import embedding_functions

from src.knowledge_base import KNOWLEDGE_BASE

DB_PATH = "./chroma_db"
COLLECTION_NAME = "code_review_knowledge"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_chroma_client(db_path=DB_PATH):
    """Create a persistent Chroma client that saves to a local folder on disk."""
    return chromadb.PersistentClient(path=db_path)


def get_embedding_function(model_name=EMBEDDING_MODEL):
    """Create the embedding function Chroma will use to embed documents and queries."""
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)


def build_collection(client, collection_name=COLLECTION_NAME, embedding_function=None):
    """Create (or get, if it already exists) the Chroma collection."""
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_function,
    )


def load_knowledge_base_into_collection(collection, knowledge_base=KNOWLEDGE_BASE):
    """
    Add knowledge base entries to the collection. Each document's embedded
    text is the topic + content, while source/topic are stored as metadata
    for easy citation.
    """
    documents = [f"{entry['topic']}: {entry['text']}" for entry in knowledge_base]
    ids = [f"kb_{i}" for i in range(len(knowledge_base))]
    metadatas = [{"source": entry["source"], "topic": entry["topic"]} for entry in knowledge_base]

    collection.add(documents=documents, ids=ids, metadatas=metadatas)


def query_knowledge_base(collection, query_text, n_results=3):
    """Query the knowledge base for the most relevant entries to query_text."""
    return collection.query(query_texts=[query_text], n_results=n_results)


if __name__ == "__main__":
    client = get_chroma_client()
    embedding_function = get_embedding_function()
    collection = build_collection(client, embedding_function=embedding_function)

    if collection.count() == 0:
        print("Loading knowledge base into the collection...")
        load_knowledge_base_into_collection(collection)
        print(f"Loaded {len(KNOWLEDGE_BASE)} entries.")
    else:
        print(f"Collection already has {collection.count()} entries.")

    # Demonstrate it's working with a realistic code-review-relevant query
    query = "using string concatenation to build a SQL query"
    print(f"\nQuery: {query}")
    results = query_knowledge_base(collection, query, n_results=3)
    for doc, metadata, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        print(f"  (distance={distance:.4f}) [{metadata['source']} - {metadata['topic']}] {doc}")