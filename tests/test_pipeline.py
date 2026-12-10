"""
Tests for src/pipeline.py.

Tests cover retrieve_context() and clean_review_text(), the two pure,
GPU-independent functions in the pipeline. The model-loading and
generation functions require a GPU and the fine-tuned adapter, so they're
marked # pragma: no cover, consistent with how GPU-dependent code has
been handled all semester.
"""

from src.pipeline import clean_review_text, retrieve_context


# ---------------------------------------------------------------------------
# FAKE CHROMA COLLECTION
# A minimal stand-in so retrieve_context() can be tested without a real
# Chroma database or embedding model.
# ---------------------------------------------------------------------------


class FakeCollection:
    """A stand-in for a Chroma collection, returning a fixed query result."""

    def __init__(self, documents, metadatas):
        self._documents = documents
        self._metadatas = metadatas

    def query(self, query_texts, n_results):
        return {
            "documents": [self._documents[:n_results]],
            "metadatas": [self._metadatas[:n_results]],
        }


# ---------------------------------------------------------------------------
# retrieve_context() TESTS
# ---------------------------------------------------------------------------


def test_retrieve_context_formats_single_result():
    """A single retrieved entry should be formatted with its topic and content."""
    collection = FakeCollection(
        documents=["Injection: Injection flaws occur when untrusted data is sent to an interpreter."],
        metadatas=[{"source": "OWASP Top 10", "topic": "Injection"}],
    )

    result = retrieve_context(collection, "some diff text", n_results=1)

    assert result == "- [Injection]: Injection flaws occur when untrusted data is sent to an interpreter."


def test_retrieve_context_formats_multiple_results():
    """Multiple retrieved entries should each appear on their own line."""
    collection = FakeCollection(
        documents=[
            "Indentation: Use 4 spaces per indentation level.",
            "Class Naming: Class names should normally use CapWords.",
        ],
        metadatas=[
            {"source": "PEP 8", "topic": "Indentation"},
            {"source": "PEP 8", "topic": "Class Naming"},
        ],
    )

    result = retrieve_context(collection, "some diff text", n_results=2)

    lines = result.split("\n")
    assert len(lines) == 2
    assert lines[0] == "- [Indentation]: Use 4 spaces per indentation level."
    assert lines[1] == "- [Class Naming]: Class names should normally use CapWords."


def test_retrieve_context_handles_document_without_colon_separator():
    """A document with no ': ' separator should be used as-is, not crash."""
    collection = FakeCollection(
        documents=["A document with no colon separator"],
        metadatas=[{"source": "Test", "topic": "NoColon"}],
    )

    result = retrieve_context(collection, "some diff text", n_results=1)

    assert result == "- [NoColon]: A document with no colon separator"


def test_retrieve_context_truncates_long_diff_for_query():
    """The query sent to the collection should be truncated to 500 characters."""
    collection = FakeCollection(
        documents=["Indentation: Use 4 spaces per indentation level."],
        metadatas=[{"source": "PEP 8", "topic": "Indentation"}],
    )
    long_diff = "x" * 1000

    # Patch query to capture what it was actually called with
    captured = {}
    original_query = collection.query

    def capturing_query(query_texts, n_results):
        captured["query_texts"] = query_texts
        return original_query(query_texts, n_results)

    collection.query = capturing_query

    retrieve_context(collection, long_diff, n_results=1)

    assert len(captured["query_texts"][0]) == 500


# ---------------------------------------------------------------------------
# clean_review_text() TESTS
# ---------------------------------------------------------------------------


def test_clean_review_text_strips_empty_code_fence():
    """An empty markdown code fence before the real comment should be removed."""
    text = "```suggestion\n```\n\nI think we can simplify this."

    result = clean_review_text(text)

    assert result == "I think we can simplify this."


def test_clean_review_text_leaves_non_empty_code_fence_alone():
    """A code fence with real content inside should NOT be stripped."""
    text = "```python\nreturn x + 1\n```\n\nUse this instead."

    result = clean_review_text(text)

    assert "return x + 1" in result


def test_clean_review_text_handles_text_with_no_code_fence():
    """Plain text with no code fence at all should be returned unchanged (aside from stripping whitespace)."""
    text = "  2 spaces before return  "

    result = clean_review_text(text)

    assert result == "2 spaces before return"


def test_clean_review_text_empty_string_returns_empty_string():
    """An empty string should remain empty, not error."""
    result = clean_review_text("")

    assert result == ""


# ---------------------------------------------------------------------------
# Module importability check
# ---------------------------------------------------------------------------


def test_pipeline_module_is_importable_without_a_gpu():
    """
    Confirm that importing src.pipeline doesn't itself require a GPU or
    trigger any model loading -- only calling the model-loading/generation
    functions should need that.
    """
    import src.pipeline  # noqa: F401