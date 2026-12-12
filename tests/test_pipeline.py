"""
Tests for src/pipeline.py.

Covers the pure, GPU-independent functions in the pipeline:
retrieve_context(), clean_review_text(), is_python_file(), the
Python-only guard in review_diff(), and the retry/fallback resilience
in structure_review(). The model-loading and generation functions
require a GPU and the fine-tuned adapter, so they're marked
# pragma: no cover, consistent with how GPU-dependent code has been
handled all semester. For review_diff() and structure_review(), the
GPU-dependent pieces (generate_review, the outlines_model callable)
are mocked rather than exercised for real.
"""

from unittest.mock import MagicMock, patch

from src.pipeline import (
    clean_review_text,
    is_python_file,
    retrieve_context,
    review_diff,
    structure_review,
    ReviewIssues,
)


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
# is_python_file() TESTS
# ---------------------------------------------------------------------------


def test_is_python_file_accepts_py_and_pyi_extensions():
    """.py and .pyi files, at any depth, should count as Python."""
    for path in ["foo.py", "pkg/mod.py", "foo.pyi", "a/b/c.pyi"]:
        assert is_python_file(path) is True


def test_is_python_file_rejects_non_python_extensions():
    """Non-Python files (.c, .rst, .txt, no extension, etc.) should not be flagged as Python."""
    for path in ["foo.c", "README.rst", "notes.txt", "Makefile", "foo.pyx"]:
        assert is_python_file(path) is False


# ---------------------------------------------------------------------------
# review_diff() PYTHON-ONLY GUARD TESTS
#
# review_diff() short-circuits for non-Python files before touching
# retrieval, generation, or structuring at all -- added after a real PR
# test showed PEP 8 critiques being applied to .c/.rst files.
# ---------------------------------------------------------------------------


def test_review_diff_skips_non_python_file_without_touching_pipeline():
    """A non-Python file should short-circuit before retrieval, generation, or structuring run."""
    with patch("src.pipeline.retrieve_context") as mock_retrieve, \
         patch("src.pipeline.generate_review") as mock_generate, \
         patch("src.pipeline.structure_review") as mock_structure:
        result = review_diff(
            base_model=None, model=None, tokenizer=None,
            outlines_model=None, collection=None,
            file_path="docs/CHANGELOG.rst",
            diff_context="--- a/docs/CHANGELOG.rst\n+++ b/docs/CHANGELOG.rst\n+Fixed typo",
        )
        mock_retrieve.assert_not_called()
        mock_generate.assert_not_called()
        mock_structure.assert_not_called()

    assert result["structured"]["issues"] == []
    assert result["review_text"].startswith("Skipped:")
    assert result["file_path"] == "docs/CHANGELOG.rst"


def test_review_diff_runs_full_pipeline_for_python_file():
    """A Python file should go through retrieval, generation, and structuring as normal."""
    fake_structured = ReviewIssues(issues=[])
    with patch("src.pipeline.retrieve_context", return_value="some context") as mock_retrieve, \
         patch("src.pipeline.generate_review", return_value="No issues found.") as mock_generate, \
         patch("src.pipeline.structure_review", return_value=fake_structured) as mock_structure:
        result = review_diff(
            base_model=None, model=MagicMock(), tokenizer=MagicMock(),
            outlines_model=MagicMock(), collection=MagicMock(),
            file_path="src/utils.py",
            diff_context="--- a/src/utils.py\n+++ b/src/utils.py\n+def f(): pass",
        )
        mock_retrieve.assert_called_once()
        mock_generate.assert_called_once()
        mock_structure.assert_called_once()

    assert not result["review_text"].startswith("Skipped:")
    assert result["structured"] == {"issues": []}


# ---------------------------------------------------------------------------
# structure_review() RETRY/FALLBACK RESILIENCE TESTS
#
# structure_review() can fail to produce valid JSON within its token
# budget on unusually long/verbose reviews. It retries once at double
# the budget, then falls back to an empty issue list rather than
# crashing the whole pipeline.
# ---------------------------------------------------------------------------


def test_structure_review_returns_parsed_result_on_first_success():
    """Valid JSON on the first attempt should be parsed directly, with no retry."""
    outlines_model = MagicMock(
        return_value='{"issues": [{"line": 0, "comment": "Looks fine."}]}'
    )

    result = structure_review(outlines_model, "some review text")

    assert result.issues[0].comment == "Looks fine."
    outlines_model.assert_called_once()
    assert outlines_model.call_args.kwargs["max_new_tokens"] == 600


def test_structure_review_retries_once_with_double_budget_on_truncated_json():
    """Invalid/truncated JSON should trigger exactly one retry at double the token budget."""
    truncated = '{"issues": [{"line": 0, "comment": "cut off'
    valid = '{"issues": [{"line": 0, "comment": "ok"}]}'
    outlines_model = MagicMock(side_effect=[truncated, valid])

    result = structure_review(outlines_model, "some review text", max_new_tokens=600)

    assert outlines_model.call_count == 2
    first_kwargs = outlines_model.call_args_list[0].kwargs
    second_kwargs = outlines_model.call_args_list[1].kwargs
    assert first_kwargs["max_new_tokens"] == 600
    assert second_kwargs["max_new_tokens"] == 1200
    assert result.issues[0].comment == "ok"


def test_structure_review_falls_back_to_empty_issues_after_persistent_failure():
    """If both the original attempt and the retry fail to parse, fall back to an empty issue list instead of raising."""
    outlines_model = MagicMock(
        side_effect=['{"issues": [bad json', '{"issues": [still bad']
    )

    result = structure_review(outlines_model, "some review text")

    assert result.issues == []
    assert outlines_model.call_count == 2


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