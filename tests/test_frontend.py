from unittest.mock import MagicMock, patch

import pytest

from src.frontend import parse_pr_url, format_result, review_raw_diff, review_pr


class TestParsePrUrl:
    def test_valid_pr_url(self):
        assert parse_pr_url("https://github.com/python/cpython/pull/28766") == (
            "python", "cpython", "28766"
        )

    def test_valid_pr_url_http(self):
        assert parse_pr_url("http://github.com/foo/bar/pull/1") == ("foo", "bar", "1")

    def test_strips_whitespace(self):
        assert parse_pr_url("  https://github.com/foo/bar/pull/1  ") == ("foo", "bar", "1")

    def test_rejects_non_pr_github_url(self):
        assert parse_pr_url("https://github.com/python/cpython/issues/123") is None

    def test_rejects_non_github_url(self):
        assert parse_pr_url("https://gitlab.com/python/cpython/pull/123") is None

    def test_rejects_malformed_url(self):
        assert parse_pr_url("not a url at all") is None

    def test_rejects_empty_string(self):
        assert parse_pr_url("") is None


class TestFormatResult:
    def test_no_issues_found(self):
        result = {"review_text": "Looks good.", "structured": {"issues": []}}
        assert format_result(result) == "**No issues found.**"

    def test_skipped_non_python_file(self):
        result = {
            "review_text": "Skipped: this tool reviews Python code only, and this file isn't Python.",
            "structured": {"issues": []},
        }
        output = format_result(result)
        assert output.startswith("_Skipped:")
        assert "No issues found" not in output

    def test_single_issue_no_line_number(self):
        result = {"structured": {"issues": [{"comment": "Missing docstring.", "line": 0}]}}
        output = format_result(result)
        assert "1 issue(s) found" in output
        assert "Missing docstring." in output
        assert "(line" not in output

    def test_single_issue_with_line_number(self):
        result = {"structured": {"issues": [{"comment": "Possible division by zero.", "line": 42}]}}
        output = format_result(result)
        assert "(line 42)" in output

    def test_multiple_issues_numbered_in_order(self):
        result = {
            "structured": {
                "issues": [
                    {"comment": "First issue.", "line": 1},
                    {"comment": "Second issue.", "line": 2},
                ]
            }
        }
        output = format_result(result)
        assert "2 issue(s) found" in output
        assert output.index("First issue") < output.index("Second issue")
        assert "1. First issue." in output
        assert "2. Second issue." in output


class TestReviewRawDiff:
    def test_rejects_missing_file_path(self):
        gen = review_raw_diff("", "some diff")
        assert next(gen) == "Please provide both a file path and diff content."
        with pytest.raises(StopIteration):
            next(gen)

    def test_rejects_missing_diff(self):
        gen = review_raw_diff("src/utils.py", "   ")
        assert next(gen) == "Please provide both a file path and diff content."

    def test_yields_loading_message_then_result(self):
        mock_response = MagicMock()
        mock_response.json.return_value = {"structured": {"issues": []}}
        mock_response.raise_for_status.return_value = None
        with patch("src.frontend.requests.post", return_value=mock_response):
            gen = review_raw_diff("src/utils.py", "+def f(): pass")
            first = next(gen)
            assert "Reviewing" in first
            second = next(gen)
            assert second == "**No issues found.**"

    def test_handles_request_exception(self):
        import requests
        with patch("src.frontend.requests.post", side_effect=requests.RequestException("boom")):
            gen = review_raw_diff("src/utils.py", "+def f(): pass")
            next(gen)  # "Reviewing..." message
            error_msg = next(gen)
            assert "Error calling the review API" in error_msg


class TestReviewPr:
    def test_rejects_non_pr_url(self):
        gen = review_pr("https://github.com/foo/bar")
        msg = next(gen)
        assert "doesn't look like a GitHub PR URL" in msg

    def test_handles_github_fetch_failure(self):
        import requests
        with patch("src.frontend.requests.get", side_effect=requests.RequestException("down")):
            gen = review_pr("https://github.com/foo/bar/pull/1")
            next(gen)  # "Fetching changed files..." message
            error_msg = next(gen)
            assert "Error fetching PR files from GitHub" in error_msg

    def test_handles_no_changed_files(self):
        mock_response = MagicMock()
        mock_response.json.return_value = []
        mock_response.raise_for_status.return_value = None
        with patch("src.frontend.requests.get", return_value=mock_response):
            gen = review_pr("https://github.com/foo/bar/pull/1")
            next(gen)
            msg = next(gen)
            assert "No changed files found" in msg