"""
Gradio frontend for the AI Code Review Assistant.

This file has no model-loading, GPU, or training dependencies at all —
it only talks HTTP to the deployed Modal endpoint (src/deploy.py), the
same way any other client of the API would.

Two input modes:
  1. Paste a raw diff directly (file path + diff text).
  2. Paste a GitHub PR URL — the app fetches the PR's changed files via
     GitHub's REST API and reviews each file's diff through the same
     deployed endpoint.
"""

import re

import gradio as gr
import requests

API_URL = "https://dylanperrenoud35--code-review-api-codereviewservice-web.us-east.modal.run"

MAX_FILES_PER_PR = 10  # cap to keep a large PR from taking forever / timing out the UI




def parse_pr_url(pr_url):
    """Extract (owner, repo, pr_number) from a GitHub PR URL."""
    match = re.match(r"https?://github\.com/([^/]+)/([^/]+)/pull/(\d+)", pr_url.strip())
    if not match:
        return None
    owner, repo, pr_number = match.groups()
    return owner, repo, pr_number


def review_raw_diff(file_path, diff_context):
    if not file_path.strip() or not diff_context.strip():
        yield "Please provide both a file path and diff content."
        return

    yield "Reviewing... (first request after idle time can take 60-90s while the model container starts up)"

    try:
        response = requests.post(
            f"{API_URL}/review",
            json={"file_path": file_path, "diff_context": diff_context},
            timeout=120,
        )
        response.raise_for_status()
    except requests.RequestException as e:
        yield f"Error calling the review API: {e}"
        return

    yield format_result(response.json())


def review_pr(pr_url):
    parsed = parse_pr_url(pr_url)
    if parsed is None:
        yield "That doesn't look like a GitHub PR URL. Expected format: https://github.com/owner/repo/pull/123"
        return

    owner, repo, pr_number = parsed

    yield f"Fetching changed files for {owner}/{repo}#{pr_number}..."

    try:
        files_response = requests.get(
            f"https://api.github.com/repos/{owner}/{repo}/pulls/{pr_number}/files",
            timeout=30,
        )
        files_response.raise_for_status()
    except requests.RequestException as e:
        yield f"Error fetching PR files from GitHub: {e}"
        return

    files = files_response.json()
    if not files:
        yield "No changed files found in this PR."
        return

    truncated_notice = ""
    if len(files) > MAX_FILES_PER_PR:
        truncated_notice = f"\n\n_Showing the first {MAX_FILES_PER_PR} of {len(files)} changed files._"
        files = files[:MAX_FILES_PER_PR]

    sections = []
    for i, file in enumerate(files, start=1):
        file_path = file["filename"]
        diff_context = file.get("patch")

        yield "\n\n---\n\n".join(sections) + (
            f"\n\n---\n\n**Reviewing {file_path}... ({i}/{len(files)})**\n\n"
            "_(first request after idle time can take 60-90s while the model container starts up)_"
        )

        if diff_context is None:
            sections.append(f"## {file_path}\n\n_No text diff available for this file (binary or too large)._")
            continue

        try:
            response = requests.post(
                f"{API_URL}/review",
                json={"file_path": file_path, "diff_context": diff_context},
                timeout=120,
            )
            response.raise_for_status()
            result_text = format_result(response.json())
        except requests.RequestException as e:
            result_text = f"Error reviewing this file: {e}"

        sections.append(f"## {file_path}\n\n{result_text}")

    yield "\n\n---\n\n".join(sections) + truncated_notice

def format_result(result):
    issues = result["structured"]["issues"]
    if not issues:
        if result.get("review_text", "").startswith("Skipped:"):
            return f"_{result['review_text']}_"
        return "**No issues found.**"

    lines = [f"**{len(issues)} issue(s) found:**\n"]
    for i, issue in enumerate(issues, start=1):
        line_note = f" (line {issue['line']})" if issue["line"] else ""
        lines.append(f"{i}. {issue['comment']}{line_note}")
    return "\n".join(lines)


with gr.Blocks(title="AI Code Review Assistant") as demo:
    gr.Markdown(
        "# AI Code Review Assistant\n"
        "Fine-tuned Qwen2.5-Coder-3B (QLoRA), grounded in PEP 8 and OWASP guidelines via retrieval. "
        "Review a raw diff directly, or paste a GitHub PR URL to review every changed file."
    )

    with gr.Tab("Paste a diff"):
        file_path_input = gr.Textbox(label="File path", placeholder="e.g. src/utils.py")
        diff_input = gr.Textbox(label="Diff", lines=12, placeholder="Paste a unified diff here...")
        diff_button = gr.Button("Review diff", variant="primary")
        diff_output = gr.Markdown()
        diff_button.click(fn=review_raw_diff, inputs=[file_path_input, diff_input], outputs=diff_output)

    with gr.Tab("GitHub PR URL"):
        pr_url_input = gr.Textbox(label="PR URL", placeholder="https://github.com/owner/repo/pull/123")
        pr_button = gr.Button("Review PR", variant="primary")
        pr_output = gr.Markdown()
        pr_button.click(fn=review_pr, inputs=pr_url_input, outputs=pr_output)


if __name__ == "__main__":
    demo.launch()