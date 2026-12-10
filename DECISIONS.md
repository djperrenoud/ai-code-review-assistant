# Design Decisions

For this project I built an AI code review assistant — a fine-tuned LLM that reviews GitHub PR diffs and produces structured review comments, grounded in PEP 8 and OWASP guidelines via retrieval, deployed on Modal with a Gradio frontend. Below are the key decisions made along the way, followed by an account of how the project actually went versus how I expected it to.

## Decision 1: Dataset and Metric

I considered building my own small diff and review dataset by hand versus using an existing dataset of real PR review comments. I'm using `ronantakizawa/github-codereview` from the Hugging Face Hub — real human review comments pulled from actual GitHub pull requests, labeled `is_negative` for clean-code examples with no issues. I verified this label scheme directly before trusting it as ground truth, confirming that `is_negative` rows literally contain the placeholder "No issues found" as the reviewer comment with a quality score of 1.0 across every row I sampled.

For the metric, I considered scoring against the exact wording of the human reviewer's comment, which would need either an embedding similarity score or a judge model, versus a simpler binary signal. I'm using a binary correctness metric — a positive example counts as correct if the pipeline's structured output contains at least one issue, and a negative example counts as correct if it contains none. I did not try to match the specific content of what the human reviewer wrote.

**Pros**
- Real human review comments give an honest signal rather than one I shaped myself
- A binary flagged/not-flagged metric is objective and reproducible without needing a judge model or an embedding similarity score
- The dataset already has a held-out test split I could evaluate on without building my own split

**Cons**
- The metric only checks whether something was flagged at all, not whether the content was actually correct or relevant — which is why I separately spot-checked review content by hand and found problems the metric alone couldn't catch, including a hallucinated citation and a prompt leakage bug
- The negative label only means the original human reviewer didn't comment further, not a guarantee the code is flawless, so some of the model's misses on negative examples are arguably defensible rather than wrong

## Decision 2: Base Model

I considered a larger general-purpose instruct model versus a smaller code-specialized one. I'm using Qwen2.5-Coder-3B-Instruct. It's code-specialized out of the box, and small enough to fine-tune and iterate on quickly within my Modal GPU budget — which mattered, since I ended up needing three full training iterations to get useful behavior.

**Pros**
- Code-specialized pretraining gives it a head start over a general model
- Small enough for fast iteration, QLoRA fine-tuning, and affordable inference

**Cons**
- Less raw reasoning capacity than a larger model, which likely contributes to some of the hallucinated or garbled output seen in evaluation

## Decision 3: Fine-Tuning Approach

I considered full fine-tuning versus QLoRA. I'm using QLoRA — 4-bit NF4 quantization with LoRA adapters. Full fine-tuning of even a 3B model was not practical on the GPU budget and time I had, and LoRA adapters are small enough that I could train several versions and swap them without re-uploading the full model each time.

**Pros**
- Fast and cheap enough to retrain three separate times as I diagnosed problems
- Adapter swapping made it easy to compare versions without touching the base model

**Cons**
- LoRA has less capacity than full fine-tuning, which may be part of why a full behavioral fix required expanding target modules and rank rather than just more epochs

## Decision 4: Two-Step Generate-Then-Structure Design

I considered having the model output structured JSON directly versus generating free text first and structuring it separately. I'm using two steps — a fine-tuned free-text generation pass followed by a separate structuring pass using the base model and Outlines for constrained JSON generation. Free-text generation produces better review content, closer to how a human reviewer actually writes, and structuring is a more mechanical task that constrained decoding handles well on its own.

**Pros**
- Review content reads naturally rather than like a list of JSON fields
- Constrained generation guarantees valid JSON schema structure

**Cons**
- Two model calls per review instead of one — more latency and more surface area for bugs
- The structuring step can still misread or garble complex multi-point reviews, which I found directly in evaluation

## Decision 5: Retrieval Grounding

I considered relying purely on the fine-tuned model versus grounding it in retrieved guidelines. I built a small ChromaDB collection of PEP 8 and OWASP Top 10 entries, queried per diff and injected into the review prompt. This gives the model concrete, citable guidelines to reference instead of purely learned patterns.

**Pros**
- Reviews can reference specific named guidelines rather than vague generalities
- Easy to extend later with more guideline sources without retraining

**Cons**
- Retrieval quality is only as good as the small hand-built knowledge base, and in testing it didn't reliably surface the most relevant guideline for a given security issue

## Decision 6: Training Data Balance

My first two training runs used an imbalanced ratio of roughly one negative example for every three positive ones. I'm now using a balanced 1:1 ratio in version 3, along with a higher LoRA rank and MLP projections added to the target modules. The imbalanced version produced a model that almost never correctly recognized clean code — 0 out of 10 negative examples correct in early evaluation. I ruled out decoding and prompt issues first through targeted testing before concluding this was an actual training-data problem.

**Pros**
- Fixed the worst failure mode — negative accuracy went from 0/10 to 6/10 on the original small eval, and held up at 21/50 on the larger one

**Cons**
- Still far from solved — the larger evaluation showed this remains the model's weakest area

## Decision 7: Evaluation Scale

I started with a 20-example evaluation for fast iteration. Once version 3 looked promising at 70%, I scaled up to a 100-example evaluation (50 positive, 50 negative) pulled from the dataset's held-out test split. A 20-example result has a very wide confidence interval — roughly 46–88% for a 70% result — too wide to trust as a real measurement.

**Pros**
- A 100-example result gives a meaningfully tighter confidence interval, roughly 60–78%
- Splitting the result by category, rather than reporting one blended number, revealed the real finding — a 96% positive versus 42% negative asymmetry that the small eval had only hinted at

## Decision 8: Deployment Platform

I considered a few serverless GPU options and chose Modal. I'm running a persistent service that keeps the model warm across requests rather than reloading it per call, exposed as a real FastAPI app so I get automatic Swagger documentation at `/docs` — satisfying the rubric's preference for auto-generated documentation without hand-maintaining a separate API spec.

**Pros**
- Warm containers avoid paying the ~20 second model-load cost on every request
- FastAPI gives working, accurate API documentation for free

**Cons**
- Containers scale down after 5 minutes idle, so the first request after a gap still pays the cold-start cost — something I hit directly while testing the frontend

## Decision 9: Frontend Scope

I considered building a full GitHub webhook bot that automatically comments on PRs versus a simpler interface. I built a Gradio app that accepts either a pasted raw diff or a GitHub PR URL, fetching the PR's changed files through GitHub's public API and reviewing each one. A full webhook bot is a meaningfully larger engineering surface — authentication, webhook infrastructure, rate limiting, posting comments back — that wasn't the actual point of this project.

**Pros**
- Keeps the scope focused on the model and pipeline rather than OAuth and webhook plumbing
- Still demonstrates a realistic end-to-end workflow against real PRs

**Cons**
- Doesn't demonstrate the fully automated reviewer-bot experience a real deployment would eventually need

---

## Explain Your Work

### How Things Went Versus My Plan

The overall architecture held up — two-step generation and structuring, retrieval grounding, QLoRA fine-tuning — but several things changed once I actually started testing against real output rather than just reading training logs.

The biggest pivot was discovering that my version 2 model's apparent 45% accuracy had three separate causes tangled together: a decoding setting, a gap in the structuring prompt's few-shot examples, and a genuine training-data imbalance. I isolated each one with targeted tests before touching training again, since fixing the wrong thing first would have wasted a full retrain cycle.

A second real pivot was discovering, only after a batch evaluation actually crashed mid-run, that the structuring step could run out of token budget on an unusually long review and raise an uncaught error that killed the entire evaluation and lost everything already completed. I hadn't planned for this — nothing in the smaller 20-example eval had surfaced it — and it directly changed how I built the larger evaluation script, with per-example error isolation so one bad case can't take down the whole run.

A third pivot came from testing against a real GitHub pull request rather than only the held-out dataset. The dataset is Python-only, so I never noticed that the pipeline had no concept of file type at all until a C codebase PR came back with PEP 8 critiques applied to C code. That's an easy fix — a file extension check — but I would not have found it without testing against something the dataset never exposed me to.

I also tried and then reverted a fix: adding few-shot examples to the review prompt to curb the model's tendency to invent issues on clean code. It didn't work — the model still fabricated issues on trivial clean code right after seeing an example of the correct behavior — and it introduced a new problem, a specific detail from my own example leaking verbatim into an unrelated review. That told me the false-positive bias is in the adapter's weights, not something a prompt change can fix.

### Why I Tested What I Tested

I moved from 20 to 100 examples specifically because a 20-example result wasn't precise enough to trust, and I split results by category rather than reporting one blended accuracy number because the blended number actively hid the project's most important finding. I also spot-checked actual review content rather than only trusting the binary accuracy metric, since the metric only checks whether something was flagged, not whether what it said was true — and that's exactly how I found the hallucinated citation and the few-shot leakage bug. Testing against a real external pull request, rather than only the held-out dataset split, was deliberate too, since the dataset can only ever tell me about failure modes it happens to contain.

### What I'd Do With More Time

- Build the DPO preference dataset using the model's own current false-positive outputs as rejected examples, paired against "No issues found" as chosen, to directly target the negative-accuracy gap rather than hoping more of the same kind of training data fixes it.
- Fix the retrieval step so it's aware of file type, skipping or adjusting PEP 8 and OWASP grounding entirely for non-Python files, rather than only skipping the review step after the fact.
- Run the frontier-API baseline comparison — the same diffs through a general-purpose model zero-shot — to get a real answer to why a fine-tuned pipeline is worth it over just calling an existing API.
- Build a richer evaluation metric that compares the structured output against the actual human reviewer's comment, using something like embedding similarity or a judge model, rather than only checking whether something was flagged at all. The binary metric can't tell a genuinely relevant catch from a vague or hallucinated one, which is exactly why I had to spot-check content by hand to find the hallucination and leakage problems in the first place.