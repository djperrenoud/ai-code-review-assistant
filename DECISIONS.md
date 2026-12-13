# Design Decisions

For this project I built an AI code review assistant, a fine tuned LLM that reviews GitHub PR diffs and produces structured review comments, grounded in PEP 8 and OWASP guidelines via retrieval, deployed on Modal with a Gradio frontend. Below are the key decisions made along the way, followed by an account of how the project actually went versus how I expected it to.

## Decision 1. Dataset and Metric

I considered building my own small diff and review dataset by hand versus using an existing dataset of real PR review comments. I'm using `ronantakizawa/github-codereview` from the Hugging Face Hub, real human review comments pulled from actual GitHub pull requests, labeled `is_negative` for clean code examples with no issues. I verified this label scheme directly before trusting it as ground truth, confirming that `is_negative` rows literally contain the placeholder "No issues found" as the reviewer comment with a quality score of 1.0 across every row I sampled.

For the metric, I considered scoring against the exact wording of the human reviewer's comment, which would need either an embedding similarity score or a judge model, versus a simpler binary signal. I'm using a binary correctness metric. A positive example counts as correct if the pipeline's structured output contains at least one issue, and a negative example counts as correct if it contains none. I did not try to match the specific content of what the human reviewer wrote.

**Pros**

* Real human review comments give an honest signal rather than one I shaped myself
* A binary flagged or not flagged metric is objective and reproducible without needing a judge model or an embedding similarity score
* The dataset already has a held out test split I could evaluate on without building my own split

**Cons**

* The metric only checks whether something was flagged at all, not whether the content was actually correct or relevant, which is why I separately spot checked review content by hand and found problems the metric alone couldn't catch, including a hallucinated citation and a prompt leakage bug
* The negative label only means the original human reviewer didn't comment further, not a guarantee the code is flawless, so some of the model's misses on negative examples are arguably defensible rather than wrong

## Decision 2. Base Model

I considered a larger general purpose instruct model versus a smaller code specialized one. I'm using Qwen2.5-Coder-3B-Instruct. It's code specialized out of the box, and small enough to fine tune and iterate on quickly within my Modal GPU budget, which mattered, since I ended up needing three full training iterations to get useful behavior.

**Pros**

* Code specialized pretraining gives it a head start over a general model
* Small enough for fast iteration, QLoRA fine tuning, and affordable inference

**Cons**

* Less raw reasoning capacity than a larger model, which likely contributes to some of the hallucinated or garbled output seen in evaluation

## Decision 3. Fine Tuning Approach

I considered full fine tuning versus QLoRA. I'm using QLoRA, 4 bit NF4 quantization with LoRA adapters. Full fine tuning of even a 3B model was not practical on the GPU budget and time I had, and LoRA adapters are small enough that I could train several versions and swap them without uploading the full model again each time.

**Pros**

* Fast and cheap enough to retrain three separate times as I diagnosed problems
* Adapter swapping made it easy to compare versions without touching the base model

**Cons**

* LoRA has less capacity than full fine tuning, which may be part of why a full behavioral fix required expanding target modules and rank rather than just more epochs

## Decision 4. Two Step Generate Then Structure Design

I considered having the model output structured JSON directly versus generating free text first and structuring it separately. I'm using two steps, a fine tuned free text generation pass followed by a separate structuring pass using the base model and Outlines for constrained JSON generation. Free text generation produces better review content, closer to how a human reviewer actually writes, and structuring is a more mechanical task that constrained decoding handles well on its own.

**Pros**

* Review content reads naturally rather than like a list of JSON fields
* Constrained generation guarantees valid JSON schema structure

**Cons**

* Two model calls per review instead of one, so more latency and more surface area for bugs
* The structuring step can still misread or garble complex multi point reviews, which I found directly in evaluation

## Decision 5. Retrieval Grounding

I considered relying purely on the fine tuned model versus grounding it in retrieved guidelines. I built a small ChromaDB collection of PEP 8 and OWASP Top 10 entries, queried per diff and injected into the review prompt. This gives the model concrete, citable guidelines to reference instead of purely learned patterns.

**Pros**

* Reviews can reference specific named guidelines rather than vague generalities
* Easy to extend later with more guideline sources without retraining

**Cons**

* Retrieval quality is only as good as the small hand built knowledge base, and in testing it didn't reliably surface the most relevant guideline for a given security issue

## Decision 6. Training Data Balance

My first two training runs used an imbalanced ratio of roughly one negative example for every three positive ones. I'm now using a balanced one to one ratio in version 3, along with a higher LoRA rank and MLP projections added to the target modules. The imbalanced version produced a model that almost never correctly recognized clean code, 0 out of 10 negative examples correct in early evaluation. I ruled out decoding and prompt issues first through targeted testing before concluding this was an actual training data problem.

**Pros**

* Fixed the worst failure mode, negative accuracy went from 0/10 to 6/10 on the original small eval, and held up at 21/50 on the larger one

**Cons**

* Still far from solved, the larger evaluation showed this remains the model's weakest area

## Decision 7. Evaluation Scale

I started with a 20 example evaluation for fast iteration. Once version 3 looked promising at 70%, I scaled up to a 100 example evaluation, 50 positive and 50 negative, pulled from the dataset's held out test split. A 20 example result has a very wide confidence interval, roughly 46 to 88% for a 70% result, too wide to trust as a real measurement.

**Pros**

* A 100 example result gives a meaningfully tighter confidence interval, roughly 60 to 78%
* Splitting the result by category, rather than reporting one blended number, revealed the real finding, a 96% positive versus 42% negative asymmetry that the small eval had only hinted at

## Decision 8. Deployment Platform

I considered a few serverless GPU options and chose Modal. I'm running a persistent service that keeps the model warm across requests rather than reloading it per call, exposed as a real FastAPI app so I get automatic Swagger documentation at `/docs`, satisfying the rubric's preference for auto generated documentation without hand maintaining a separate API spec.

**Pros**

* Warm containers avoid paying the roughly 20 second model load cost on every request
* FastAPI gives working, accurate API documentation for free

**Cons**

* Containers scale down after 5 minutes idle, so the first request after a gap still pays the cold start cost, something I hit directly while testing the frontend

## Decision 9. Frontend Scope

I considered building a full GitHub webhook bot that automatically comments on PRs versus a simpler interface. I built a Gradio app that accepts either a pasted raw diff or a GitHub PR URL, fetching the PR's changed files through GitHub's public API and reviewing each one. A full webhook bot is a meaningfully larger engineering surface, with authentication, webhook infrastructure, rate limiting, and posting comments back, that wasn't the actual point of this project.

**Pros**

* Keeps the scope focused on the model and pipeline rather than OAuth and webhook plumbing
* Still demonstrates a realistic end to end workflow against real PRs

**Cons**

* Doesn't demonstrate the fully automated reviewer bot experience a real deployment would eventually need

---

### Explain Your Work

### How Things Went Versus My Plan

The overall architecture held up. Two step generation and structuring, retrieval grounding, QLoRA fine tuning, but several things changed once I actually started testing against real output rather than just reading training logs.

The biggest pivot was discovering that my version 2 model's apparent 45% accuracy had three separate causes tangled together. A decoding setting, a gap in the structuring prompt's few shot examples, and a training data imbalance. I isolated each one with targeted tests before touching training again, since fixing the wrong thing first would have wasted a full retrain cycle.

A second real pivot was discovering, only after a batch evaluation actually crashed mid run, that the structuring step could run out of token budget on an unusually long review and raise an uncaught error that killed the entire evaluation and lost everything already completed. I hadn't planned for this as nothing in the smaller 20 example eval had surfaced it, and it directly changed how I built the larger evaluation script, with per example error isolation so one bad case can't take down the whole run.

A third pivot came from testing against a real GitHub pull request rather than only the held out dataset. The dataset is Python only, so I never noticed that the pipeline had no concept of file type at all until a C codebase PR came back with PEP 8 critiques applied to C code.

I also tried and then reverted a fix, adding few shot examples to the review prompt to curb the model's tendency to invent issues on clean code. It didn't work and the model still fabricated issues on trivial clean code right after seeing an example of the correct behavior. It also introduced a new problem, a specific detail from my own example leaking verbatim into an unrelated review. That told me the false positive bias is in the adapter's weights, not something a prompt change can fix.

The largest change came last. Version 3 settled at 69% overall, 96% on positives and 42% on negatives, and I nearly accepted that as the model's ceiling. Before doing that I checked whether the pipeline was actually measuring what I thought it was. Three separate problems turned up, none of them the one I expected.

The first was a bug. `generate_review` stripped the prompt off the model's output by slicing the decoded string at the character length of the original prompt. But the tokenizer truncates prompts at `max_length`, so whenever a diff was long enough to be truncated, the decoded prompt was shorter than the original string and the slice ate the front of the review instead. I confirmed it without a GPU by comparing character counts directly. On a long diff the overshoot was 19,041 characters, which erased the review entirely. Shorter overshoots produced reviews starting mid sentence, which I had been misreading as the model being vague. Fixing it changed the content of nearly every review and moved the headline score not at all, which was its own lesson about what that metric could see.

The second was a mismatch between training and inference. The training prompt had no retrieved guidelines block and never applied the chat template, while inference injected a guidelines block and fed raw text to an instruction tuned model. So the model had never been trained to read the block it was being handed, which explains why it ignored its grounding, and it was being driven as a plain text completer, which explains why it sometimes continued the diff instead of reviewing it.

The third was data composition. I checked what my positive examples were actually made of and found 64% `suggestion` and 14% `question` against 8% `bug` and 3% `security`. I had fine tuned a model on stylistic opinion and then been surprised when it produced stylistic opinion. Sampling the `security` examples showed design discussions and encoding concerns rather than vulnerabilities, so that label could not have taught security detection no matter how I weighted it.

Version 4 addressed all three. The chat template is now applied identically in training and inference, the guidelines block is in the training prompt, positives are filtered to `bug`, `refactor`, and `performance` at quality 0.8 or above, and roughly 300 synthetic examples built from the knowledge base were mixed in, each one citing its guideline by name so the retrieved block carries real signal. Overall accuracy went from 69% to 94%, with negative accuracy going from 42% to 100%. Positive accuracy fell from 96% to 88%, which I predicted before running the evaluation. Five of the six new misses are cases where the human comment was a nit, a process request, or a conversation rather than a defect, so the model declining to flag them is defensible rather than wrong.

With the model finally reading its context, retrieval became the bottleneck. I measured that rather than assuming it. On a diff containing four defects, retrieval correctly surfaced the Injection guideline and the model used it, but the guidelines for camelCase naming and for bare except clauses were never retrieved at all, even when I raised the result count. Embedding an entire diff as a single vector lets a semantically loud line crowd out quiet ones. Querying each added line separately and merging the results fixed the bare except case, and rerunning the evaluation confirmed it cost nothing, moving 94% to 95% with negatives still at 100%.

One thing I tried and could not fix. The model reports a single issue per diff even when several relevant guidelines are in its context. Every training example teaches one issue per diff, so I tried instructing it to produce a numbered list instead. The output was byte identical across three separate deployments. That is a property of the training data rather than of the prompt, and it would need a retrain with examples containing several defects at once to change.

### Why I Tested What I Tested

I moved from 20 to 100 examples specifically because a 20 example result wasn't precise enough to trust, and I split results by category rather than reporting one blended accuracy number because the blended number actively hid the project's most important finding. I also spot checked actual review content rather than only trusting the binary accuracy metric, since the metric only checks whether something was flagged, not whether what it said was true, and that's exactly how I found the hallucinated citation and the few shot leakage bug. Testing against a real external pull request, rather than only the held out dataset split, was deliberate too, since the dataset can only ever tell me about failure modes it happens to contain.

Late in the project I built a second evaluation, because the first one had stopped being informative. The binary metric scores a mangled fragment and a clean, correct review exactly the same. It reported 69% both before and after a bug fix that visibly changed nearly every review. So I wrote twenty snippets, each containing one defect covered by a specific knowledge base entry, and deliberately shaped them differently from my synthetic training examples. String interpolation instead of string concatenation, SHA 1 instead of MD5, inequality instead of equality. Scored by hand the model caught 11 of them. An automated keyword check scored 15, which is precisely why I read the outputs instead of trusting it.

That second number describes what the project claims to do far better than 95% does, and it also showed me where generalization stops. The catches cluster on code shapes close to the training examples, often reproducing the training phrasing nearly word for word. The misses cluster where the shape moved, a credential hidden inside a config dict rather than assigned at module level, or `urlopen` rather than `requests.get`. The one guideline with no synthetic example behind it was missed. Three outputs were confidently wrong, including advice to broaden an exception clause rather than log it, and an inverted statement of the class naming rule.

### What I'd Do With More Time

* Expand synthetic coverage beyond a single code shape per guideline. The guideline evaluation showed catches are tightly coupled to the shape the model trained on, so varying the structure rather than only the identifier names should be where generalization comes from.
* Train for multi issue reviews. Every example in the current mix teaches one issue per diff, so the model reports one even when several guidelines apply, and instructing it otherwise does not work.
* Keep improving retrieval. Hybrid line level querying raised recall meaningfully, but the guideline evaluation still surfaced the correct entry only 6 times out of 20, so the model is often catching defects from its weights rather than from its grounding.
* Add knowledge base entries for defects that currently have no guideline at all, starting with mutable default arguments, which the model misses because nothing in the knowledge base describes it.
* Run the frontier API baseline comparison, the same diffs through a general purpose model zero shot, to get a real answer to why a fine tuned pipeline is worth it over just calling an existing API.
* Build a richer evaluation metric that compares the structured output against the actual human reviewer's comment, using something like embedding similarity or a judge model, rather than only checking whether something was flagged at all. The binary metric can't tell a genuinely relevant catch from a vague or hallucinated one, which is exactly why I had to spot check content by hand to find the hallucination and leakage problems in the first place.