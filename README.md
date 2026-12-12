# SwitchYard

## The problem

Teams pay for an expensive language model on every request, but many requests are easy enough for a cheaper model. Today people pick the cheaper model by gut feel, and nobody checks later whether quality quietly dropped.

Here is a small example. Say a support bot sorts messages into intents like "refund", "cancel order" or "track package". A large model might get 95% of them right and a small one 93%. Is that 2-point gap real, or just noise from a small test set? Does the small model fall apart on messages with typos, or on messages that mix Hindi and English? And six months later, after the provider updates the model, is it still 93%? Most teams never find out.

## What I built

SwitchYard has two parts. The first is a benchmark harness: you give it a labeled dataset, it runs every example through several models, and it reports quality, cost and speed. Its job is to name the cheapest model that is statistically no worse than the best one, within a margin you choose. If the data is too small to tell, it should say so instead of guessing. The second part is a small gateway, a web server that speaks the same API as OpenAI. It reads the harness's decision, sends each request to the chosen model, falls back to another model when a call fails, and re-checks quality over time.

Tools like LiteLLM, Portkey and OpenRouter let you set up routing rules by hand. I built SwitchYard because I wanted the rules to come from measured evidence, and to keep being checked after they are set.

**Status: phase 2 of 6.** The harness runs real datasets through real free-tier and local models, and now turns the results into a routing decision with confidence intervals, or says "not enough evidence". The decision is written to a policy file that the gateway will read in phase 3. The full plan is in [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).

## How it works

Here is one benchmark run from start to finish.

**1. A dataset.** A dataset is a folder with a `manifest.toml` and an `examples.jsonl`. The manifest names the task, the allowed labels, the prompt, and the data's source, license and citation. Each line of the JSONL file is one example: an id, the input text, the gold answer, and optional slice tags like `typo` or `code_mixed`. Loading checks everything and lists every problem with its line number. The first dataset is [BANKING77](data/banking77/NOTICE.md), 13,083 online-banking messages labeled with 77 intents. It is CC BY 4.0, and I checked the license before using it.

**2. Splits and a locked test set.** Examples are divided into a dev set, which I build and tune on, and a test set, which is only for final reports. If the source has official splits I keep them; otherwise a hash of each example id decides, so adding data never moves old examples. Tuning code is only ever given a `DevSet` type. Getting the test set needs `purpose="final_report"`, every access is logged, and a second look with the same settings is refused. A leakage check finds dev/test pairs that are identical or nearly identical after normalising the text. On BANKING77 it found that 151 of the 3,080 test messages (4.9%) have a near copy in the dev split.

**3. Providers.** Groq, OpenRouter, Gemini and a local Ollama model all accept the same OpenAI-style request, so one adapter talks to all of them. The adapter turns every kind of failure into a named error: rate limit (HTTP 429), outage, timeout, bad request, bad key, payment required, unreadable reply. That way the code above it knows what to do with each one. [config/models.toml](config/models.toml) lists each model with its provider, whether it is free for me, and its list price, along with where and when I read that price.

**4. Guards.** Before any call, two guards check it. The spend guard refuses paid models unless `ALLOW_PAID_CALLS=true`, and otherwise reserves the worst-case cost against a hard cap. The quota guard counts requests per provider per day and stops before the free-tier limit. Both keep their counts in SQLite with a single atomic update, so the limits hold even when many calls run at once or several runs share a database. Calls also pass through a client-side rate limiter, and failures that may go away on their own are retried with exponential backoff and random jitter.

**5. Scoring and storage.** Each answer is scored strictly. For classification, the answer has to name exactly one valid label. For extraction, the JSON fields are compared one by one. A truncated answer always counts as wrong. Every result is stored with its tokens, two costs and latency. "Billed" cost is what I actually paid. "List" cost is what the same tokens would cost at the model's paid price, which is what makes free models comparable. A call that fails is stored as a wrong answer, so failures count against the model. Finished rows are skipped when a run resumes, and an exact cache reuses answers across runs.

**6. The decision.** This is the core of the project. Take the reference model (the one you would use today) and a cheaper candidate. For every example, I subtract the reference's score from the candidate's. With repeated runs, each model's score on an example is first averaged over the repeats. Then I resample the examples thousands of times (a bootstrap) to see how much that average difference could move on a different sample of the same kind of data. You pick a margin, say 5 points. The candidate **passes** only if I can say with 95% confidence that it is less than 5 points worse. It **fails** if it is clearly more than 5 points worse. Anything in between is **not enough evidence**. So is any comparison with fewer than 30 examples, more than 5% failed calls, or models that were not run on the same examples. With several candidates, a correction (Holm's) stops one of them passing by luck. The cheapest model that passes wins, measured by its actual cost per call.

**7. Reports and the policy file.** `switchyard report` writes a Markdown report, a JSON version and a quality-versus-cost plot. It covers each model's accuracy with an interval, cost per correct answer, p50 and p95 latency, how much results change between repeats, a verdict for each tagged slice (such as typos or mixed Hindi and English), and, on the test split, the decision again with leaked examples left out. `switchyard decide` writes the choice and all its evidence to `config/routing_policy.json`. A decision only counts as final if it came from a complete run on the locked test split, on data whose hash matches the run.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for a diagram, and [docs/adr/](docs/adr/) for the reasons behind each design choice.

## Results

**Phase 2 pilot (dev split, 100 examples, 2026-12-12).** This run sized the next one and tried the decision code on real results. Margin 5 points, reference `groq:openai/gpt-oss-120b`:

| Model | Correct of 100 | Difference from reference (one-sided 95% bounds) | Verdict | Mean list $/call |
|---|---|---|---|---|
| groq:openai/gpt-oss-120b (reference) | 84 | | | $0.000060 |
| groq:openai/gpt-oss-20b | 75 | -9.0 points (-14.0 to -4.0) | not enough evidence | $0.000021 |
| gemini:gemini-3.5-flash-lite | 72 | -12.0 points (-18.0 to -6.0) | fail | $0.000187 |
| ollama:llama3.2:3b (local) | 46 | -38.0 points (-47.0 to -29.0) | fail | $0.000024 |

The tool kept the reference. On these 100 banking messages, none of the cheaper models was shown to be within 5 points of it. The closest, gpt-oss-20b, is 9 points behind on its best estimate. Billed cost was $0.00. Because this was the dev split, the decision is marked provisional.

The run also gave the per-example variance needed to size a test run. If a candidate were truly as good as the reference, about 255 to 789 test examples would be enough at a 5-point margin, depending on the model. At the gaps the pilot actually saw, no test size would make these candidates pass at 5 points. The full write-up, with the commands to reproduce it, is in [docs/runs/2026-12-12-phase2-pilot/](docs/runs/2026-12-12-phase2-pilot/README.md). The earlier phase 1 smoke run is in [docs/runs/2026-12-11-phase1-smoke.md](docs/runs/2026-12-11-phase1-smoke.md).

## Try it yourself

You need [uv](https://docs.astral.sh/uv/), which installs the right Python (3.12) for you. The test suite runs offline and costs nothing.

```bash
git clone https://github.com/arnavvermaaiml-rgb/switchyard.git
cd switchyard
git config core.hooksPath .githooks   # turn on the commit-msg hook
uv sync                                # install Python 3.12 and dependencies
uv run pytest --cov                    # 312 tests, offline
uv run switchyard models               # the model catalog with prices and sources
uv run switchyard leakage --dataset data/banking77
```

To run real models, copy `.env.example` to `.env` and add the free-tier keys you have. Then pick models from `switchyard models`:

```bash
uv run switchyard run --dataset data/banking77 --models groq:openai/gpt-oss-20b --limit 30
uv run switchyard quota               # requests used today per provider
```

Then turn a run into a decision. These commands read the stored results and make no calls:

```bash
uv run switchyard report      --run-id <id> --dataset data/banking77 --reference groq:openai/gpt-oss-120b
uv run switchyard sample-size --run-id <id> --dataset data/banking77 --reference groq:openai/gpt-oss-120b
uv run switchyard decide      --run-id <id> --dataset data/banking77 --reference groq:openai/gpt-oss-120b
```

## Limits

- So far the only decision is a provisional one on 100 dev examples. A final decision needs a complete run on the locked test split.
- BANKING77 is the only dataset with examples. My own QuickBite dataset (a fictional food delivery app, with intent, extraction and refund tasks) has its label guide, refund policy and manifests, but no messages yet. So there are no slice results yet: BANKING77 has no slice tags.
- The confidence intervals assume the examples are like the traffic the gateway will see. If real traffic is different, the guarantee does not carry over.
- With one labeller, label agreement (Cohen's kappa) will measure how consistent I am, not whether I am right.
- Groq's and Gemini's free-plan limits are not on their public limit pages, so my limits for them are conservative guesses.
- List prices go stale. The local model's list price is the price of the same model hosted elsewhere, not my real hardware cost.
- Free-tier providers change without warning. A run on a bad day can be incomplete, and resuming it later mixes two days of provider behaviour.

## What I would do next

Phase 3 builds the gateway: an OpenAI-compatible endpoint that reads the routing policy, sends each request to the chosen model, falls back in order when a call fails, logs every request and enforces the spend cap. Alongside it, I will write and label the QuickBite messages, so the harness gets a domain dataset with slices and two harder tasks.
