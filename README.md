# SwitchYard

## The problem

Teams pay for an expensive language model on every request, but many requests are easy enough for a cheaper model. Today people pick the cheaper model by gut feel, and nobody checks later whether quality quietly dropped.

Here is a small example. Say a support bot sorts messages into intents like "refund", "cancel order" or "track package". A large model might get 95% of them right and a small one 93%. Is that 2-point gap real, or just noise from a small test set? Does the small model fall apart on messages with typos, or on messages that mix Hindi and English? And six months later, after the provider updates the model, is it still 93%? Most teams never find out.

## What I built

SwitchYard has two parts. The first is a benchmark harness: you give it a labeled dataset, it runs every example through several models, and it reports quality, cost and speed. Its job is to name the cheapest model that is statistically no worse than the best one, within a margin you choose. If the data is too small to tell, it should say so instead of guessing. The second part is a small gateway, a web server that speaks the same API as OpenAI. It reads the harness's decision, sends each request to the chosen model, falls back to another model when a call fails, and re-checks quality over time.

Tools like LiteLLM, Portkey and OpenRouter let you set up routing rules by hand. I built SwitchYard because I wanted the rules to come from measured evidence, and to keep being checked after they are set.

**Status: phase 1 of 6.** The harness core works. It runs real datasets through real free-tier and local models, scores every answer, tracks cost and latency, and stores everything in SQLite. The statistics that turn those results into a routing decision come in phase 2, and the gateway comes in phase 3. The full plan is in [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).

## How it works

Here is one benchmark run from start to finish.

**1. A dataset.** A dataset is a folder with a `manifest.toml` and an `examples.jsonl`. The manifest names the task, the allowed labels, the prompt, and the data's source, license and citation. Each line of the JSONL file is one example: an id, the input text, the gold answer, and optional slice tags like `typo` or `code_mixed`. Loading checks everything and lists every problem with its line number. The first dataset is [BANKING77](data/banking77/NOTICE.md), 13,083 online-banking messages labeled with 77 intents. It is CC BY 4.0, and I checked the license before using it.

**2. Splits and a locked test set.** Examples are divided into a dev set, which I build and tune on, and a test set, which is only for final reports. If the source has official splits I keep them; otherwise a hash of each example id decides, so adding data never moves old examples. Tuning code is only ever given a `DevSet` type. Getting the test set needs `purpose="final_report"`, every access is logged, and a second look with the same settings is refused. A leakage check finds dev/test pairs that are identical or nearly identical after normalising the text. On BANKING77 it found that 151 of the 3,080 test messages (4.9%) have a near copy in the dev split.

**3. Providers.** Groq, OpenRouter, Gemini and a local Ollama model all accept the same OpenAI-style request, so one adapter talks to all of them. The adapter turns every kind of failure into a named error: rate limit (HTTP 429), outage, timeout, bad request, bad key, payment required, unreadable reply. That way the code above it knows what to do with each one. [config/models.toml](config/models.toml) lists each model with its provider, whether it is free for me, and its list price, along with where and when I read that price.

**4. Guards.** Before any call, two guards check it. The spend guard refuses paid models unless `ALLOW_PAID_CALLS=true`, and otherwise reserves the worst-case cost against a hard cap. The quota guard counts requests per provider per day and stops before the free-tier limit. Both keep their counts in SQLite with a single atomic update, so the limits hold even when many calls run at once or several runs share a database. Calls also pass through a client-side rate limiter, and failures that may go away on their own are retried with exponential backoff and random jitter.

**5. Scoring and storage.** Each answer is scored strictly. For classification, the answer has to name exactly one valid label. For extraction, the JSON fields are compared one by one. A truncated answer always counts as wrong. Every result is stored with its tokens, two costs and latency. "Billed" cost is what I actually paid. "List" cost is what the same tokens would cost at the model's paid price, which is what makes free models comparable. A call that fails is stored as a wrong answer, so failures count against the model. Finished rows are skipped when a run resumes, and an exact cache reuses answers across runs.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for a diagram, and [docs/adr/](docs/adr/) for the reasons behind each design choice.

## Results

So far there is one real run: a smoke test of 30 BANKING77 dev examples through four free models. Its job was to prove the harness works against real providers, not to compare models. With 30 examples, a gap of a few points is well within noise.

| Model | Correct of 30 | List cost per correct answer | p50 latency | p95 latency |
|---|---|---|---|---|
| groq:openai/gpt-oss-120b | 27 | $0.000065 | 623 ms | 1913 ms |
| groq:openai/gpt-oss-20b | 25 | $0.000025 | 577 ms | 1670 ms |
| gemini:gemini-3.5-flash-lite | 25 | $0.000223 | 1665 ms | 14632 ms |
| ollama:llama3.2:3b (local) | 16 | $0.000045 | 209 ms | 464 ms |

Billed cost was $0.00. The run also surfaced real provider behaviour:
- Gemini's older Flash-Lite model was refused for new users.
- Gemini rejects a `seed` field.
- OpenRouter's free Gemma models were overloaded upstream all day.

The details, the exact command and the checks I did on these numbers are in [docs/runs/2026-12-11-phase1-smoke.md](docs/runs/2026-12-11-phase1-smoke.md).

## Try it yourself

You need [uv](https://docs.astral.sh/uv/), which installs the right Python (3.12) for you. The test suite runs offline and costs nothing.

```bash
git clone https://github.com/arnavvermaaiml-rgb/switchyard.git
cd switchyard
git config core.hooksPath .githooks   # turn on the commit-msg hook
uv sync                                # install Python 3.12 and dependencies
uv run pytest --cov                    # 213 tests, offline
uv run switchyard models               # the model catalog with prices and sources
uv run switchyard leakage --dataset data/banking77
```

To run real models, copy `.env.example` to `.env` and add the free-tier keys you have. Then pick models from `switchyard models`:

```bash
uv run switchyard run --dataset data/banking77 --models groq:openai/gpt-oss-20b --limit 30
uv run switchyard quota               # requests used today per provider
```

## Limits

- There are no confidence intervals or routing decisions yet. The numbers above are raw counts on 30 examples.
- Only one dataset (BANKING77, classification) is in the repo so far. Extraction and harder tasks, my own labeled domain data, and named slices come next.
- Groq's and Gemini's free-plan limits are not on their public limit pages, so my limits for them are conservative guesses.
- List prices go stale. The local model's list price is the price of the same model hosted elsewhere, not my real hardware cost.
- Free-tier providers change without warning. Retries and halts handle that, but a run on a bad day can be incomplete, and resuming it later mixes two days of provider behaviour.

## What I would do next

Phase 2 adds the statistics. Paired bootstrap confidence intervals and McNemar's test compare models on the same examples. A non-inferiority test answers "is the cheap model worse than the reference by more than a margin I choose?", with three possible answers: yes, no, or not enough evidence. Phase 2 also adds per-slice reports, run-to-run variance from repeated runs, and a routing policy file that the gateway will read in phase 3.
