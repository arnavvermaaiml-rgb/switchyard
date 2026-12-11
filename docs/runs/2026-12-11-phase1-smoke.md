# Phase 1 smoke run, 2026-12-11

## Why this run exists

This run checks that the harness works against real providers. It is not a model comparison. With 30 examples, a gap of a few points between two models is well within noise. Confidence intervals and the routing decision come in phase 2.

## What I ran

- Data: BANKING77, 30 examples from the dev split (the official train split). They were picked by a stable hash of each example id, so the same command picks the same 30.
- Models, all on free tiers or local:
  - `ollama:llama3.2:3b`, running locally on a GTX 1650 Ti with 4 GB of memory
  - `groq:openai/gpt-oss-20b` and `groq:openai/gpt-oss-120b`, with `reasoning_effort=low`
  - `gemini:gemini-3.5-flash-lite`, with `reasoning_effort=minimal`
- Settings: temperature 0, seed 0, one repeat. The prompt lists all 77 labels and asks for exactly one.

```bash
uv run switchyard run --dataset data/banking77 \
  --models ollama:llama3.2:3b groq:openai/gpt-oss-20b groq:openai/gpt-oss-120b gemini:gemini-3.5-flash-lite \
  --limit 30 --seed 0
```

Run id: `banking77-dev-20261211T152452Z-e399de`. The full summary is in [2026-12-11-phase1-smoke.json](2026-12-11-phase1-smoke.json).

## Results

| Model | Correct of 30 | List cost for the 30 calls | List cost per correct answer | p50 latency | p95 latency |
|---|---|---|---|---|---|
| groq:openai/gpt-oss-120b | 27 | $0.001766 | $0.000065 | 623 ms | 1913 ms |
| groq:openai/gpt-oss-20b | 25 | $0.000617 | $0.000025 | 577 ms | 1670 ms |
| gemini:gemini-3.5-flash-lite | 25 | $0.005569 | $0.000223 | 1665 ms | 14632 ms |
| ollama:llama3.2:3b | 16 | $0.000723 | $0.000045 | 209 ms | 464 ms |

Billed cost was $0.00 for every call. "List cost" is what the same tokens would cost at the paid price recorded in `config/models.toml`, with its source and date. For the local model it is the price of the same model hosted on OpenRouter.

Things I checked before trusting these numbers:
- All 120 rows were live calls. None came from the cache, and none had estimated token counts.
- Every answer named exactly one valid label, so the wrong answers are real misclassifications, not formatting failures.
- Gemini needed one retry after a server error (5xx). Its slowest call took 17 s, which is why its p95 is high. No other model needed a retry.
- Latency is measured around the HTTP call only, so time spent waiting in my own rate limiter is not counted.

## What I observed about providers (as of 2026-12-11)

- **Gemini.** `gemini-2.5-flash-lite` answered HTTP 404 "no longer available to new users", even though it still appears in the model list. Google's models page says access to 2.5 models is limited to past users. The OpenAI compatibility layer also rejects a `seed` field with HTTP 400 "Unknown name \"seed\"", so SwitchYard does not send one to Gemini.
- **OpenRouter.** Both free Gemma models (`google/gemma-4-31b-it:free` and `google/gemma-4-26b-a4b-it:free`) answered every request with 429 "temporarily rate-limited upstream". No `Retry-After` header was sent. Those failed attempts still count against my own daily request budget, so I now allow only 2 attempts for OpenRouter. OpenRouter is left out of this run.
- **Groq.** No 429s at 20 requests per minute with 2 calls in flight. The free plan's limits are not on Groq's rate-limit page, which shows Developer plan numbers (30 RPM, 1K RPD, 8K TPM for these models).
- **Ollama.** The first call after the model loads took about 50 s in an earlier probe (cold start). In this run the model was already loaded.

## How to reproduce

Put your own free-tier keys in `.env`, start Ollama with `llama3.2:3b` pulled, and run the command above. Expect different numbers: providers update models, and Gemini and Groq do not promise identical outputs at temperature 0. That run-to-run variance is something phase 2 measures.
