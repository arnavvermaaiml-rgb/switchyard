# Architecture

This page describes the code as it is at the end of phase 1.

## One benchmark run

```mermaid
flowchart TD
    cli["switchyard run<br/>(cli.py)"] --> runner["Runner<br/>(runner.py)"]
    ds[("data/&lt;name&gt;/<br/>manifest.toml + examples.jsonl")] --> load["load_dataset()<br/>validation, line numbers"]
    load --> splits["SplitData<br/>dev: DevSet<br/>test: needs final_report, logged"]
    splits --> runner
    catalog[("config/models.toml<br/>providers, prices, limits")] --> runner

    runner --> cache{"exact cache hit?"}
    cache -- yes --> score
    cache -- no --> spend["SpendGuard<br/>paid off? reserve under cap"]
    spend --> retry["call_with_retry<br/>backoff + jitter"]
    retry --> limiter["RateLimiter<br/>in-flight + per-minute"]
    limiter --> quota["QuotaGuard<br/>per provider per day"]
    quota --> adapter["OpenAICompatProvider<br/>Groq / OpenRouter / Gemini / Ollama"]
    adapter -- named error --> retry
    adapter --> score["score()<br/>label / JSON fields / exact"]
    score --> store[("SQLite store<br/>runs, results, budget,<br/>quota, test_access, cache")]
    store --> summary["summary: accuracy, list cost,<br/>cost per correct, p50/p95"]
```

## Modules

| Module | Job |
|---|---|
| `config.py` | Settings from `.env` and the environment. Paid calls off and a $0 cap by default. |
| `catalog.py` | Loads `config/models.toml`: providers (URL, key, limits, seed support, attempts) and models (free or paid, list prices with source and date). |
| `providers/base.py` | The request/completion models, the `Provider` protocol, and one error type per failure. |
| `providers/openai_compat.py` | One HTTP adapter for all four providers. |
| `providers/mock.py` | The deterministic offline provider used by the tests. |
| `retry.py` | Backoff with full jitter, honoring `Retry-After`, never retrying permanent errors. |
| `ratelimit.py` | Client-side limits on calls in flight and on starts per rolling minute. |
| `guards.py` | The spend and quota guards, each a single atomic SQLite update. |
| `data/` | Dataset schema and loader, hash splits with the locked test set, and leakage detection. |
| `scoring.py` | Strict scorers. Two labels or no label is wrong, and truncated answers are wrong. |
| `cache.py` | The exact response cache. Its key includes the seed. |
| `store.py` | SQLite tables, plus a small migration step for columns added later. |
| `runner.py` | The loop: examples × models × repeats, errors stored as rows, resumable. |
| `cli.py` | The `run`, `leakage`, `models` and `quota` commands. |

## Concurrency

Everything runs in one asyncio event loop. Each provider has its own `RateLimiter`, so a slow local model does not hold up hosted ones. The guards do their check and update in a single SQL statement, which is what makes them safe across threads and processes, not only within one event loop. The tests race 8 threads with separate SQLite connections against the spend cap and the quota.

## What a failure does

| Failure | Retried? | Effect on the run |
|---|---|---|
| 429, timeout, 5xx, unreadable body | yes, with backoff | stored as an error row if retries run out |
| `Retry-After` over 120 s | no | stored as an error row |
| 400 / 404 / 422 | no | stored as an error row |
| 401 / 403, 402 | no | error row, and the model is halted |
| paid model with paid calls off, cap reached, daily quota reached | no call made | model halted; the run can be resumed later |

## Decisions

Each major choice has a short record in [adr/](adr/).
