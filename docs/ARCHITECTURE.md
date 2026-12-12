# Architecture

This page describes the code as it is at the end of phase 2.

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

## From stored results to a routing decision

```mermaid
flowchart TD
    store[("SQLite results<br/>one row per example x model x repeat")] --> collect["collect()<br/>per model: example -> correct by repeat"]
    collect --> checks{"same examples? complete repeats?<br/>n >= 30? errors <= 5%?"}
    checks -- no --> nee["not enough evidence"]
    checks -- yes --> boot["paired cluster bootstrap<br/>mean over repeats per example,<br/>resample examples"]
    boot --> pvals["p (worse by delta or more)<br/>p (clearly worse than delta)"]
    pvals --> holm["Holm across tested candidates"]
    holm --> verdict["pass / fail / not enough evidence"]
    verdict --> choose["cheapest passing candidate<br/>by measured mean list cost,<br/>if cheaper than the reference"]
    choose --> policy[("config/routing_policy.json<br/>final only from a complete<br/>test run on unchanged data")]
    choose --> report["report: Markdown, JSON,<br/>Pareto SVG, slices, variance,<br/>leak-free re-decision"]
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
| `runner.py` | The loop: examples × models × repeats, errors stored as rows, resumable. Records the dataset hash with each run. |
| `stats.py` | Pure statistics: paired bootstrap, exact McNemar, Holm, Wilson interval, sample size. Seeded, no I/O. |
| `decide.py` | Turns result rows into verdicts and a choice. Data checks, the test, Holm, the cheapest passing model. |
| `policy.py` | The routing policy file: schema, final vs provisional, atomic write. |
| `report.py` | Markdown, JSON and SVG reports: models, decision, variance between repeats, slices, leak-free decision, Pareto front. |
| `labels.py` | Cohen's kappa between two labelling passes, and the disagreement review sheet. |
| `cli.py` | The `run`, `report`, `decide`, `sample-size`, `kappa`, `leakage`, `models` and `quota` commands. |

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

## How the decision code is tested

Beyond unit tests, `stats.py` and `decide.py` are tested by simulation (coverage of the 95% bounds, power at the computed sample size), by property tests with hypothesis, and by mutation testing on `decide.py` in a weekly CI job. See ADR 0010 for what mutation testing found.

## Decisions

Each major choice has a short record in [adr/](adr/).
