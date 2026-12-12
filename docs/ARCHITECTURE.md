# Architecture

This page describes the code as it is at the end of phase 3.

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
    spend --> retry["GuardedCaller (calls.py)<br/>call_with_retry: backoff + jitter"]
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

## One gateway request

```mermaid
flowchart TD
    client["any OpenAI client<br/>POST /v1/chat/completions"] --> auth{"GATEWAY_API_KEY set?<br/>bearer matches?"}
    auth -- no --> e401["401"]
    auth -- yes --> schema["ChatRequest (schema.py)<br/>refuse tools, images, n>1, stop, ...<br/>max_tokens within the cap"]
    schema -- unsupported --> e400["400, names the field"]
    schema --> route["PolicyStore.route (routing.py)<br/>task:x -> chosen, then fallbacks<br/>catalog name -> that model only<br/>reloads the file when it changes"]
    policy[("config/routing_policy.json")] --> route
    route -- unknown / provisional + REQUIRE_FINAL --> e404["404 / 409"]
    route --> loop["Fallback (fallback.py)<br/>for each model in order"]
    loop --> breaker{"breaker skipping it?"}
    breaker -- yes --> next["next model"]
    breaker -- no --> caller["GuardedCaller (calls.py)<br/>spend, slot within 5 s, quota,<br/>retry, settle"]
    caller -- guard refused / failed --> next
    caller -- provider 400 --> e400b["400"]
    caller -- answer or first stream chunk --> reply["JSON reply, or SSE stream<br/>x-switchyard-* headers"]
    next --> loop
    loop -- nothing left --> e503["503 all failed<br/>429 if only guards refused"]
    reply --> log[("requests table<br/>one row per request,<br/>prompt as SHA-256 only")]
    e503 --> log
```

## Modules

| Module | Job |
|---|---|
| `config.py` | Settings from `.env` and the environment. Paid calls off and a $0 cap by default. |
| `catalog.py` | Loads `config/models.toml`: providers (URL, key, limits, seed support, attempts) and models (free or paid, list prices with source and date). |
| `providers/base.py` | The request/completion models, the `Provider` and `StreamingProvider` protocols, stream chunks, and one error type per failure. |
| `providers/openai_compat.py` | One HTTP adapter for all four providers, for whole answers and for SSE streams. |
| `providers/mock.py` | The deterministic offline provider used by the tests. It also streams word by word, and can break a stream halfway. |
| `retry.py` | Backoff with full jitter, honoring `Retry-After`, never retrying permanent errors. |
| `ratelimit.py` | Client-side limits on calls in flight and on starts per rolling minute, with an optional longest wait. |
| `guards.py` | The spend and quota guards, each a single atomic SQLite update. Spend writes are synced to disk. |
| `calls.py` | One guarded call (spend, slot, quota, retry, settle) shared by the runner and the gateway, plus guarded streams. |
| `data/` | Dataset schema and loader, hash splits with the locked test set, and leakage detection. |
| `scoring.py` | Strict scorers. Two labels or no label is wrong, and truncated answers are wrong. |
| `cache.py` | The exact response cache. Its key includes the seed. |
| `store.py` | SQLite tables (including the gateway's request log), plus a small migration step for columns added later. |
| `runner.py` | The loop: examples × models × repeats, errors stored as rows, resumable. Records the dataset hash with each run. |
| `stats.py` | Pure statistics: paired bootstrap, exact McNemar, Holm, Wilson interval, sample size. Seeded, no I/O. |
| `decide.py` | Turns result rows into verdicts and a choice. Data checks, the test, Holm, the cheapest passing model. |
| `policy.py` | The routing policy file: schema, final vs provisional, atomic write. |
| `report.py` | Markdown, JSON and SVG reports: models, decision, variance between repeats, slices, leak-free decision, Pareto front. |
| `labels.py` | Cohen's kappa between two labelling passes, and the disagreement review sheet. |
| `gateway/schema.py` | The OpenAI request and response shapes, and what is refused. |
| `gateway/routing.py` | From `model` to an ordered list of catalog models; reloads the policy file safely. |
| `gateway/fallback.py` | The fallback loop and the circuit breaker. |
| `gateway/app.py` | The FastAPI app: `/v1/chat/completions`, `/v1/models`, `/healthz`, SSE relay, request log rows. |
| `gateway/server.py` | Builds the gateway from config, mock mode, the safe-bind check, and starting uvicorn. |
| `cli.py` | The `run`, `report`, `decide`, `sample-size`, `kappa`, `leakage`, `models`, `quota`, `serve` and `requests` commands. |

## Concurrency

Everything runs in one asyncio event loop, in the harness and in the gateway. Each provider has its own `RateLimiter`, so a slow local model does not hold up hosted ones. The guards do their check and update in a single SQL statement, which is what makes them safe across threads and processes, not only within one event loop. The tests race 8 threads with separate SQLite connections against the spend cap and the quota. They also send 30 requests at once through the gateway against a cap that fits exactly 3, and check that exactly 3 succeed.

SQLite calls run on the event loop, so a slow disk write would pause every request. The store uses `synchronous=NORMAL`, and only spend writes wait for the disk (ADR 0018).

## What a failure does

| Failure | Retried? | Effect on the run |
|---|---|---|
| 429, timeout, 5xx, unreadable body | yes, with backoff | stored as an error row if retries run out |
| `Retry-After` over 120 s | no | stored as an error row |
| 400 / 404 / 422 | no | stored as an error row |
| 401 / 403, 402 | no | error row, and the model is halted |
| paid model with paid calls off, cap reached, daily quota reached | no call made | model halted; the run can be resumed later |

In the gateway, the same failures lead to the next model in the policy instead of an error row. A 400 from the provider goes back to the client. A model that fails 3 times in a row is skipped for 60 seconds. ADR 0015 has the full table.

## How the decision code is tested

Beyond unit tests, `stats.py` and `decide.py` are tested by simulation (coverage of the 95% bounds, power at the computed sample size), by property tests with hypothesis, and by mutation testing in a weekly CI job. Since phase 3 the mutation job also covers the gateway's `routing.py` and `fallback.py`. Their first run there left 62 mutants alive. Three of those were real gaps: a stream that ignored the circuit breaker, a success that did not reset the failure count, and a broken policy file read again on every request. The rest were records and messages no test compared exactly. After new tests, 734 of 745 mutants are killed; the 11 survivors are equivalent (ADR 0010, and one in `routing.py`). The gateway itself is tested with the official OpenAI SDK as the client, with faults injected through respx, and with 30 requests racing a spend cap that fits exactly 3.

## Decisions

Each major choice has a short record in [adr/](adr/).
