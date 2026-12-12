# Phase 2 pilot: BANKING77 dev, 100 examples, four free models

Run `banking77-dev-20261212T140924Z-88da07`, started 2026-12-12 14:09 UTC. This is a **dev-split pilot**. Its jobs are to measure how the models disagree, so the test run can be sized from data, and to try the decision code on real results. Its decision is provisional by design (ADR 0011).

## How to reproduce

```bash
uv run switchyard run --dataset data/banking77 --split dev --limit 100 --repeats 1 --seed 0 \
  --models groq:openai/gpt-oss-120b groq:openai/gpt-oss-20b gemini:gemini-3.5-flash-lite ollama:llama3.2:3b
uv run switchyard report      --run-id <run id> --dataset data/banking77 --reference groq:openai/gpt-oss-120b
uv run switchyard sample-size --run-id <run id> --dataset data/banking77 --reference groq:openai/gpt-oss-120b
uv run switchyard decide      --run-id <run id> --dataset data/banking77 --reference groq:openai/gpt-oss-120b
```

The 100 examples are a fixed hash sample of the dev split, so the same 100 come back each time. Free-tier models change over time, so a rerun on another day can give different answers.

## Results

| Model | Correct of 100 | 95% CI | Mean list $/call | p50 ms | p95 ms |
|---|---|---|---|---|---|
| groq:openai/gpt-oss-120b (reference) | 84 | 76 to 91% | $0.000060 | 590 | 2073 |
| groq:openai/gpt-oss-20b | 75 | 66 to 83% | $0.000021 | 533 | 2240 |
| gemini:gemini-3.5-flash-lite | 72 | 63 to 81% | $0.000187 | 918 | 3220 |
| ollama:llama3.2:3b (local) | 46 | 36 to 56% | $0.000024 | 195 | 1328 |

Decision at a margin of 5 points, 95% one-sided, with Holm correction across the three candidates:

| Candidate | Difference | One-sided 95% bounds | Verdict |
|---|---|---|---|
| gpt-oss-20b | -9.0 points | -14.0 to -4.0 | not enough evidence |
| gemini-3.5-flash-lite | -12.0 points | -18.0 to -6.0 | fail |
| llama3.2:3b | -38.0 points | -47.0 to -29.0 | fail |

**Route: keep `groq:openai/gpt-oss-120b`.** No cheaper model was shown to be within 5 points of it. gpt-oss-20b is the closest. Its upper bound (-4.0) does not rule out a gap smaller than 5 points, so it is "not enough evidence" rather than "fail", but its best estimate is 9 points worse. Gemini Flash-Lite is both less accurate and about three times the list cost of the reference, so it is off the Pareto front. The front is gpt-oss-20b and gpt-oss-120b.

Full report: [Markdown](banking77-dev-20261212T140924Z-88da07.md), [JSON](banking77-dev-20261212T140924Z-88da07.json), [Pareto plot](banking77-dev-20261212T140924Z-88da07.svg). Provisional policy: [routing_policy.provisional.json](routing_policy.provisional.json).

## Sample size for the test run

From `switchyard sample-size`, using each pair's measured per-example variance:

| Candidate | Variance | n for delta 5 if truly equal | n for delta 5 at the observed gap | n for delta 10 at the observed gap |
|---|---|---|---|---|
| gpt-oss-20b | 0.1029 | 255 | cannot pass | 6,364 |
| gemini-3.5-flash-lite | 0.1269 | 314 | cannot pass | cannot pass |
| llama3.2:3b | 0.3188 | 789 | cannot pass | cannot pass |

"Cannot pass" means the pilot's observed gap is already wider than the margin, so no amount of data would show non-inferiority if that gap is real. With 100 examples the observed gaps themselves have wide intervals. The test run is what settles it.

## Checks on these numbers

- All 400 rows are present: 4 models × 100 examples, 0 failed calls, 0 retries, 0 estimated token counts.
- 30 rows per model were served from the cache, because the phase 1 smoke run used the same first 30 examples with the same settings. Cached rows count for accuracy but not latency, so p50 and p95 come from 70 live calls per model.
- Requests used: Groq 140 of my 500 per day, Gemini 70 of my 200 per Pacific-time day, OpenRouter 0. Billed cost: $0.00.
- One repeat only, so this pilot measures no run-to-run variation. The test run uses two.
