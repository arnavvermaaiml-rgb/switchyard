# SwitchYard: project brief

This is the brief I wrote before starting the project. It sets the scope, the rules, and the order of work. The README describes what the code does today; this file describes what I set out to build.

## The project

Problem it solves (this is also how the README must open): teams pay for expensive LLMs on every request, but many requests are easy enough for a cheaper model. Today people pick the cheaper model by gut feel, and nobody checks later whether quality quietly dropped.

Solution: two parts.

1. A benchmark HARNESS (about 70% of the work). I give it a labeled dataset for a task. It runs the dataset through several models, measures quality, cost, and latency, and tells me the cheapest model that is statistically no worse than the best one, within a margin I choose.
2. A thin GATEWAY (about 30%). An OpenAI-compatible FastAPI proxy that reads the harness's routing policy, routes each request, falls back on failure, caches safely, and re-checks quality over time to catch drift.

Difference from LiteLLM, Portkey, OpenRouter: they let you configure routing by hand. SwitchYard works out what to configure, proves it with data, enforces it, and keeps verifying it. Support only Groq, OpenRouter, Gemini, and Ollama through a clean provider interface. Do not chase more providers.

## Stack

Python 3.12, FastAPI, pydantic, httpx, SQLite, pytest, hypothesis, ruff, mypy, Docker, GitHub Actions. Ask before adding any other dependency.

## Hard constraints

- Cost: default to free tiers and local models. Never make a paid call unless I enable it in .env, and enforce a configurable hard spend cap. A deterministic mock provider must let the whole test suite run offline for free.
- Privacy: no real personal data anywhere.
- Secrets: never commit keys. Add .gitignore before the first commit and provide .env.example.
- Honesty: never invent numbers. Every figure in docs comes from a real run and says how to reproduce it. Report free-tier limits as observed.
- Nothing is called "working" until a test or real run proves it.

## Evaluation rigor (this matters most)

The data and tests must stand up to a skeptical interviewer.

1. Data sources: use at least one established public dataset with a permissive license (check and record the license before using it) plus my own domain dataset. Use at least three tasks of different difficulty, so the cheap-vs-strong gap actually varies. Examples: intent classification, structured JSON extraction, and a harder reasoning or drafting task.
2. Splits: a dev set for building and tuning, and a locked test set touched only for final reports. Fail loudly in code if test data is used for tuning.
3. Label quality: I label my domain data myself twice, a few days apart. Compute Cohen's kappa, review disagreements, and document the label guide. Flag duplicates and near-duplicates between splits.
4. Hard slices: build and report results for named slices, such as typos, mixed Hindi-English text, very long inputs, ambiguous cases, negation, and prompt-injection text inside the input. Report per-slice quality, not just the average.
5. Statistics: use paired bootstrap confidence intervals and McNemar's test for model comparisons. Make the routing decision a non-inferiority test: "the cheap model is not worse than the reference by more than margin delta, with 95% confidence." Compute and document the sample size needed to detect the margin. If the data is too small, the tool must say "not enough evidence" instead of choosing.
6. Nondeterminism: repeat runs at fixed settings, report run-to-run variance, and use it in the confidence calculation.
7. LLM-as-judge (only for open-ended tasks): calibrate the judge against my human labels, report agreement, and test for position and length bias. Never trust an uncalibrated judge.
8. Metrics: quality, cost per correct answer, p50/p95 latency, and a Pareto frontier plot of quality versus cost.
9. Cache evaluation: build labeled pairs that include hard negatives (same wording but changed number or negation). Report the ROC curve, choose thresholds per task, and report the measured false-hit rate.
10. Software testing: unit tests; property-based tests with hypothesis for scoring, stats, and routing; fault injection (timeouts, 429s, malformed JSON, truncated streams, provider outages); concurrency and budget-cap race tests; OpenAI-schema contract tests for the gateway; golden-file tests for reports; a simulated drift scenario using a mock provider whose quality degrades on a schedule; a load test with real p50/p95 numbers; and mutation testing on the routing decision code. Set a coverage floor of 85% on the core packages and report it.

## Git rules

- Commits show only me as the author. No tool-attribution trailers or footers anywhere: commits, PR descriptions, README, or code comments. The exact patterns are listed in `scripts/check_attribution.py`.
- Before the first commit, install a commit-msg hook that strips such trailers and rejects the commit if any remain.
- After every commit, run `git log --format=full -3` and scan the history and tracked files for those patterns. If any appear, fix history before pushing.
- Branch per phase, conventional commit messages in plain language, merge to main only after all checks pass, tag v0.N.0, then push.

## Documentation style

The README and all docs should be clear, plain, and easy to follow.

- Start with the problem, then the solution. README order: The problem, What I built, How it works, Results, Try it yourself, Limits, What I would do next.
- Short sentences. Everyday words. Explain any technical term the first time it appears. Use a small real example early.
- First person where natural.
- No marketing language or filler, no emoji, no walls of bullet points.
- Be honest about limits and failures. Real results only.
- Docs describe only what the current code does.

## Study notes

A `study/` folder holds my private notes for each phase. It is listed in `.gitignore` and never pushed.

## Working agreement for every phase

1. Plan first: goals, files, design decisions with trade-offs, what "done" means.
2. Before each module, a short plain explanation of what it does and why. Keep code small and readable.
3. Write tests with the code, including failure paths.
4. Verify: full test suite, ruff, mypy, and coverage, with real output. Never skip or weaken a test to pass; if a test changes, say why.
5. Update README, docs/ARCHITECTURE.md (with a Mermaid diagram), and an ADR in docs/adr/ for each major decision.
6. Commit, run the git checks, push.
7. Stop with a short summary: what was built, test results, what to read first, known limits.

## Phases

0. Foundation: repo, tooling, CI, mock provider, hook and attribution checks, README skeleton.
1. Harness core: provider interface and adapters with retry, backoff, and rate-limit handling; dataset format and validation; splits and leakage checks; runner; scorers; cost and latency tracking; SQLite store; response cache.
2. Calibration and statistics: bootstrap, McNemar, non-inferiority decision, "not enough evidence" output, slice reports, routing policy file, markdown and JSON reports, CLI.
3. Gateway: OpenAI-compatible endpoint, policy-based routing, fallbacks, request logs, budget cap, contract and fault tests.
4. Safe semantic cache: embeddings, per-task thresholds, hard-negative evaluation, measured false-hit rate, task exclusions.
5. Drift and observability: scheduled mini-benchmark, automatic rollback, metrics endpoint, simple dashboard.
6. Ship: Docker, deployment guide, load test, final results write-up from measured data only.
