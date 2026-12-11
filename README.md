# SwitchYard

## The problem

Teams pay for an expensive language model on every request, but many requests are easy enough for a cheaper model. Today people pick the cheaper model by gut feel, and nobody checks later whether quality quietly dropped.

Here is a small example. Say a support bot sorts messages into intents like "refund", "cancel order" or "track package". A large model might get 95% of them right and a small one 93%. Is that 2-point gap real, or just noise from a small test set? Does the small model fall apart on messages with typos, or on messages that mix Hindi and English? And six months later, after the provider updates the model, is it still 93%? Most teams never find out.

## What I built

SwitchYard has two parts. The first is a benchmark harness: you give it a labeled dataset, it runs every example through several models, and it reports quality, cost and speed. Its job is to name the cheapest model that is statistically no worse than the best one, within a margin you choose. If the data is too small to tell, it should say so instead of guessing. The second part is a small gateway, a web server that speaks the same API as OpenAI. It reads the harness's decision, sends each request to the chosen model, falls back to another model when a call fails, and re-checks quality over time.

Tools like LiteLLM, Portkey and OpenRouter let you set up routing rules by hand. I built SwitchYard because I wanted the rules to come from measured evidence, and to keep being checked after they are set.

**Status: phase 0 of 6.** Only the foundation exists so far. That means project tooling, CI, a settings loader with safe defaults, the provider contract, and an offline mock provider. The harness and gateway described above are the plan, not working code yet. The full plan is in [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).

## How it works

Right now there are three pieces.

**The provider contract** (`src/switchyard/providers/base.py`). A "provider" is anything that can answer a chat request, such as Groq, Gemini, or a model running locally in Ollama. Every provider takes the same request and returns the same kind of answer: the text, token counts, cost in dollars, latency, and whether the answer was cut off. Failures are split into types, like timeouts, rate limits (HTTP 429, "slow down"), outages and unreadable responses. That way later code can react to each one differently.

**The mock provider** (`src/switchyard/providers/mock.py`). This is a fake provider for tests. It never touches the network and costs nothing. You give it an answer key and an accuracy for each fake model, for example `accuracy=0.7`. For each request it hashes the model name, the seed and the prompt into a number between 0 and 1, and answers correctly when that number is below 0.7. The same request always gets the same answer, which makes tests repeatable. You can also schedule failures, such as "the third call times out", to test how the system copes. The mock's quality numbers are made up, so they never appear in Results.

**Settings** (`src/switchyard/config.py`). These are read from a `.env` file and the environment. Paid calls are off by default and the spend cap is $0, so the project only uses free tiers and local models unless you change both. API keys are stored as secrets, so they do not show up when settings are printed or logged.

There is also a guard on git history (`scripts/check_attribution.py` and `.githooks/commit-msg`). I want every commit to show me as the only author. The hook removes tool attribution lines from commit messages, and CI scans the full history and every tracked file for them. CI is the part that matters, because anyone can skip a local hook.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for a diagram, and [docs/adr/](docs/adr/) for the reasons behind each design choice.

## Results

There are no results yet. Phase 0 makes no real model calls. Every number that appears here later will come from a real run, with the command to reproduce it.

## Try it yourself

You need [uv](https://docs.astral.sh/uv/), which installs the right Python (3.12) for you.

```bash
git clone https://github.com/arnavvermaaiml-rgb/switchyard.git
cd switchyard
git config core.hooksPath .githooks   # turn on the commit-msg hook
uv sync                                # install Python 3.12 and dependencies
uv run pytest --cov                    # run the tests offline, with coverage
uv run ruff check . && uv run mypy     # lint and type check
```

To use real providers later, copy `.env.example` to `.env` and fill in the keys you have. Nothing in phase 0 reads them yet.

## Limits

The harness and gateway do not exist yet. The mock provider counts words, not real tokens, so its cost numbers are only good for testing the arithmetic. The provider contract covers only what the mock needs today, and it will likely grow when the real Groq, OpenRouter, Gemini and Ollama adapters arrive in phase 1.

## What I would do next

Phase 1 is the harness core. It adds real provider adapters with retries and rate-limit handling, a dataset format with dev and test splits that cannot be mixed up by accident, scorers, cost and latency tracking, and a SQLite store for results.
