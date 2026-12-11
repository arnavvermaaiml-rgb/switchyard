# ADR 0009: Exact response cache and resumable runs

Status: accepted (phase 1)

## Context

Benchmark calls cost time and free-tier quota. Re-running the same configuration should not repeat them, and a run that stops halfway should be able to continue. Phase 2 also needs repeated runs to measure run-to-run variance, which a cache could quietly destroy.

## Decision

The cache key is a SHA-256 of the model name, messages, temperature, max tokens, seed and extra settings. Repeat `r` of a run uses seed `seed + r`, so repeats have different keys and are always real calls. Only complete answers (`finish_reason == "stop"`) are cached. A cached row is marked `cached`, bills $0, and is left out of latency statistics, because it was not a live call.

Every row is written as soon as it is scored, keyed by (run, example, model, repeat). Re-running with the same `--run-id` skips finished rows. Changing the settings for an existing run id raises an error instead of mixing two configurations in one run.

## Consequences

Providers that ignore the seed (Gemini does not accept one) still get separate calls per repeat, so variance is still measured. A cached answer can go stale if the provider changes the model behind the same name. Drift checks in phase 5 must therefore use `--no-cache`.
