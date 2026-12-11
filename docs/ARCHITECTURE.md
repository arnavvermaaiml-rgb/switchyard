# Architecture

This page describes the code as it is now, at the end of phase 0. It grows with each phase.

## What exists today

```mermaid
flowchart LR
    subgraph config["switchyard.config"]
        envfile[".env file"] --> load["load_settings()"]
        osenv["environment variables"] --> load
        load --> settings["Settings<br/>paid calls off, cap $0"]
    end

    subgraph providers["switchyard.providers"]
        req["CompletionRequest"] --> proto{{"Provider protocol<br/>async complete()"}}
        proto --> mock["MockProvider<br/>hash(model, seed, prompt)"]
        mock --> comp["Completion<br/>text, tokens, cost, latency"]
        mock -. scheduled fault .-> errs["ProviderTimeout / RateLimited /<br/>ProviderUnavailable / MalformedResponse"]
    end

    subgraph guard["git guard"]
        hook[".githooks/commit-msg"] --> script["scripts/check_attribution.py"]
        ci["GitHub Actions CI"] --> script
    end
```

## The pieces

**Settings.** `load_settings()` reads a `.env` file first, then lets real environment variables override it. The result is a frozen pydantic model, which means it cannot be changed after it is built. Invalid values, such as a negative spend cap or `ALLOW_PAID_CALLS=maybe`, fail when settings load, not later in the middle of a run.

**Provider contract.** `Provider` is a Python `Protocol`. Any class with a `name` and an async `complete(request)` method counts as a provider, without having to inherit from anything. Requests and completions are frozen pydantic models, so a result cannot be edited after it is recorded.

**Mock provider.** The mock decides whether to answer correctly by hashing `(model, seed, prompt)` into a number `u` between 0 and 1. If `u < accuracy`, it returns the gold answer from its answer key. Otherwise it returns a wrong answer that is guaranteed to differ from the gold one. Faults are scheduled by call number. The counter goes up before the first `await`, so even when many calls run concurrently, each one gets its own number.

**Attribution guard.** The hook runs on every local commit. CI runs the same script over the full history and every tracked file, because local hooks can be skipped.

## CI

Every push to `main` and every pull request runs, in order: install from the lockfile, attribution scan, ruff lint and format check, mypy in strict mode, then pytest with a coverage floor of 85% on `src/switchyard`.

## Decisions

Each major choice has a short record in [adr/](adr/).
