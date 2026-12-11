# ADR 0006: Track list cost and billed cost separately

Status: accepted (phase 1)

## Context

I only use free tiers and a local model, so every call bills $0. If cost were measured as money actually spent, every model would tie, and "cheapest model that is good enough" would mean nothing.

## Decision

Every result row stores two numbers. `billed_usd` is what I actually paid; it is $0 for free models and enforced by the spend guard. `list_usd` is what the same tokens would cost at the model's paid price. Prices live in `config/models.toml`, and each one records `price_source` and `prices_checked`. A price I could not verify is left out and reported as "unknown", never guessed. Cost comparisons and cost per correct answer use list cost. For the local Ollama model, the list price is what the same model costs hosted on OpenRouter, which stands in for "what this model is worth to run".

## Consequences

Comparisons are meaningful even at $0 spend. Prices go stale, so every report must show the price date. The local model's real cost (hardware, electricity) is not captured; using a hosted price is an assumption, and the docs say so.
