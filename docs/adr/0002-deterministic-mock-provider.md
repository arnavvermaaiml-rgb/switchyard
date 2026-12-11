# ADR 0002: A deterministic mock provider

Status: accepted (phase 0)

## Context

The test suite must run offline and for free. Later phases also need tests for retries, fallbacks, drift and run-to-run variance. Those need a model whose behaviour I control exactly.

## Decision

`MockProvider` decides each answer by hashing `(model, seed, prompt)` to a number `u` in [0, 1), and is correct when `u < accuracy`. I picked a hash over a random number generator because a hash gives the same answer for the same input regardless of call order. With a shared random generator, running the tests in a different order or concurrently would change the results. A different `seed` gives a different but still reproducible draw, which is how I will simulate run-to-run variance. Faults are scheduled by call number, so a test can say exactly which call fails.

## Consequences

The mock's accuracy is synthetic. It is fine for testing the plumbing and the statistics code, but it says nothing about real models, so its numbers must never appear in Results. Tokens are counted as words, so mock costs only check the arithmetic. The mock needs an answer key that maps prompt to gold answer, which real providers never see. That keeps the request format honest, because the gold answer never travels inside the request.
