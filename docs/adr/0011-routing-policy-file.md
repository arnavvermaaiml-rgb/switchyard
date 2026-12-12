# ADR 0011: The routing policy file, and why only test-split decisions are final

Status: accepted (phase 2)

## Context

The harness decides and the gateway (phase 3) acts. They need a contract between them that a person can read, that a program can check, and that cannot quietly drift away from the evidence behind it.

## Decision

`switchyard decide` writes `config/routing_policy.json`, a pydantic-validated JSON file with a `schema_version`. Each task entry holds:
- the chosen model, the reference and the fallbacks in order (the other passing candidates by cost, then the reference)
- the reason in plain words
- delta and confidence
- each candidate's evidence: verdict, n, repeats, both accuracies, difference, bounds, raw and Holm p-values, McNemar p and mean list cost
- the run id and split
- the dataset's SHA-256
- the date each model's price was checked

An entry is **final** only when all three of these hold. Otherwise it is **provisional**, and every reason is listed.
1. The run used the locked test split.
2. The run is complete.
3. The dataset hash recorded by the run matches the data on disk now.

Dev-split decisions are useful while exploring, but dev is what I tune on, so a decision made there can overfit. The gateway will refuse provisional entries unless told otherwise.

The dataset hash covers the manifest, the examples and any `system_prompt_file`, each with a length prefix, so two different datasets cannot produce the same byte stream. Runs record the hash in their configuration, so resuming a run on changed data is refused, the same way as any other configuration change.

The file is written atomically: it is written to a temporary file in the same folder, which is then renamed over the old one. A crash mid-write leaves the previous policy intact, never half a file.

## Consequences

Editing the data, or even the refund policy text, turns every final decision on that dataset back into provisional. That is deliberate. Prices can go stale while a decision stays final, so the price check date is recorded for the gateway and for drift checks to report on.
