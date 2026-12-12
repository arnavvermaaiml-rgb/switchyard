# Run report: run-x

- Dataset: `toy`, split `test`, run status `complete`, started 2026-12-12T09:00:00+00:00
- Dataset SHA-256: `SHA16` (matches the run)
- Reference model: `ref`. Margin delta: 5.0 points. Confidence: 95% one-sided. Bootstrap: 1000 resamples, seed 0.

## Decision

**Route to `cheap`.** Reason: cheap is no worse than ref by more than 5% at 95% confidence, and costs less.

Fallbacks, in order: `ref`.

| Candidate | n | Reference acc. | Candidate acc. | Difference (points) | One-sided 95% bounds | p (Holm) | McNemar p | Verdict |
|---|---|---|---|---|---|---|---|---|
| bad | 120 | 98.3% | 50.0% | -48.3 | -55.8 to -40.8 | 1.0000 | <0.0001 | fail |
| cheap | 120 | 98.3% | 98.3% | +0.0 | -2.5 to +2.5 | 0.0040 | 1.0000 | pass |
| pricey | 120 | 98.3% | 99.2% | +0.8 | +0.0 to +2.5 | 0.0030 | 1.0000 | pass |

## Models

| Model | Examples | Accuracy (95% CI) | Calls | Errors | Mean list $/call | List $/correct | Billed | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| bad | 120 | 50.0% (40.8% to 58.4%) | 240 | 0 | $0.000100 | $0.000200 | $0.000000 | 163 | 217 |
| cheap | 120 | 98.3% (95.8% to 100.0%) | 240 | 0 | $0.000400 | $0.000407 | $0.000000 | 163 | 217 |
| pricey | 120 | 99.2% (97.5% to 100.0%) | 240 | 0 | unknown | unknown | $0.000000 | 163 | 217 |
| ref | 120 | 98.3% (95.8% to 100.0%) | 240 | 0 | $0.002000 | $0.002034 | $0.000000 | 163 | 217 |

Latency percentiles leave out cached answers. List cost uses the catalog prices; billed cost is what was charged, which is $0 on free tiers.

## Run-to-run variation

| Model | Accuracy by repeat | Spread (SD, points) | Flip rate |
|---|---|---|---|
| bad | 50.0%, 50.0% | 0.00 | 0.0% |
| cheap | 99.2%, 97.5% | 1.18 | 1.7% |
| pricey | 99.2%, 99.2% | 0.00 | 0.0% |
| ref | 98.3%, 98.3% | 0.00 | 0.0% |

Flip rate is the share of examples whose correctness changed between repeats. The decision averages repeats per example before resampling, so this variation is already inside its intervals.

## Slices

### negation (14 examples)

| Candidate | n | Reference acc. | Candidate acc. | Difference (points) | One-sided 95% bounds | p (Holm) | McNemar p | Verdict |
|---|---|---|---|---|---|---|---|---|
| bad | 14 | 100.0% | 100.0% | +0.0 | +0.0 to +0.0 | - | 1.0000 | not enough evidence |
| cheap | 14 | 100.0% | 100.0% | +0.0 | +0.0 to +0.0 | - | 1.0000 | not enough evidence |
| pricey | 14 | 100.0% | 100.0% | +0.0 | +0.0 to +0.0 | - | 1.0000 | not enough evidence |

- bad: only 14 examples; at least 30 are needed
- cheap: only 14 examples; at least 30 are needed
- pricey: only 14 examples; at least 30 are needed

### typo (80 examples)

| Candidate | n | Reference acc. | Candidate acc. | Difference (points) | One-sided 95% bounds | p (Holm) | McNemar p | Verdict |
|---|---|---|---|---|---|---|---|---|
| bad | 80 | 97.5% | 50.0% | -47.5 | -57.5 to -37.5 | - | <0.0001 | fail |
| cheap | 80 | 97.5% | 97.5% | +0.0 | -3.8 to +3.8 | - | 1.0000 | pass |
| pricey | 80 | 97.5% | 98.8% | +1.2 | +0.0 to +3.8 | - | 1.0000 | pass |

Slice verdicts are descriptive: they use no multiple-testing correction and do not change the routing decision.

## Quality versus cost

On the Pareto frontier (no other model is both cheaper and more accurate): `bad`, `cheap`.
