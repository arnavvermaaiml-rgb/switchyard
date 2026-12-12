# ADR 0010: The routing decision is a non-inferiority test on paired, clustered data

Status: accepted (phase 2)

## Context

The question SwitchYard answers is not "which model scored highest?" but "is this cheaper model worse than the reference by more than a margin I can accept?". A plain comparison of two accuracies ignores three things. Both models answer the same examples, so their results are paired. Repeated runs of the same example are not independent. And testing several candidates at once gives several chances for one to look good by luck.

## Decision

- **The unit of evidence is the example.** For each example, each model's correctness is averaged over repeats. The per-example difference (candidate minus reference) is what gets resampled. Resampling examples with their repeats kept together is a cluster bootstrap. It puts run-to-run variance inside the interval instead of treating repeats as extra data.
- **The test.** With margin delta, the null hypothesis is "the candidate is worse by delta or more". The bootstrap p-value is the share of resampled differences at or below -delta, with a +1 correction so it is never zero. A candidate passes when that p-value, after Holm correction across all tested candidates, is strictly below alpha (0.05). It fails when the mirror-image p-value says it is clearly worse than -delta. Otherwise the answer is "not enough evidence".
- **Holm, not Bonferroni.** Holm controls the chance of any false pass across the family, and it passes a good candidate at least as often as Bonferroni does. Every candidate that reached the test belongs to the family, including ones whose interval crossed the margin. A candidate stopped by a data check (see ADR 0012) never reached the test, so it is not in the family.
- **McNemar is reported, not used to decide.** It tests "do the two models differ at all?" on the first repeat's discordant examples. A non-significant McNemar result does not show the models are equivalent, which is why it cannot make the routing call.
- **The choice.** Among passing candidates, the one with the lowest measured mean list cost per call wins, if that is lower than the reference's. Measured cost, not price per token, because a model that writes ten times the tokens costs ten times more. A candidate with no known price can pass but cannot be chosen.

## How it is tested

Simulations check that the one-sided 95% bounds cover the true difference 91 to 99% of the time over 300 simulated datasets, and that the sample-size formula gives about 80% power. Hypothesis checks invariants: swapping the models negates the difference, a wider margin never makes passing harder, and the chosen model is always a passing one that is cheaper than the reference.

Mutation testing (`mutmut`) changes `decide.py` in 428 small ways and checks that the tests notice. It found three real problems, all now fixed with regression tests:

1. **Holm family too small.** Candidates whose interval crossed the margin were left out of the Holm family, which made the correction too lenient.
2. **Inexact alpha.** `alpha` was computed as `1 - 0.95`, which is `0.050000000000000044` in floating point, so a p-value of exactly 0.05 passed. Alpha is now rounded.
3. **Untested boundaries.** Several boundaries were untested: exactly alpha, exactly 30 examples, exactly a 5% error rate, and a cost order that differs from the name order.

Now 418 of the 428 mutants are caught. The other 10 cannot be caught by any test, because the mutated code behaves identically:
- **Upper-cased column names (8):** `sqlite3.Row` looks up column names without regard to case.
- **Changed `dict.get` defaults (2):** both defaults give the same "unknown cost".

A weekly CI job fails if more than these 10 survive.

## Consequences

The bootstrap with 10,000 resamples takes about a second per candidate in plain Python, which is acceptable for a report. A percentile bootstrap is a little optimistic for very small samples. That is one more reason for the minimum-sample rule in ADR 0012. The decision assumes the examples represent the traffic the gateway will see. If they do not, the guarantee does not carry over, and no statistics can fix that.
