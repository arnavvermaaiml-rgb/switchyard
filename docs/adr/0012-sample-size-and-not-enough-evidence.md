# ADR 0012: Sample size from a pilot, and when the tool refuses to decide

Status: accepted (phase 2)

## Context

A test on too little data either says nothing or, worse, says something by luck. The brief asks for the sample size to be computed and documented, and for the tool to answer "not enough evidence" instead of choosing when the data is too thin.

## Decision

**Sample size.** For a one-sided non-inferiority test on paired data:

    n = (z_(1-alpha) + z_power)^2 * variance / (delta + true_difference)^2

`variance` is the per-example variance of (candidate minus reference). It is measured on a dev pilot run, not assumed. `switchyard sample-size` prints n for each candidate twice: assuming the models are truly equal, and assuming the pilot's observed difference is the truth. If the observed difference is already below -delta, the second answer is that the model cannot pass at any size. A simulation test checks that at the computed n, the test passes about 80% of the time when the models really are equal.

**Refusing to decide.** A candidate gets "not enough evidence" before any test is run when any of these holds:
- **Different examples:** the two models were not run on exactly the same examples.
- **Uneven repeats:** repeats are incomplete or differ in number between the two models.
- **Too few examples:** fewer than 30 are compared.
- **Too many errors:** more than 5% of either model's calls errored. Errors count as wrong answers, so a high rate means the run measured an outage, not the model.

After the test, "not enough evidence" also covers an interval that crosses -delta.

Every boundary is inclusive on the allowed side and tested at its exact value: 30 examples are enough, and exactly 5% errors is allowed.

## Consequences

The 30-example floor is a guard against nonsense, not a guarantee of power. The sample-size output is what says whether a run was big enough for a given margin. Slices use the same floor, so most slices of a modest dataset will honestly report "not enough evidence". Free-tier quotas cap how many examples fit in a day, so a well-sized test run may take several days. The quota guard stops each day cleanly, and the run resumes under the same run id.
