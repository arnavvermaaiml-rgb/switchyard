# ADR 0013: Label agreement with Cohen's kappa, and tracking who wrote each example

Status: accepted (phase 2)

## Context

My own domain dataset (QuickBite, a fictional food delivery app) is labelled by one person: me. Gold labels are only as good as my consistency. Also, if an LLM helps write the messages, a benchmark of LLMs on LLM-written text may flatter them.

## Decision

**Two passes, at least three days apart.** Each pass is a CSV with `id`, `label` and an optional `labeled_on` date. `switchyard kappa` reports:
- observed agreement, chance agreement and Cohen's kappa, with its Landis and Koch (1977) band, named as a convention and not a law
- the most common confusions
- the number of days between the passes, with a warning under three days

Ids that appear in only one pass are left out and reported. When every label is the same, chance agreement is 1 and kappa is undefined, so the tool says "undefined" rather than printing a number. A review sheet lists every disagreement with an empty `final` column, and the final gold labels come from that review.

**Origin of each example.** Examples may carry `written_by`: `author`, `llm_draft` or `public`. Reports turn each origin into its own slice automatically. Results on my own writing and on LLM drafts are therefore always visible side by side.

**One source for long prompt text.** A manifest may load its system prompt from a file (`system_prompt_file`). The refund task uses this for `REFUND_POLICY.md`. The file's bytes are part of the dataset hash, so editing the policy invalidates earlier decisions (ADR 0011).

## Consequences

Kappa from one person measures consistency, not correctness: I can be consistently wrong. The label guide and the disagreement review are what guard against that. The QuickBite scaffold has no examples yet; the agreement numbers will appear only after both passes are done.
