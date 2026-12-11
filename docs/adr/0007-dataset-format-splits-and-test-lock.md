# ADR 0007: Dataset format, hash splits and the locked test set

Status: accepted (phase 1)

## Context

The test set must only be used for final reports. If I look at test scores while changing prompts, the final number is too optimistic. Splits must also stay stable as a dataset grows, and duplicates across splits have to be found.

## Decision

A dataset is a folder with `manifest.toml` (task, labels, prompt, source, license, citation) and `examples.jsonl`. Loading validates everything and reports every problem with its line number.

An example's split is the one its source defines, if any. Otherwise it comes from a hash of the example id, so adding examples never moves existing ones.

The test set is locked in two ways. Tuning code receives a `DevSet` type, so mypy rejects passing in test data. At runtime, the only way to get a `TestSet` is `SplitData.test(purpose="final_report", ...)`. That call logs every access in SQLite, and refuses a second look with the same configuration unless `allow_repeat=True` is passed on purpose. On the command line, `--split test` also needs `--final-report`.

Leakage is checked with character 5-gram Jaccard similarity on normalized text. Prefix filtering keeps the check fast, and a property test checks it against brute force.

## Consequences

Hash splits are not stratified by label, so `label_balance()` exists to check them. The repeat check guards against careless re-looking, not against someone determined to cheat. Running the check on BANKING77 found that 151 of its 3,080 official test messages (4.9%) have an exact or near duplicate in the official train split, which is my dev split. Reports should show results with and without those examples.
