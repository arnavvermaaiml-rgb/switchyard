# ADR 0003: Guarding commit authorship

Status: accepted (phase 0)

## Context

I want every commit in this repo to show only me as the author, with no tool attribution trailers in messages, files or history.

## Decision

There are two layers. A `commit-msg` hook in `.githooks/` removes attribution trailer lines and rejects the commit if a banned phrase is still anywhere in the message. CI then runs the same script over every commit in the full history and every tracked file. The script builds its banned phrases from pieces, so it never contains them literally and does not flag itself. It uses only the standard library, so the hook works before any virtual environment exists.

## Consequences

Hooks are not copied by `git clone`. Each clone has to run `git config core.hooksPath .githooks` once, and anyone can skip the hook with `--no-verify`. That is why CI matters: a local hook is a convenience, while the CI scan is the guarantee. The scan is a substring match, so a legitimate sentence that happens to use one of the banned phrases will also fail. I accept that and reword the sentence.
