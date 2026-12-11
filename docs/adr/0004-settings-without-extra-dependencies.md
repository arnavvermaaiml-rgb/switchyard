# ADR 0004: Settings without extra dependencies

Status: accepted (phase 0)

## Context

SwitchYard needs a few settings: whether paid calls are allowed, a spend cap, API keys, and the Ollama address. The usual libraries for this are `pydantic-settings` and `python-dotenv`. Neither is in the approved stack, and I want each added dependency to earn its place.

## Decision

`config.py` has a small `.env` parser (about 20 lines) and a frozen pydantic `Settings` model. Real environment variables override the file. The defaults are the safe ones: paid calls off and a $0 cap. Booleans accept only a short list of spellings, so a typo like `ALLOW_PAID_CALLS=ture` is an error rather than a silent `false`. Keys are `SecretStr`, so printing settings does not show them.

## Consequences

The parser handles simple `KEY=VALUE` lines, comments, `export` prefixes and surrounding quotes. It does not handle multi-line values or `${VAR}` expansion. If I ever need those, switching to `pydantic-settings` is a small change.
