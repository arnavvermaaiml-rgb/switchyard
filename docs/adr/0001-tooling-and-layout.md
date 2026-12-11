# ADR 0001: Tooling and project layout

Status: accepted (phase 0)

## Context

The project needs Python 3.12, but my laptop only had 3.14. CI and my laptop must install exactly the same package versions, or a test could pass locally and fail in CI for reasons unrelated to my code.

## Decision

I use uv to install Python 3.12 and manage dependencies. `uv.lock` pins every package version, and CI installs with `uv sync --locked`, which fails if the lockfile is out of date. The code lives in `src/switchyard/` (the "src layout"), so tests run against the installed package and not against whatever happens to be in the current folder. Ruff handles linting and formatting, and mypy runs in strict mode.

## Consequences

Anyone cloning the repo needs uv. In exchange, setup is a single command. uv also adds its own build backend (`uv_build`) to turn the package into an installable form. The src layout catches packaging mistakes early, such as a module that only imports because the tests ran from the repo root.
