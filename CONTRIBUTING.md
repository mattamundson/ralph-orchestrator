# Contributing to ralph-orchestrator

Thanks for the interest. This library was extracted from a working multi-agent system, so contributions that reflect real production usage are most welcome.

## Quick start

```bash
git clone https://github.com/mattamundson/ralph-orchestrator.git
cd ralph-orchestrator
pip install -e ".[dev]"
pytest
```

Python 3.10+. No external services required for tests.

## Scope

**In scope:**
- New conflict-resolution strategies for `agent_memory`
- Additional persistence backends for `token_tracker` (Postgres, Redis)
- Pricing-table updates as Anthropic / OpenAI ship new models
- Auth middleware for `fastapi_router`
- Prometheus / OpenTelemetry exporters
- Docs, examples, type-hint tightening

**Out of scope:**
- Wrappers around specific LLM SDKs — keep this library provider-agnostic
- Heavy framework integrations (LangChain, LlamaIndex) — those belong in adapter packages
- Anything that pulls in a third-party runtime dependency for the core path. FastAPI stays optional.

## How to land a change

1. **Open an issue first** for anything beyond a typo. We're more likely to merge a small, scoped PR than a big surprise.
2. **Write a failing test first.** Every new behavior gets a test in `tests/`. The existing tests use `pytest` + `pytest-asyncio`.
3. **Keep public APIs typed.** `mypy --strict` should still pass on new code.
4. **One concept per PR.** Split refactors from feature work.
5. **Conventional commit messages:** `feat(token_tracker): ...`, `fix(circuit_breaker): ...`, `docs: ...`.

## What "production-grade" means here

- Defensive defaults: a misconfigured caller should fail loudly, not silently drift.
- Observability built in: anything that can fail surfaces a metric or a log line.
- Backwards-compatible by default. Breaking changes go behind a deprecation cycle.
- Performance budgets are explicit — see comments in `circuit_breaker.py` and `agent_metrics.py`.

## Reporting bugs

A good bug report includes:
- The minimal reproduction (code snippet, not a full app)
- Python version, OS, library version
- Expected vs. actual behavior
- Whether the bug reproduces in the test suite

## License

By contributing, you agree your contributions will be licensed under the [MIT License](./LICENSE).
