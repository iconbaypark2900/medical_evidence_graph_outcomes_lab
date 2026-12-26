# Contributing

## Set up

```bash
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch  # CPU-only
.venv/bin/pip install -e '.[dev]'
```

## Before you open a pull request

```bash
.venv/bin/ruff check .
.venv/bin/python -m pytest
```

CI runs the same two commands on Python 3.11 and 3.13, then the integration
tests against real Neo4j, OpenSearch and Qdrant. A pull request is merged only
when CI passes.

## Rules

- Follow the published standards listed in [docs/STANDARDS.md](docs/STANDARDS.md).
  They are enforced by the checks above, not by taste.
- Fix a finding; do not silence it. A `# noqa` needs its reason beside it.
- A bug fix comes with a test that fails without it. A test must be able to
  fail: assert that the request succeeded before asserting what it left behind.
- Use synthetic or de-identified data only, in code, tests, issues and logs.
- Say what does not work. The README status table and `/api/health` describe
  what the service really does; keep them true when you change it.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):
  `fix: ...`, `feat: ...`, `docs: ...`, `test: ...`, `chore: ...`.

## Security

Do not open a public issue for a vulnerability. See [SECURITY.md](SECURITY.md).
