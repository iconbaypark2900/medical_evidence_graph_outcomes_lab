## What changes

<!-- One or two sentences. Say what is different after this change. -->

## Why

<!-- The problem this solves. Link the issue if there is one. -->

## How it was checked

<!-- The commands you ran and what they printed. A fix names the test that fails without it. -->

- [ ] `ruff check .`
- [ ] `python -m pytest`

## Checklist

- [ ] The change does one thing.
- [ ] The title follows [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/), for example `fix: ...` or `docs: ...`.
- [ ] New behaviour has a test. A bug fix has a test that fails without the fix.
- [ ] Docstrings and comments still describe what the code does.
- [ ] No credentials, tokens or patient data are in the change, the tests or the logs it writes.
- [ ] A new endpoint requires an API key, screens its input for PHI, and writes an audit record.
- [ ] The README status table still says what works and what does not.
