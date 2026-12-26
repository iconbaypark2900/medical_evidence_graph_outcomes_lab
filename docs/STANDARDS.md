# Standards

This project follows published standards, not house rules. Each row names the
standard, where it is published, and the check that enforces it here. Where
nothing enforces a standard yet, the row says so. Sources were last checked on
26 December 2026.

## Python

| Area | Standard | Enforced by |
| --- | --- | --- |
| Layout, imports | [PEP 8](https://peps.python.org/pep-0008/) | ruff `E`, `W`, `I` in CI |
| Names | [PEP 8, "Naming Conventions"](https://peps.python.org/pep-0008/#naming-conventions) | **Not yet.** 21 findings, most of them the `X` and `y` of scikit-learn code |
| Line length | 100. PEP 8 allows up to 99 by agreement, so this is one over | ruff `E501` |
| Docstrings | [PEP 257](https://peps.python.org/pep-0257/) | **Not yet.** 329 layout findings, so the rule family is off |
| Comments | [PEP 8, "Comments"](https://peps.python.org/pep-0008/#comments): complete sentences, kept true to the code, saying why | Review. No tool checks this |
| Exceptions | [PEP 8, "Programming Recommendations"](https://peps.python.org/pep-0008/#programming-recommendations); chain with `raise ... from` ([PEP 3134](https://peps.python.org/pep-3134/)) | ruff `E722`, `B904`, `S110` |
| Type hints | [PEP 484](https://peps.python.org/pep-0484/) | **Not yet.** The code is annotated, but no type checker runs |
| Packaging | [pyproject.toml specification](https://packaging.python.org/en/latest/specifications/pyproject-toml/); versions and pins follow [PEP 440](https://peps.python.org/pep-0440/) | The install step in CI |

The rule families are listed in `pyproject.toml` under `[tool.ruff.lint]`. A
finding is fixed, not silenced. Each `# noqa` in the code gives its reason on
the same line or the line above.

## Security

The service accepts patient-level data over HTTP, so a web and API standard
applies in full.

| Area | Standard | Enforced by |
| --- | --- | --- |
| Risk lists | [OWASP Top 10:2025](https://owasp.org/Top10/2025/) and [OWASP API Security Top 10, 2023](https://owasp.org/API-Security/editions/2023/en/0x11-t10/) | Used as the checklist in review |
| Requirement list | [OWASP ASVS 5.0.0](https://github.com/OWASP/ASVS/tree/v5.0.0) | **Not yet.** The project has not been assessed against it |
| Authentication (API2:2023) | When API keys are configured, every analysis endpoint needs one. With none configured the API is open and says so, and a public bind is refused | `tests/test_api_backend.py`, `tests/test_start_system.py` |
| Injection (A05:2025) | Queries pass values as parameters, never inside the query text ([OWASP Injection Prevention](https://cheatsheetseries.owasp.org/cheatsheets/Injection_Prevention_Cheat_Sheet.html)). Cypher cannot take a label as a parameter; labels come from a fixed table in the code | Review. No lint rule reads Cypher; ruff `S608` covers SQL only |
| XML from the network | Parsed with `defusedxml` ([OWASP XXE Prevention](https://cheatsheetseries.owasp.org/cheatsheets/XML_External_Entity_Prevention_Cheat_Sheet.html)) | ruff `S314` |
| Audit trail (A09:2025 Security Logging and Alerting Failures) | Each analysis is recorded with who asked and when. The record holds metadata, never patient content, and a hash of the caller's key rather than the key | `tests/test_audit.py` |
| Unsafe calls (shell, `eval`, weak hashes, unsafe deserialisation) | The [bandit rule set](https://docs.astral.sh/ruff/rules/#flake8-bandit-s) | ruff `S` in CI |
| A03:2025 Software Supply Chain Failures | Dependencies checked against the Python Packaging Advisory Database with [pip-audit](https://github.com/pypa/pip-audit), a PyPA tool | `.github/workflows/deps-audit.yml`, weekly and on dependency changes. It covers what `pyproject.toml` installs with the `dev` and `graph` extras. **Not yet:** the `ui`, `phi` and `tracking` extras; `requirements.txt`, which the Dockerfiles install; and torch itself, whose CPU build is not on PyPI, so pip-audit skips it |
| CI pipeline | [GitHub Actions secure use reference](https://docs.github.com/en/actions/reference/security/secure-use) | Every workflow sets `permissions: contents: read`. Only actions published by GitHub are used. **Not yet:** pinning them to a commit SHA |
| Reporting a flaw | [GitHub security policy](https://docs.github.com/en/code-security/getting-started/adding-a-security-policy-to-your-repository) | `SECURITY.md` |

## API and data stores

| Area | Standard | Enforced by |
| --- | --- | --- |
| API description | [OpenAPI Specification](https://spec.openapis.org/oas/latest.html). FastAPI generates the document, at version 3.1.0 | A test checks that every analysis endpoint is in it |
| HTTP status codes | [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110): 401 without a key, 422 for a payload that fails validation, 503 when no model is trained | The API tests assert the codes |
| SQL | Does not apply: there is no SQL database. The stores are Neo4j, OpenSearch and Qdrant | |

## Containers and delivery

| Area | Standard | Enforced by |
| --- | --- | --- |
| Images | [Docker build best practices](https://docs.docker.com/build/building/best-practices/): a slim official base, a non-root user, no cache left in the layer | Review. **Not yet:** a Dockerfile linter, and a base image pinned by digest |
| Configuration | [The Twelve-Factor App, III. Config](https://12factor.net/config): API keys and state paths can be set from the environment | `tests/test_config_honesty.py` checks that the config file does not claim a capability the code lacks |
| Tests | Every fix comes with a test that fails without it | Review |

## Changes

| Area | Standard | Enforced by |
| --- | --- | --- |
| Commit messages | [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/) | Review. Not machine-checked |
| Pull requests | No official standard exists. This project uses GitHub's [pull request template](https://docs.github.com/en/communities/using-templates-to-encourage-useful-issues-and-pull-requests/creating-a-pull-request-template-for-your-repository) | `.github/PULL_REQUEST_TEMPLATE.md`; CI runs on every pull request |

## Does not apply

- **TypeScript.** There is none here; the frontend is Streamlit, in Python.
