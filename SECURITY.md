# Security policy

This service runs analyses on patient-level data. Its stated scope is
de-identified or synthetic data. A flaw that exposes patient content, or lets
an unauthenticated caller run an analysis, is the kind of report this policy
exists for.

## Reporting a vulnerability

Use **GitHub's private vulnerability reporting** on this repository
(Security → Report a vulnerability). That keeps the report private until there
is a fix. Please do not open a public issue for a security problem, do not
include real patient data in a report, and do not test against anyone's
deployment but your own.

What helps: the version or commit, what an attacker would gain, and the
smallest reproduction you can manage.

Expect an acknowledgement within a few days. This is a maintained project, not
a funded programme with a service level; it will tell you honestly where a
report stands.

## What counts

**In scope**

- Reaching an analysis endpoint without a valid API key when keys are
  configured, or serving other machines when none are.
- Patient content appearing in the audit log, an application log, a metric
  label or an error message.
- A payload with direct identifiers getting past the PHI screen for a kind of
  identifier the screen claims to detect.
- Injection through a query, a cohort definition, or text fetched from PubMed
  or ClinicalTrials.gov.
- A vulnerable dependency that this project's own code makes reachable.

**Known and stated, not hidden**

- **The default PHI screen does not detect names or addresses.** It matches
  national ids, emails, phone numbers, dates of birth and long digit runs.
  `/api/health` reports this.
- **With no API keys configured the API is unauthenticated.** It says so at
  startup, in the frontend and in the health payload, and `start_system.py`
  refuses to bind a public address in that state.
- **Keys in the config file are stored in plain text.** Prefer the
  `MEG_API_KEYS` environment variable.
- **OIDC, OPA, Vault and Presidio-by-default are not integrated.** The status
  table in the README lists what is and is not.

**Out of scope**

- Wrong statistical results. Those are bugs, and a public issue is the right
  place for them.
- Problems in Neo4j, OpenSearch, Qdrant or another service this project
  connects to.

## How the project guards itself

The checks are listed in [docs/STANDARDS.md](docs/STANDARDS.md): static security
rules on every change, tests for authentication, the audit trail and the PHI
screen, and a weekly audit of dependencies against the Python Packaging
Advisory Database.
