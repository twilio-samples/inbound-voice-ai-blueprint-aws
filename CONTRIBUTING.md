# Contributing to Twilio

All third party contributors acknowledge that any contributions they provide will be made under the same open source license that the open source project is provided under.

## How to contribute

This is a sample. It shows one way to build a voice AI agent with Twilio and AWS; it isn't a supported product. We welcome issues and pull requests that fix bugs, correct the docs or make the sample clearer.

- **Report a problem.** Open a GitHub issue with what you ran, what you expected and what happened. Leave out phone numbers, credentials and call recordings.
- **Report a security issue.** Don't open a public issue: report it through Twilio's Vulnerability Disclosure Program, as described in [SECURITY.md](SECURITY.md).
- **Propose a change.** For anything larger than a small fix, open an issue first so we can agree on the approach. Then send a pull request against `main`.

## Before you open a pull request

Run the tests and code checks described in the [README](README.md) ("Tests" and "Code quality checks"):

```bash
uv run pytest tests -q
(cd infra && uv run pytest -q)
uv run ruff check .
uv run mypy
```

Keep each pull request to one change, add or update tests for behavior you change, and update the docs when a setting or step changes.

## Code of conduct

This project follows the [Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md). By taking part, you agree to follow it.
