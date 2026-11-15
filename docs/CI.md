# CI/CD

## What runs

`.github/workflows/ci.yml` runs on every pull request and on pushes to `main` and `develop`:
`uv sync --locked`, then `make qa` (ruff check, pytest, generate the dataset, generator integrity check) on Python 3.12 and 3.13.

Hardening: `permissions: contents: read`, `persist-credentials: false`, concurrency with
cancel-in-progress, job timeout, no `pull_request_target`, third-party actions pinned to commit SHAs
(update via Dependabot; the version is a trailing comment on each pin line, which Dependabot keeps current).
The runner image is pinned to `ubuntu-26.04` instead of `ubuntu-latest`, so GitHub moving the
`latest` label cannot change CI behavior unannounced. Bump it by hand when you want a new image.

No artifacts are uploaded; generated data in `out/` stays out of CI and out of git
(`out/bronze/`, `out/truth/` are ignored).

## Intentionally not in CI

- **Confidentiality scan (`make scan`)**: its denylist lives outside the repo, so CI cannot run it.
  It stays a local gate: run it before Gate C and before any push of sensitive content.
- **Type checking**: no type checker is configured in the project, so none is run. Gap, not an oversight.
- **CD**: this is a dataset generator, not a deployed service, and the repo is private. There is no
  release or deploy workflow. Revisit if the dataset or package is ever published.

## Manual GitHub follow-ups (not applied)

1. Push `develop` and `ci/github-actions`, open a PR into `main`.
2. Settings > Branches: protect `main` and `develop`: require PR, require status checks to pass
   (`qa (py3.12)`, `qa (py3.13)`) and branch up to date, block force pushes and deletions.
3. Settings > Code security: enable Dependabot alerts and security updates (version updates are
   configured in `.github/dependabot.yml`).
4. Settings > Actions > General: default workflow token read-only; require approval for outside
   collaborators' workflows.
5. Confirm the CODEOWNERS handle in `.github/CODEOWNERS` is correct.
