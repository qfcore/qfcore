# Release QFcore 1.3.2

Push the reviewed `codex/release-1.3.2` branch for a build without publication.
This builds a source archive and 24 wheels covering CPython 3.10–3.15, macOS Intel
and Apple Silicon, and manylinux x86-64 and arm64. Each wheel is installed
and tested by cibuildwheel, and the final inventory must be complete.

Only after build-only CI passes, merge the reviewed software change and
prepare the matching `v1.3.2` tag and GitHub release. Publishing that
GitHub release triggers the PyPI job. Verify the PyPI trusted publisher
matches owner `qfcore`, repository `qfcore`, workflow `release.yml`,
and environment `pypi`. Do not upload the source archive by itself.

The release event rebuilds the artifacts. Check the exact release commit,
tag, matrix and SHA-256 hashes from that run before approving the PyPI
environment. A previous branch build has its own hashes.

See [Unix release targets](docs/UNIX_RELEASE.md) for the runner matrix.
The manuscript and private research archive are not part of this branch.
