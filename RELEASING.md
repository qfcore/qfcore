# Release QFcore 1.3.0

Run the release workflow with `target=none` on the reviewed branch first.
This builds a source archive and 20 wheels: CPython 3.10–3.14, macOS Intel
and Apple Silicon, and manylinux x86-64 and arm64. Each wheel is installed
and tested by cibuildwheel, and the final inventory must be complete.

Only after build-only CI passes, merge the reviewed software change and
prepare the matching `v1.3.0` tag and GitHub release. Publishing that
GitHub release triggers the PyPI job. Verify the PyPI trusted publisher
matches owner `qfcore`, repository `qfcore`, workflow `release.yml`,
and environment `pypi`. Do not upload the source archive by itself.

See [Unix release targets](docs/UNIX_RELEASE.md) for the runner matrix.
The manuscript and private research archive are not part of this branch.
