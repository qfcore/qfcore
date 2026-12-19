# Unix release targets

qfcore's binary release targets are Linux and macOS. A Git repository, Git
bundle and source archive are platform independent; a native wheel is specific
to an operating system, architecture and Python ABI.

| System | Architecture | Wheel target | Status of the local 1.3.0 kit |
|---|---|---|---|
| Linux with glibc | x86_64 | manylinux, CPython 3.10–3.14 | CI configured; wheels not yet built |
| Linux with glibc | aarch64 | manylinux, CPython 3.10–3.14 | CI configured; wheels not yet built |
| macOS, Intel | x86_64 | macOS, CPython 3.10–3.14 | CI configured; wheels not yet built |
| macOS, Apple Silicon | arm64 | macOS, CPython 3.10–3.14 | CPython 3.13 wheel built and tested |

Other Unix systems, including FreeBSD and musl-based Linux distributions, have
not been validated as binary release targets. The existing macOS wheel must
not be renamed or relabelled as a Linux wheel.

## Install from source on Linux now

On Debian/Ubuntu, install the build prerequisites, then install the checkout
into a virtual environment:

```bash
sudo apt-get install build-essential python3-dev python3-venv libboost-dev
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install '.[test]'
python tools/check_installation.py --core-only
python -m pytest -q tests
```

These are reproduction instructions, not a claim that this release has already
passed a Linux run. Fedora uses `gcc-c++`, `python3-devel` and `boost-devel` for
the corresponding prerequisites. See INSTALLATION.md for macOS prerequisites.

## Build the four-platform wheel set

The workflow `.github/workflows/release.yml` uses native Linux x86_64, Linux
aarch64, macOS arm64 and macOS x86_64 runners, with explicit `CIBW_ARCHS`.
`cibuildwheel` builds and repairs the Linux wheels in manylinux containers.
Each wheel is installed and tested before upload as a workflow artifact.

Once this branch is available on the authorized GitHub repository, dispatch
the workflow with `target=none` from the Actions interface. That setting
produces build artifacts without publishing a package. The corresponding CLI
commands, after GitHub authentication, are:

```bash
gh workflow run release.yml --repo qfcore/qfcore --ref release/1.3.0 -f target=none
gh run list --repo qfcore/qfcore --workflow release.yml --branch release/1.3.0
```

Use the displayed run ID to watch the run and download its successful artifacts:

```bash
gh run watch RUN_ID --repo qfcore/qfcore --exit-status
gh run download RUN_ID --repo qfcore/qfcore --pattern 'core-*' --dir unix-dist
```

Replace `RUN_ID` with the actual ID. This local delivery has not pushed the
branch or dispatched the workflow. A Linux/container runner or an authenticated
GitHub runner is needed to produce and validate the pending binaries.
