# Repository layout

## Python package and native extensions

QFcore 1.3.2 installs one Python package, `qfcore`. The package exports
the public classes and functions directly. The three native extensions
implement distinct operations behind that API.

| Python modules | Main responsibilities | Native extension |
| --- | --- | --- |
| `qfcore`, `qfcore.qftree` | `FlagComplex`, `QFTree`, `QFMap`, local quotients and `.qft` files | `qfcore._native` |
| `qfcore.maps` | F₂ chain algebra and induced homology maps for QF-trees | `qfcore._ops` |
| `qfcore.editable`, `qfcore.orbits`, `qfcore.presentations` | `EditableQF`, `CellMap`, gluing, cup products, π₁ presentations, zigzag, orbit spaces and `.qfe` files | `qfcore._editable` |

See the [API migration guide](API.md#upgrading-from-130) for the 1.3.0 import paths.

The only runtime dependency is NumPy. The sdist contains the C++ sources and the
GUDHI headers they include; the wheels contain the Python modules, the compiled
extensions and the license files.

## Tests, tools and data

- `tests/` contains the test suite. `tests/data/input_sphere.qft` is a small
  binary fixture for the `.qft` reader.
- `tools/build_provenance.py` writes and checks the build-input manifest
  `src/qfcore/_build_inputs.sha256`.
- `tools/check_distributions.py` checks the file lists, metadata and platform
  tags of built sdists and wheels.
- `tools/check_installation.py` runs a few basic operations on the installed
  package with psutil, pandas and matplotlib blocked from import.
- `ci/install_boost_headers.sh` installs a pinned Boost release for the wheel
  builds.
- `tools/star_locality.py` and `tools/plot_star_locality.py` reproduce the
  closed-star experiment and its plot from a new run.

Compiled binaries, build outputs and files written by the examples are ignored
by Git.
