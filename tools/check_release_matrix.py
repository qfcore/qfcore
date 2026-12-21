"""Fail closed unless all approved CPython/Unix wheels are present."""
from pathlib import Path
import runpy
import sys
from check_distributions import inspect_archive

def slot(name):
    package, version, python, abi, platforms = name.removesuffix(".whl").split("-")
    if (package, version) != ("qfcore", VERSION) or python != abi:
        raise ValueError(f"Unexpected wheel or ABI: {name}")
    tags = platforms.split(".")
    kinds = set()
    for tag in tags:
        if tag.startswith("macosx_") and tag.endswith("_arm64"):
            kinds.add("mac-arm64")
        elif tag.startswith("macosx_") and tag.endswith("_x86_64"):
            kinds.add("mac-x86_64")
        elif tag.startswith("manylinux") and tag.endswith("_aarch64"):
            kinds.add("linux-aarch64")
        elif tag.startswith("manylinux") and tag.endswith("_x86_64"):
            kinds.add("linux-x86_64")
        else:
            raise ValueError(f"Unexpected platform tag: {tag}")
    if len(kinds) != 1:
        raise ValueError(f"Ambiguous wheel platform: {name}")
    return python, kinds.pop()

VERSION = runpy.run_path(str(Path(__file__).resolve().parents[1] / "src/qfcore/_version.py"))["__version__"]
EXPECTED = {(f"cp3{i}", a) for i in range(10, 16) for a in ("mac-arm64", "mac-x86_64", "linux-aarch64", "linux-x86_64")}
if __name__ == "__main__":
    directory = Path(sys.argv[1])
    wheels = sorted(directory.glob("*.whl"))
    archive = directory / f"qfcore-{VERSION}.tar.gz"
    if len(wheels) != len(EXPECTED) or not archive.is_file() or len(list(directory.iterdir())) != len(EXPECTED) + 1:
        sys.exit(f"Incomplete release: {len(wheels)} wheels, expected {len(EXPECTED)}. Matching sdist present: {archive.is_file()}")
    actual = {slot(p.name) for p in wheels}
    if actual != EXPECTED:
        sys.exit(f"Incorrect release matrix. Missing: {EXPECTED - actual}; unexpected: {actual - EXPECTED}")
    for p in [archive, *wheels]:
        if inspect_archive(p, for_pypi=True)["version"] != VERSION:
            sys.exit(f"Wrong package version inside {p.name}")
    print(f"Verified one sdist and all {len(EXPECTED)} distinct wheels")
