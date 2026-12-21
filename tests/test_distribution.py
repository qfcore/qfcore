"""Installation checks: versions, dependencies, provenance, licenses, examples."""
from pathlib import Path
import ast
import subprocess
import sys
from importlib.metadata import version
import qfcore

ROOT = Path(__file__).resolve().parents[1]


def test_version_consistency():
    from qfcore import _editable, _ops
    assert _ops.version == _editable.version == qfcore.__version__ == version("qfcore")


def test_public_exports_match_implementation():
    from qfcore import editable, maps, orbits
    for module, names in (
        (editable, ("EditableQF", "CellMap", "CohomologyRing", "glue_points",
                    "ZigzagSession", "map_zigzag")),
        (maps, ("induced_homology_map",)),
        (orbits, ("OrbitSpace", "orbit_space")),
    ):
        for name in names:
            assert name in qfcore.__all__
            assert getattr(qfcore, name) is getattr(module, name)


def test_editable_first_import_and_round_trip(tmp_path):
    # Start without the module cache populated by pytest collection.
    script = """
import sys
import qfcore
assert "qfcore._ops" not in sys.modules
assert "qfcore._editable" not in sys.modules
assert "EditableQF" in dir(qfcore) and "orbit_space" in dir(qfcore)
from qfcore import EditableQF
assert qfcore.EditableQF is EditableQF
circle = EditableQF()
vertex = circle.add_vertex()
loop = circle.add_edge(vertex, vertex)
circle.save("circle.qfe")
restored = EditableQF.load("circle.qfe")
assert type(restored) is EditableQF
assert restored.cell(loop).facets == [vertex, vertex]
assert restored.homology().betti == (1, 1)
"""
    subprocess.run([sys.executable, "-c", script], check=True, cwd=tmp_path)


def test_core_never_imports_undeclared_packages():
    forbidden = {"psutil", "pandas", "matplotlib", "qfnext", "qfops"}
    for path in (ROOT / "src" / "qfcore").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert not {n.name.split(".")[0] for n in node.names} & forbidden
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                assert node.module.split(".")[0] not in forbidden


def test_installed_core_with_undeclared_imports_blocked():
    subprocess.run([sys.executable, str(ROOT / "tools/check_installation.py")],
                   check=True, cwd=ROOT.parent, capture_output=True, text=True)


def test_core_build_provenance_is_current():
    subprocess.run([sys.executable, str(ROOT / "tools/build_provenance.py"), "--check"],
                   check=True, capture_output=True, text=True)


def test_licenses_and_build_sources_are_present():
    assert (ROOT / "LICENSE").read_text().startswith("MIT License")
    for path in ("vendor/GUDHI_LICENSE", "licenses/pybind11-LICENSE.txt", "licenses/Boost-LICENSE_1_0.txt"):
        assert (ROOT / path).is_file()
    for name in (ROOT / "vendor/CORE_HEADERS.txt").read_text().splitlines():
        assert (ROOT / "vendor/gudhi_include" / name).is_file()


def test_quotient_example():
    subprocess.run([sys.executable, str(ROOT / "examples/quotient.py")],
                   check=True, cwd=ROOT.parent, capture_output=True, text=True)


def test_release_checker_compares_expanded_wheel_tags():
    import runpy
    import pytest
    checker = runpy.run_path(str(ROOT / "tools/check_distributions.py"))["check_wheel_tags"]
    file = "qfcore-1.3.2-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
    first = "cp311-cp311-manylinux2014_x86_64"
    second = "cp311-cp311-manylinux_2_17_x86_64"
    checker(file, [first, second])
    checker(file, [second + ".manylinux2014_x86_64"])
    for tags in ([first], [first, second.replace("cp311", "cp312")],
                 [first, second, "cp311-cp311-macosx_12_0_arm64"]):
        with pytest.raises(ValueError, match="tags differ"):
            checker(file, tags)
