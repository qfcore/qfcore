"""Exercise the installed library with packages it does not depend on blocked from import."""
from __future__ import annotations
import argparse
import importlib.abc
import importlib.util
from importlib.metadata import version
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

UNDECLARED = {"psutil", "pandas", "matplotlib"}


class BlockUndeclared(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in UNDECLARED:
            raise ModuleNotFoundError("Undeclared dependency blocked: " + fullname)
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-only", action="store_true", help="also require that these packages are not installed at all")
    args = parser.parse_args()
    if args.core_only:
        for name in sorted(UNDECLARED):
            if importlib.util.find_spec(name) is not None:
                raise RuntimeError(f"Not a core-only environment: {name} is installed")
    sys.meta_path.insert(0, BlockUndeclared())
    import qfcore
    from qfcore import EditableQF, ZigzagSession, induced_homology_map, orbit_space
    assert qfcore.__version__ == version("qfcore")
    assert qfcore._editable.version == qfcore._ops.version == qfcore.__version__
    assert all(getattr(qfcore, name) is not None for name in qfcore.__all__)
    if args.core_only:
        for retired in ("qfnext", "qfops"):
            assert importlib.util.find_spec(retired) is None, retired
    rotation = {0: 1, 1: 2, 2: 0}
    orbit = orbit_space([(0, 1), (1, 2), (0, 2)], [rotation])
    assert isinstance(orbit, qfcore.OrbitSpace)
    assert isinstance(orbit.space, EditableQF)
    assert orbit.space.homology().betti == (1, 1)
    assert qfcore.self_test(verbose=False)
    k = qfcore.FlagComplex.from_graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)], max_dim=1)
    a = k.induced_subcomplex([0, 1])
    q = k.quotient(a)
    assert q.has_compact_storage and not q.has_flag_pair_certificate
    assert q.betti_numbers() == [1, 1]
    assert k.local_quotient(a).compact().betti_numbers() == [1, 1]
    target, cell_map = q.collapse([], return_map=True)
    assert induced_homology_map(cell_map).ranks == (1, 1)
    with TemporaryDirectory(prefix="qf-install-") as directory:
        path = Path(directory) / "cycle.qft"
        q.save(path)
        assert int.from_bytes(path.read_bytes()[8:12], 'little') == 3
        loaded = qfcore.QFTree.load(path)
        assert loaded.has_compact_storage and loaded.betti_numbers() == [1, 1]
        triangle = qfcore.FlagComplex()
        triangle.insert((0, 1, 2))
        boundary = triangle.subcomplex([len(s) <= 2 for s in triangle.simplices()])
        hollow = triangle.quotient(boundary)
        assert hollow.has_compact_storage and not hollow.is_strictly_graded()
        assert hollow.storage_statistics()['dimension_bytes'] == 0
        assert hollow.betti_numbers() == [1, 0, 1]
        hollow.save(path)
        restored = qfcore.QFTree.load(path)
        assert restored.has_compact_storage and restored.cell_dimension(1) == 2
        assert restored.betti_numbers() == [1, 0, 1]
        editable = EditableQF()
        v = editable.add_vertex()
        x, y = editable.add_edge(v, v), editable.add_edge(v, v)
        editable.attach_disk([(x, 1), (y, 1), (x, -1), (y, -1)], basepoint=v)
        assert editable.homology().betti == (1, 2, 1)
        assert editable.cohomology().cup(1, 0, 1, 1)
        assert editable.fundamental_group()[0].relators
        editable.save(Path(directory) / "torus.qfe")
        assert EditableQF.load(Path(directory) / "torus.qfe").homology().betti == (1, 2, 1)
        circle = EditableQF()
        v = circle.add_vertex()
        edge = circle.add_edge(v, v)
        zigzag = ZigzagSession(circle)
        disk = zigzag.attach_disk([(edge, 1)], basepoint=v)
        zigzag.delete(disk)
        assert zigzag.barcode()
    assert not (UNDECLARED & set(sys.modules))
    print(f"qfcore {qfcore.__version__}: installed core API OK")


if __name__ == "__main__":
    main()
