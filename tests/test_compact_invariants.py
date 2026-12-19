"""Compact storage preserves ordered topology beyond boundary matrices.

Flag and nonflag triangulations of a torus and S1 vee S1 vee S2 have the same Betti vector.
Their cup products and group presentations distinguish them. We compare the
complete deterministic records and native invariants across both encodings,
then verify that the induced identity maps preserve the ring products.
"""
from itertools import combinations

import numpy as np
import pytest

from qfcore import FlagComplex, QFMap, QFTree
from qfnext import CellMap, EditableQF


def _torus(*, flag=True):
    side = 4 if flag else 3
    vertex = lambda i, j: (i % side) * side + j % side
    triangles = []
    for i in range(side):
        for j in range(side):
            a, b, c, d = vertex(i, j), vertex(i + 1, j), vertex(i + 1, j + 1), vertex(i, j + 1)
            triangles.extend([(a, b, c), (a, c, d)])
    if flag:
        edges = {tuple(sorted(e)) for t in triangles for e in combinations(t, 2)}
        return FlagComplex.from_graph(side * side, sorted(edges), max_dim=None)
    k = FlagComplex()
    for triangle in triangles:
        k.insert(triangle)
    return k


def _wedge(*, flag=True):
    if not flag:
        k = FlagComplex()
        for circle in ((0, 1, 2), (0, 3, 4)):
            for edge in combinations(circle, 2):
                k.insert(edge)
        for triangle in combinations((0, 5, 6, 7), 3):
            k.insert(triangle)
        return k
    cycles = [(0, 1), (1, 2), (2, 3), (0, 3),
              (0, 4), (4, 5), (5, 6), (0, 6)]
    opposite = {frozenset(e) for e in [(0, 7), (8, 9), (10, 11)]}
    sphere = [e for e in combinations([0, 7, 8, 9, 10, 11], 2)
              if frozenset(e) not in opposite]
    return FlagComplex.from_graph(12, cycles + sphere, max_dim=None)


def _compare_topology(compact, explicit):
    assert compact.cell_ids() == explicit.cell_ids()
    for cell in compact.cell_ids():
        assert compact.cell(cell) == explicit.cell(cell)
        assert compact.facets(cell) == explicit.facets(cell)
        assert compact.word(cell) == explicit.word(cell)
    a, b = EditableQF.from_qft(compact), EditableQF.from_qft(explicit)
    for cell in a.cell_ids():
        left, right = a.cell(cell), b.cell(cell)
        assert (left.dimension, left.kind, left.facets, left.base, left.word) == (
            right.dimension, right.kind, right.facets, right.base, right.word)
        assert a.boundary(cell, signed=True) == b.boundary(cell, signed=True)
    assert a.fundamental_group() == b.fundamental_group()
    assert a.cohomology().table(positive_only=False) == b.cohomology().table(positive_only=False)
    identity = QFMap(compact, explicit, np.arange(len(compact)))
    assert identity.validate()
    for degree in range(compact.source_dimension + 1):
        assert identity.chain_images(degree) == tuple(range(compact.count(degree)))
    rich_identity = CellMap(a, b)
    assert rich_identity.homology()['ranks'] == a.homology().betti
    result = rich_identity.cohomology(verify_products=True)
    assert result['products_verified']
    assert compact.storage_statistics()['materialized_dimension_bytes'] == 0
    return a


@pytest.mark.parametrize('space', ['torus', 'wedge', 'nonflag_torus', 'nonflag_wedge'])
@pytest.mark.parametrize('word_index', [False, True])
def test_compact_ring_group_maps_and_serialization(space, word_index, tmp_path):
    flag = not space.startswith('nonflag_')
    k = _torus(flag=flag) if space.endswith('torus') else _wedge(flag=flag)
    if not flag:
        simplices = set(k.simplices())
        vertices = [s[0] for s in simplices if len(s) == 1]
        assert any(t not in simplices and all(e in simplices for e in combinations(t, 2))
                   for t in combinations(sorted(vertices), 3))
    a = k.induced_subcomplex([0])  # collapsing a point is topologically neutral
    compact = k.quotient(a, compact=True, word_index=word_index)
    explicit = k.quotient(a, compact=False, word_index=word_index)
    original = _compare_topology(compact, explicit)
    assert original.homology().betti == (1, 2, 1)
    ring = original.cohomology()
    presentation = original.fundamental_group()[0].simplify()
    if space.endswith('torus'):
        assert ring.cup(1, 0, 1, 1) == ring.cup(1, 1, 1, 0) == (0,)
        assert len(presentation['generators']) == 2
        assert len(presentation['relators']) == 1
        assert len(presentation['relators'][0]) == 4
    else:
        assert all(not v for v in ring.table().values())
        assert len(presentation['generators']) == 2
        assert not presentation['relators']
    compact_file, explicit_file = tmp_path / 'compact.qft', tmp_path / 'explicit.qft'
    compact.save(compact_file)
    explicit.save(explicit_file)
    compact2, explicit2 = QFTree.load(compact_file), QFTree.load(explicit_file)
    assert compact2.has_compact_storage and not explicit2.has_compact_storage
    loaded = _compare_topology(compact2, explicit2)
    assert loaded.fundamental_group() == original.fundamental_group()
    assert loaded.cohomology().table(positive_only=False) == ring.table(positive_only=False)


def test_hollow_sphere_keeps_ring_group_and_identity_map_without_dimension_array(tmp_path):
    k = FlagComplex()
    k.insert((0, 1, 2))
    boundary = k.subcomplex([len(simplex) <= 2 for simplex in k.simplices()])
    compact = k.quotient(boundary)
    explicit = k.quotient(boundary, compact=False)
    assert compact.has_compact_storage and not compact.is_strictly_graded()
    sphere = _compare_topology(compact, explicit)
    assert sphere.homology().betti == (1, 0, 1)
    assert not sphere.fundamental_group()[0].simplify()['generators']
    compact.save(tmp_path / 'hollow.qft')
    loaded = QFTree.load(tmp_path / 'hollow.qft')
    assert loaded.has_compact_storage
    restored = _compare_topology(loaded, explicit)
    assert restored.cohomology().table(positive_only=False) == sphere.cohomology().table(positive_only=False)
