"""Exact closed-star compaction and the source-free frontier pushout.

The hybrid reconstruction below uses ordered facets, never a boundary matrix,
so the native cup-product and fundamental-group consumers check richer data.
"""
from itertools import combinations

import numpy as np
import pytest

from qfcore import FlagComplex, LocalQuotient, QFTree
from qfnext import EditableQF


def _torus(side=4):
    vertex = lambda i, j: (i % side) * side + j % side
    triangles = []
    for i in range(side):
        for j in range(side):
            a, b, c, d = vertex(i, j), vertex(i + 1, j), vertex(i + 1, j + 1), vertex(i, j + 1)
            triangles.extend([(a, b, c), (a, c, d)])
    edges = sorted({tuple(sorted(e)) for t in triangles for e in combinations(t, 2)})
    return FlagComplex.from_graph(side * side, edges, max_dim=None)


def _nonflag_star_pair():
    # A=012 is a full flag path. Outside345 is a clique in global K, but
    # different A vertices witness its three edges, and no A vertex witnesses
    # the whole triangle. The local C contains its boundary and omits345.
    edges = [(0, 1), (1, 2), (3, 4), (4, 5), (3, 5),
             (0, 3), (0, 4), (1, 4), (1, 5), (2, 3), (2, 5)]
    k = FlagComplex.from_graph(6, edges, max_dim=None)
    return k, k.induced_subcomplex([0, 1, 2])


def _join_without_source(hybrid):
    """Independently assemble the exact U union_F D(C,A) cell presentation.

    No original K,A, original mask, homology result, or boundary coefficients
    enter this reconstruction. Canonical support order makes IDs comparable.
    """
    tree, untouched = hybrid.tree, hybrid.untouched
    definitions = {tuple(s): None for s in untouched.simplices()}
    for cell in tree.cell_ids():
        if cell >= tree.n_components:
            definitions[tree.cell(cell).source_vertices] = cell
    result = EditableQF()
    for component in range(tree.n_components):
        result.add_vertex(cell_id=component)
    ids = {}
    for support in sorted(definitions, key=lambda s: (len(s), s)):
        identifier = len(result)
        local_id = definitions[support]
        if len(support) == 1:
            ids[support] = result.add_vertex(cell_id=identifier)
        else:
            if local_id is None:
                facets = [ids[support[:i] + support[i + 1:]] for i in range(len(support))]
            else:
                facets = [f.target if f.is_constant else ids[tree.cell(f.target).source_vertices]
                          for f in tree.facets(local_id)]
            ids[support] = result.add_simplex(len(support) - 1, facets, cell_id=identifier)
    assert result.validate()
    return result


def _assert_editable_equal(actual, expected):
    assert actual.cell_ids() == expected.cell_ids()
    for cell in actual.cell_ids():
        a, b = actual.cell(cell), expected.cell(cell)
        assert (a.dimension, a.kind, a.facets, a.base, a.word) == (b.dimension, b.kind, b.facets, b.base, b.word)
        assert actual.boundary(cell, signed=True) == expected.boundary(cell, signed=True)
    assert actual.homology().betti == expected.homology().betti
    assert actual.fundamental_group() == expected.fundamental_group()
    assert actual.cohomology().table(positive_only=False) == expected.cohomology().table(positive_only=False)


@pytest.mark.parametrize("word_index", [False, True])
def test_exact_flag_closed_star_defaults_to_compact(word_index, tmp_path):
    k = _torus()
    a = k.induced_subcomplex([0])
    local = k.local_quotient(a, word_index=word_index)
    explicit = k.local_quotient(a, word_index=word_index, compact=False)
    assert isinstance(local, LocalQuotient)
    assert local.has_compact_storage and not explicit.has_compact_storage
    assert local.storage_statistics()['certificate_scope'] == 'closed_star_pair'
    assert not local.tree.has_flag_pair_certificate  # not checked by storage selection
    assert local.tree.nbytes() + 4 * len(local.tree) == explicit.tree.nbytes()
    assert local.tree.source_num_simplices == len(k)
    assert local.verify() and explicit.verify()
    for identifier in local.tree.cell_ids():
        assert local.tree.cell_dimension(identifier) == explicit.tree.cell_dimension(identifier)
        assert local.tree.cell(identifier) == explicit.tree.cell(identifier)
        assert local.tree.facets(identifier) == explicit.tree.facets(identifier)
    filename = tmp_path / 'local.qft'
    local.tree.save(filename)
    loaded = QFTree.load(filename)
    assert loaded.has_compact_storage and not loaded.has_flag_pair_certificate
    for identifier in loaded.cell_ids():
        assert loaded.cell(identifier) == local.tree.cell(identifier)
        assert loaded.facets(identifier) == local.tree.facets(identifier)


@pytest.mark.parametrize('word_index', [False, True])
def test_nonflag_closed_star_uses_compact_storage(word_index, tmp_path):
    k, a = _nonflag_star_pair()
    assert k.quotient(a).has_compact_storage
    local = k.local_quotient(a, word_index=word_index)
    explicit = k.local_quotient(a, word_index=word_index, compact=False)
    assert local.has_compact_storage
    assert not explicit.has_compact_storage
    assert not local.tree.has_flag_pair_certificate
    assert local.tree.is_strictly_graded()
    assert local.verify()
    assert explicit.tree.nbytes() - local.tree.nbytes() == 4 * len(local.tree)
    filename = tmp_path / 'nonflag-local.qft'
    local.tree.save(filename)
    loaded = QFTree.load(filename)
    assert loaded.has_compact_storage and not loaded.has_flag_pair_certificate
    for identifier in local.tree.cell_ids():
        assert local.tree.cell(identifier) == explicit.tree.cell(identifier)
        assert local.tree.facets(identifier) == explicit.tree.facets(identifier)
        assert loaded.cell(identifier) == local.tree.cell(identifier)
        assert loaded.facets(identifier) == local.tree.facets(identifier)
    labels = {s: int(lab) for s, lab in zip(k.simplices(), local.labels)}
    assert labels[(3, 4, 5)] == 0
    assert all(labels[e] == 1 for e in [(3, 4), (3, 5), (4, 5)])
    assert k.local_quotient(a, compact=True).has_compact_storage


def test_local_compact_storage_with_faraway_nonflag_component():
    cells = sorted({face for simplex in [(0, 1, 2), (3, 4), (4, 5), (3, 5)]
                    for size in range(1, len(simplex) + 1)
                    for face in combinations(simplex, size)}, key=lambda s: (len(s), s))
    k = FlagComplex([v for cell in cells for v in cell],
                    np.concatenate(([0], np.cumsum([len(cell) for cell in cells]))))
    a = k.induced_subcomplex([0])
    assert k.to_qf_tree().has_compact_storage
    local = k.local_quotient(a, compact=True)
    assert local.has_compact_storage and not local.tree.has_flag_pair_certificate
    assert local.verify()
    hybrid = local.compact()
    full = EditableQF.from_qft(k.quotient(a, compact=False))
    _assert_editable_equal(_join_without_source(hybrid), full)


def test_source_free_hybrid_preserves_nontrivial_ring_and_group_without_decoded_dims(tmp_path):
    k = _torus()
    a = k.induced_subcomplex([0])
    local = k.local_quotient(a, compact=True)
    expected = EditableQF.from_qft(k.quotient(a, compact=True))
    hybrid = local.compact()
    del local, k, a
    assert hybrid.tree.has_compact_storage
    assert hybrid.storage_units() > 0
    assert hybrid.betti_numbers() == [1, 2, 1]
    assert hybrid.tree.storage_statistics()['materialized_dimension_bytes'] == 0
    joined = _join_without_source(hybrid)
    _assert_editable_equal(joined, expected)
    ring = joined.cohomology()
    assert ring.cup(1, 0, 1, 1) == (0,)
    assert ring.cup(1, 1, 1, 0) == (0,)
    presentation = joined.fundamental_group()[0].simplify()
    assert len(presentation['generators']) == 2 and len(presentation['relators']) == 1
    word = presentation['relators'][0]
    assert len(word) == 4
    assert all(sum(1 if x == g else -1 if x == -g else 0 for x in word) == 0
               for g in presentation['generators'])
    filename = tmp_path / 'joined.qfe'
    joined.save(filename)
    _assert_editable_equal(EditableQF.load(filename), expected)
    assert hybrid.tree.storage_statistics()['materialized_dimension_bytes'] == 0


@pytest.mark.parametrize('selection', ['empty', 'all', 'nonflag_boundary'])
def test_local_edge_cases_and_source_free_betti(selection):
    k = FlagComplex.from_graph(3, list(combinations(range(3), 2)), max_dim=None)
    a = (k.induced_subcomplex([]) if selection == 'empty' else
         k.induced_subcomplex(range(3)) if selection == 'all' else
         k.subcomplex([len(s) <= 2 for s in k.simplices()]))
    local = k.local_quotient(a)
    assert local.has_compact_storage
    assert local.verify()
    assert k.local_quotient(a, compact=True).has_compact_storage
    if selection == 'nonflag_boundary':
        assert not local.tree.is_strictly_graded()
        explicit = k.local_quotient(a, compact=False)
        for identifier in local.tree.cell_ids():
            assert local.tree.cell(identifier) == explicit.tree.cell(identifier)
            assert local.tree.facets(identifier) == explicit.tree.facets(identifier)
    for relative in (False, True):
        assert local.compact().betti_numbers(quotient=not relative) == k.quotient(a).betti_numbers(relative=relative)
    assert local.tree.storage_statistics()['materialized_dimension_bytes'] == 0


@pytest.mark.parametrize('invalid', [0, 1, 'auto', [], np.bool_(True)])
def test_local_compact_option_rejects_non_boolean_arguments(invalid):
    k = _torus()
    a = k.induced_subcomplex([0])
    with pytest.raises(TypeError, match='compact'):
        k.local_quotient(a, compact=invalid)
    with pytest.raises(TypeError, match='compact'):
        LocalQuotient(k, a, compact=invalid)
