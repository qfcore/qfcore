"""Native strict-QF compression preserves the complete attaching presentation."""
from itertools import combinations
import gc
import random
import struct
import warnings

import numpy as np
import pytest

from qfcore import FlagComplex, LocalQuotient, QFMap, QFTree, _native
from qfcore.homology import signed_boundary
from qfnext import EditableQF


def _triangle_paths(count=48):
    k = FlagComplex.from_graph(3 * count, [(3 * i + a, 3 * i + b)
        for i in range(count) for a, b in combinations(range(3), 2)], max_dim=None)
    a = k.flag_subcomplex([(3 * i + a, 3 * i + a + 1)
                          for i in range(count) for a in range(2)])
    return k, a


def _missing_edge(n=9):
    edges = list(combinations(range(n), 2))
    k = FlagComplex.from_graph(n, edges, max_dim=None)
    return k, k.flag_subcomplex([e for e in edges if e != (0, 1)])


def _grid(side=8):
    edges = []
    for i in range(side):
        for j in range(side):
            v = i * side + j
            if i + 1 < side:
                edges.append((v, v + side))
            if j + 1 < side:
                edges.append((v, v + 1))
            if i + 1 < side and j + 1 < side:
                edges.append((v, v + side + 1))
    k = FlagComplex.from_graph(side * side, edges, max_dim=None)
    return k, k.induced_subcomplex([i * side + j for i in range(2, side - 2)
                                  for j in range(2, side - 2)])


def _same_records(actual, expected, *, algebra=True):
    assert actual.cell_ids() == expected.cell_ids()
    assert actual.n_components == expected.n_components
    assert actual.source_dimension == expected.source_dimension
    assert actual.source_num_simplices == expected.source_num_simplices
    assert actual.dimension() == expected.dimension()
    assert actual.validate() and expected.validate()
    assert actual.is_strictly_graded() == expected.is_strictly_graded()
    assert actual.is_regular() == expected.is_regular()
    for identifier in actual.cell_ids():
        assert actual.cell(identifier) == expected.cell(identifier)
        assert actual.facets(identifier) == expected.facets(identifier)
        assert actual.word(identifier) == expected.word(identifier)
        assert actual.closure([identifier]) == expected.closure([identifier])
        assert actual.cofaces(identifier) == expected.cofaces(identifier)
        for i in range(len(actual.facets(identifier))):
            assert actual.face(identifier, [i]) == expected.face(identifier, [i])
        assert signed_boundary(actual, identifier) == signed_boundary(expected, identifier)
        assert signed_boundary(actual, identifier, relative=True) == signed_boundary(expected, identifier, relative=True)
    for left, right in zip(actual.vertex_map(), expected.vertex_map()):
        np.testing.assert_array_equal(left, right)
    for name in ('facet_targets', 'facet_offsets', 'source_ids', 'source_vertices', 'source_offsets'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    if algebra:
        for relative in (False, True):
            assert actual.betti_numbers(relative=relative) == expected.betti_numbers(relative=relative)
            for d in range(actual.source_dimension + 2):
                left = actual.boundary_matrix(d, relative=relative)
                right = expected.boundary_matrix(d, relative=relative)
                assert left.shape == right.shape
                np.testing.assert_array_equal(left.indices, right.indices)
                np.testing.assert_array_equal(left.indptr, right.indptr)


@pytest.mark.parametrize('factory', [_triangle_paths, _missing_edge])
@pytest.mark.parametrize('compact', [False, True])
@pytest.mark.parametrize('word_index', [False, True])
def test_profitable_compression_preserves_full_records_and_native_payload(factory, compact, word_index):
    k, a = factory()
    plain = k.quotient(a, compact=compact, word_index=word_index, additional_compression=False)
    compressed = k.quotient(a, compact=compact, word_index=word_index, additional_compression=True)
    assert compressed.has_additional_compression
    assert not plain.has_additional_compression
    assert compressed.has_compact_storage == plain.has_compact_storage == compact
    before = compressed.storage_statistics()
    assert before['additional_compression']
    assert before['omitted_facet_targets'] > 0
    assert before['facet_target_bytes'] < before['uncompressed_facet_target_bytes']
    assert before['facet_compression_metadata_bytes'] > 0
    assert before['saved_facet_payload_bytes'] == (
        before['uncompressed_facet_target_bytes'] - before['facet_target_bytes']
        - before['facet_compression_metadata_bytes'])
    assert plain.nbytes() - compressed.nbytes() == before['saved_facet_payload_bytes'] > 0
    assert before['materialized_facet_target_bytes'] == 0
    assert compressed.has_source_archive == plain.has_source_archive is False
    _same_records(compressed, plain)
    after = compressed.storage_statistics()
    assert after['materialized_facet_target_bytes'] == before['uncompressed_facet_target_bytes']
    assert compressed.nbytes() == before['native_payload_bytes']
    assert after['materialized_dimension_bytes'] == 0
    identity = QFMap(compressed, plain, np.arange(len(compressed)))
    assert identity.validate()
    for d in range(compressed.source_dimension + 1):
        assert identity.chain_images(d) == tuple(range(compressed.count(d)))


def test_compression_is_opt_in_and_does_not_certify_the_default(monkeypatch):
    k, a = _triangle_paths()
    def forbidden(*args):
        raise AssertionError('default construction called optional flag certification')
    monkeypatch.setattr(_native, 'qft_subcomplex_is_flag', forbidden)
    assert not k.quotient(a).has_additional_compression
    assert not k.quotient(a, additional_compression=False).has_additional_compression
    assert not k.to_qf_tree().has_additional_compression
    assert not k.local_quotient(a).tree.has_additional_compression


@pytest.mark.parametrize('keep_source', [False, True])
@pytest.mark.parametrize('compact', [False, True])
def test_additionally_compressed_save_load_archive_and_index_clones(tmp_path, keep_source, compact):
    k, a = _missing_edge()
    compressed = k.quotient(a, compact=compact, keep_source=keep_source,
                            additional_compression=True, word_index=False)
    plain = k.quotient(a, compact=compact, keep_source=keep_source,
                      additional_compression=False, word_index=False)
    path = tmp_path / 'compressed.qft'
    plain_path = tmp_path / 'plain.qft'
    compressed.save(path)
    plain.save(plain_path)
    assert path.stat().st_size < plain_path.stat().st_size
    assert int.from_bytes(path.read_bytes()[8:12], 'little') == 4
    for indexed in (False, True):
        restored = QFTree.load(path, word_index=indexed)
        assert restored.has_additional_compression
        assert restored.has_compact_storage == compact
        assert restored.has_word_index == indexed
        assert restored.has_source_archive == keep_source
        _same_records(restored, plain)
        clone = compressed.with_word_index(indexed)
        assert clone.has_additional_compression
        _same_records(clone, plain, algebra=False)
        if keep_source:
            original, collapsed = restored.source_pair()
            assert list(original.simplices()) == list(k.simplices())
            np.testing.assert_array_equal(collapsed.mask, a.mask)
    for dimensions_omitted in (False, True):
        converted = compressed.with_compact_storage(dimensions_omitted)
        assert converted.has_compact_storage == dimensions_omitted
        assert converted.has_additional_compression
        _same_records(converted, plain, algebra=False)


def test_traversal_does_not_materialize_full_targets_and_export_is_owned():
    k, a = _missing_edge()
    q = k.quotient(a, additional_compression=True, word_index=False)
    before = q.storage_statistics()
    for cell in q.cell_ids():
        q.cell(cell)
        q.facets(cell)
        q.word(cell)
        q.closure([cell])
        q.cofaces(cell)
    q.vertex_map()
    q.betti_numbers()
    assert q.storage_statistics()['materialized_facet_target_bytes'] == 0
    assert q.nbytes() == before['native_payload_bytes']
    target_view = q.facet_targets
    offset_view = q.facet_offsets
    expected = target_view.copy()
    assert target_view.nbytes == before['uncompressed_facet_target_bytes']
    assert not target_view.flags.writeable and not offset_view.flags.writeable
    del q, k, a
    gc.collect()
    np.testing.assert_array_equal(target_view, expected)
    with pytest.raises(ValueError):
        target_view.flags.writeable = True


@pytest.mark.parametrize('nonflag_ambient', [False, True])
def test_nonflag_A_warns_and_falls_back_even_for_strict_quotient(nonflag_ambient):
    k = FlagComplex.from_graph(3, list(combinations(range(3), 2)), max_dim=1 if nonflag_ambient else None)
    a = k.subcomplex([len(s) <= 2 for s in k.simplices()])
    with pytest.warns(UserWarning, match='additional_compression reset to False'):
        actual = k.quotient(a, additional_compression=True)
    assert not actual.has_additional_compression
    assert actual.has_compact_storage
    assert actual.is_strictly_graded() == nonflag_ambient
    _same_records(actual, k.quotient(a, additional_compression=False))
    with pytest.warns(UserWarning, match='additional_compression reset to False'):
        local = k.local_quotient(a, additional_compression=True)
    assert not local.tree.has_additional_compression
    assert local.verify()


def test_tiny_eligible_or_empty_case_falls_back_without_warning():
    k, a = _triangle_paths(1)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        q = k.quotient(a, additional_compression=True)
        ordinary = k.to_qf_tree(additional_compression=True)
        empty = FlagComplex.from_graph(0, [], max_dim=None).to_qf_tree(additional_compression=True)
    assert not seen
    assert not q.has_additional_compression
    assert not ordinary.has_additional_compression
    assert not empty.has_additional_compression
    _same_records(q, k.quotient(a))


def test_nonflag_K_with_flag_A_is_eligible_for_profitable_compression():
    # Many disjoint nonflag 2-skeleta. Include only a flag path per tetrahedron
    # so A remains flag under the cap.
    edges = [(4 * block + i, 4 * block + j) for block in range(32)
             for i, j in combinations(range(4), 2)]
    k = FlagComplex.from_graph(128, edges, max_dim=2)
    a = k.flag_subcomplex([(4 * b, 4 * b + 1) for b in range(32)]
                         + [(4 * b + 1, 4 * b + 2) for b in range(32)])
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        actual = k.quotient(a, additional_compression=True)
    assert not seen
    assert actual.has_additional_compression and actual.is_strictly_graded()
    _same_records(actual, k.quotient(a))


def test_collapse_consumes_compressed_targets_and_returns_correct_nongraded_maps():
    k, a = _triangle_paths()
    compressed = k.quotient(a, additional_compression=True)
    plain = k.quotient(a)
    selections = [[], list(compressed.cell_ids(1))]
    for selection in selections:
        actual, morphism = compressed.collapse(selection, close=True, return_map=True)
        expected, reference = plain.collapse(selection, close=True, return_map=True)
        _same_records(actual, expected)
        np.testing.assert_array_equal(morphism.image, reference.image)
        assert morphism.validate() and reference.validate()
        if selection:
            assert not actual.is_strictly_graded()
            assert not actual.has_additional_compression
        for d in range(3):
            assert morphism.chain_images(d) == reference.chain_images(d)


def test_editable_import_keeps_signed_occurrences_ring_and_fundamental_group():
    side = 6
    vertex = lambda i, j: (i % side) * side + j % side
    triangles = []
    for i in range(side):
        for j in range(side):
            x, y, z, w = vertex(i, j), vertex(i + 1, j), vertex(i + 1, j + 1), vertex(i, j + 1)
            triangles.extend([(x, y, z), (x, z, w)])
    edges = sorted({tuple(sorted(e)) for t in triangles for e in combinations(t, 2)})
    k = FlagComplex.from_graph(side * side, edges, max_dim=None)
    # A is a flag tree with many collapsed edges, contractible in the torus.
    a = k.flag_subcomplex([(row * side + i, row * side + i + 1)
                          for row in range(side) for i in range(side - 1)] +
                         [(i * side, (i + 1) * side) for i in range(side - 1)])
    compressed, plain = k.quotient(a, additional_compression=True), k.quotient(a)
    assert compressed.has_additional_compression
    actual, expected = EditableQF.from_qft(compressed), EditableQF.from_qft(plain)
    assert actual.validate() and expected.validate()
    for cell in actual.cell_ids():
        left, right = actual.cell(cell), expected.cell(cell)
        assert (left.dimension, left.kind, left.facets, left.base, left.word) == (
            right.dimension, right.kind, right.facets, right.base, right.word)
        assert actual.boundary(cell, signed=True) == expected.boundary(cell, signed=True)
    assert actual.homology().betti == expected.homology().betti == (1, 2, 1)
    assert actual.fundamental_group() == expected.fundamental_group()
    ring = actual.cohomology()
    assert ring.table(positive_only=False) == expected.cohomology().table(positive_only=False)
    assert ring.cup(1, 0, 1, 1) == (0,)


def test_local_and_source_free_hybrid_preserve_compressed_records():
    k, a = _triangle_paths()
    local = k.local_quotient(a, additional_compression=True)
    plain = k.local_quotient(a, additional_compression=False)
    direct = LocalQuotient(k, a, additional_compression=True)
    assert local.tree.has_additional_compression and direct.tree.has_additional_compression
    assert local.verify() and direct.verify()
    _same_records(local.tree, plain.tree)
    _same_records(direct.tree, plain.tree, algebra=False)
    hybrid, reference = local.compact(), plain.compact()
    assert hybrid.tree.has_additional_compression
    _same_records(hybrid.tree, reference.tree)
    for quotient in (False, True):
        assert hybrid.betti_numbers(quotient=quotient) == reference.betti_numbers(quotient=quotient)


def test_random_flag_pairs_and_sparse_collapse_keep_exact_faces():
    rng = random.Random(112026)
    for trial in range(25):
        n = 4 + trial % 5
        edges = [e for e in combinations(range(n), 2) if rng.random() < .8]
        k = FlagComplex.from_graph(n, edges, max_dim=None)
        a = k.flag_subcomplex([e for e in edges if rng.random() < .8])
        actual = k.quotient(a, additional_compression=True)
        _same_records(actual, k.quotient(a), algebra=False)
    k, a = _grid()
    _same_records(k.quotient(a, additional_compression=True), k.quotient(a))


@pytest.mark.parametrize('invalid', [None, 0, 1, 'auto', [], np.bool_(True)])
def test_additional_compression_requires_a_python_boolean(invalid):
    k, a = _triangle_paths(1)
    for construct in (
        lambda: k.quotient(a, additional_compression=invalid),
        lambda: k.to_qf_tree(additional_compression=invalid),
        lambda: k.local_quotient(a, additional_compression=invalid),
        lambda: LocalQuotient(k, a, additional_compression=invalid),
    ):
        with pytest.raises(TypeError, match='additional_compression'):
            construct()


def _checksum(data):
    result = 14695981039346656037
    for byte in data[:-8]:
        result = ((result ^ byte) * 1099511628211) & ((1 << 64) - 1)
    struct.pack_into('<Q', data, len(data) - 8, result)


@pytest.mark.parametrize('damage', ['unknown_flags', 'missing_compression_flag',
                                  'invalid_rank', 'padding', 'bit_prefix',
                                  'omission_prefix', 'invalid_target', 'nongenuine_witness'])
def test_schema4_compression_corruption_rejected_with_valid_checksum(tmp_path, damage):
    # 147 cells cross two checkpoints; 49 arity3 patterns occupy147bits, so
    # this case also has nonempty high-bit padding in its last metadata byte.
    k, a = _triangle_paths(49)
    q = k.quotient(a, additional_compression=True, word_index=False)
    path = tmp_path / 'encoded.qft'
    q.save(path)
    data = bytearray(path.read_bytes())
    assert int.from_bytes(data[8:12], 'little') == 4
    positions = {}
    cursor = 32
    for name, width in (('dims', 4), ('source_ids', 8), ('supports', 4),
                        ('support_offsets', 8), ('facets', 4), ('facet_offsets', 8),
                        ('component_vertices', 4), ('component_offsets', 8),
                        ('patterns', 1), ('checkpoints', 8)):
        count = struct.unpack_from('<Q', data, cursor)[0]
        positions[name] = cursor + 8, count
        cursor += 8 + width * count
    flags = struct.unpack_from('<I', data, 12)[0]
    if damage == 'unknown_flags':
        struct.pack_into('<I', data, 12, flags | 32)
    elif damage == 'missing_compression_flag':
        struct.pack_into('<I', data, 12, flags & ~16)
    elif damage == 'invalid_rank':
        data[positions['patterns'][0]] |= 7  # unused arity3 rank7
    elif damage == 'padding':
        start, count = positions['patterns']
        data[start + count - 1] |= 128
    elif damage in ('bit_prefix', 'omission_prefix'):
        start = positions['checkpoints'][0] + (8 if damage == 'omission_prefix' else 0)
        value = struct.unpack_from('<Q', data, start)[0]
        struct.pack_into('<Q', data, start, value + 1)
    elif damage == 'invalid_target':
        struct.pack_into('<I', data, positions['facets'][0], len(q) + 100)
    else:
        # 49 loops contribute98 retained endpoint targets, then the first
        # triangle's retained facet must be its loop. Zero is an existing
        # component ID but cannot serve as that genuine witness.
        struct.pack_into('<I', data, positions['facets'][0] + 98 * 4, 0)
    _checksum(data)
    path.write_bytes(data)
    with pytest.raises(ValueError):
        QFTree.load(path)
