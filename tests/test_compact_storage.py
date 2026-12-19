"""Compact storage preserves general quotient topology and source provenance.

The independent checks below enumerate flagness from the actual simplices,
compare with the explicit representation, and reduce integer incidence matrices
over several primes. No optional algebra or scientific package is required.
"""
from itertools import combinations
import base64
import hashlib
import json
from pathlib import Path
import random
import struct

import numpy as np
import pytest

from qfcore import FlagComplex, QFMap, QFTree
from qfcore.homology import signed_boundary
from qfnext import EditableQF


DATA = Path(__file__).with_name("data")


def _triangle():
    return FlagComplex.from_graph(3, [(0, 1), (0, 2), (1, 2)], max_dim=None)


def _octahedron():
    edges = [(a, b) for a, b in combinations(range(6), 2)
             if {a, b} not in ({0, 1}, {2, 3}, {4, 5})]
    return FlagComplex.from_graph(6, edges, max_dim=None)


def _actual_flag(simplices):
    """Exhaustive definition on the small complexes used here, no native flags."""
    cells = set(simplices)
    vertices = sorted(s[0] for s in cells if len(s) == 1)
    edges = {s for s in cells if len(s) == 2}
    return all(s in cells
               for size in range(3, len(vertices) + 1)
               for s in combinations(vertices, size)
               if all(edge in edges for edge in combinations(s, 2)))


def _rank_mod_p(matrix, p):
    a = np.array(matrix, dtype=np.int64, copy=True) % p
    row = 0
    for col in range(a.shape[1]):
        pivot = next((i for i in range(row, a.shape[0]) if a[i, col]), None)
        if pivot is None:
            continue
        a[[row, pivot]] = a[[pivot, row]]
        a[row] = a[row] * pow(int(a[row, col]), -1, p) % p
        for i in range(a.shape[0]):
            if i != row:
                a[i] = (a[i] - a[i, col] * a[row]) % p
        row += 1
        if row == a.shape[0]:
            break
    return row


def _signed_matrices(q):
    result = [np.zeros((0, q.count(0)), dtype=np.int64)]
    for degree in range(1, q.source_dimension + 1):
        rows = {cell: i for i, cell in enumerate(q.cell_ids(degree - 1))}
        matrix = np.zeros((len(rows), q.count(degree)), dtype=np.int64)
        for j, cell in enumerate(q.cell_ids(degree)):
            for target, coefficient in signed_boundary(q, cell).items():
                matrix[rows[target], j] = coefficient
        result.append(matrix)
    return result


def _prime_betti(q, matrices, prime):
    ranks = [_rank_mod_p(m, prime) for m in matrices] + [0]
    return [q.count(d) - ranks[d] - ranks[d + 1]
            for d in range(q.source_dimension + 1)]


def _assert_same_tree(actual, expected):
    """Ordered incidences, provenance and face operations, not just Betti counts."""
    assert len(actual) == len(expected)
    assert actual.n_components == expected.n_components
    assert actual.dimension() == expected.dimension()
    assert actual.source_dimension == expected.source_dimension
    assert actual.source_num_simplices == expected.source_num_simplices
    assert actual.is_strictly_graded() == expected.is_strictly_graded()
    assert actual.is_regular() == expected.is_regular()
    assert actual.validate() and expected.validate()
    for attribute in ("dims", "source_ids", "source_vertices", "source_offsets",
                      "facet_targets", "facet_offsets"):
        np.testing.assert_array_equal(getattr(actual, attribute), getattr(expected, attribute))
    for left, right in zip(actual.vertex_map(), expected.vertex_map()):
        np.testing.assert_array_equal(left, right)
    for cell in actual.cell_ids():
        assert actual.cell(cell) == expected.cell(cell)
        assert actual.facets(cell) == expected.facets(cell)
        assert actual.word(cell) == expected.word(cell)
        assert actual.closure([cell]) == expected.closure([cell])
        assert actual.cofaces(cell) == expected.cofaces(cell)
        for codim in range(actual.source_dimension + 2):
            assert actual.cofaces(cell, codim) == expected.cofaces(cell, codim)
        for local_index in range(len(actual.facets(cell))):
            assert actual.face(cell, [local_index]) == expected.face(cell, [local_index])
        if actual.has_word_index and expected.has_word_index:
            assert actual.lookup_word(actual.word(cell)) == expected.lookup_word(expected.word(cell))
        assert signed_boundary(actual, cell) == signed_boundary(expected, cell)
        assert signed_boundary(actual, cell, relative=True) == signed_boundary(expected, cell, relative=True)
    for relative in (False, True):
        assert actual.betti_numbers(relative=relative) == expected.betti_numbers(relative=relative)
        for degree in range(actual.source_dimension + 2):
            left = actual.boundary_matrix(degree, relative=relative)
            right = expected.boundary_matrix(degree, relative=relative)
            assert left.shape == right.shape
            np.testing.assert_array_equal(left.indices, right.indices)
            np.testing.assert_array_equal(left.indptr, right.indptr)
    left, right = _signed_matrices(actual), _signed_matrices(expected)
    for degree, (a, b) in enumerate(zip(left, right)):
        np.testing.assert_array_equal(a, b)
        if degree:
            assert not np.any(left[degree - 1] @ a), "integer boundary must square to zero"
    for prime in (2, 3, 5):
        assert _prime_betti(actual, left, prime) == _prime_betti(expected, right, prime)
    assert _prime_betti(actual, left, 2) == actual.betti_numbers()


@pytest.mark.parametrize("case", ["nonfull_path", "disconnected", "equator", "empty", "all"])
@pytest.mark.parametrize("word_index", [False, True])
def test_flag_pairs_default_to_compact_and_preserve_topology(case, word_index):
    if case == "equator":
        k = _octahedron()
        a = k.induced_subcomplex([0, 1, 2, 3])
    else:
        k = _triangle()
        a = {"nonfull_path": lambda: k.flag_subcomplex([(0, 1), (1, 2)]),
             "disconnected": lambda: k.induced_subcomplex([0]),
             "empty": lambda: k.induced_subcomplex([]),
             "all": lambda: k.induced_subcomplex(range(3))}[case]()
        if case == "disconnected":
            k = FlagComplex.from_graph(4, list(combinations(range(4), 2)), max_dim=None)
            a = k.flag_subcomplex([(0, 1), (2, 3)])
    compact = k.quotient(a, word_index=word_index, keep_source=True)
    explicit = k.quotient(a, compact=False, word_index=word_index, keep_source=True)
    assert compact.has_compact_storage
    assert not explicit.has_compact_storage
    _assert_same_tree(compact, explicit)
    assert explicit.memory_breakdown()["topology_payload_bytes"] - compact.memory_breakdown()["topology_payload_bytes"] == 4 * len(compact)
    assert explicit.nbytes() - compact.nbytes() == 4 * len(compact)
    if case == "equator":
        for p in (2, 3, 5):
            assert _prime_betti(compact, _signed_matrices(compact), p) == [1, 0, 2]
    original_k, original_a = compact.source_pair()
    assert list(original_k.simplices()) == list(k.simplices())
    np.testing.assert_array_equal(original_a.mask, a.mask)


def test_nonfull_flag_collapse_preserves_repeated_occurrences():
    k = _triangle()
    a = k.flag_subcomplex([(0, 1), (1, 2)])
    q = k.quotient(a)
    triangle = q.find_by_source([0, 1, 2])
    loop = q.find_by_source([0, 2])
    assert q.has_compact_storage and q.is_strictly_graded() and not q.is_regular()
    facets = q.facets(triangle)
    assert [f.local_index for f in facets] == [0, 1, 2]
    assert [f.target for f in facets] == [0, loop, 0]
    assert [f.orientation for f in facets] == [1, -1, 1]
    assert [f.is_constant for f in facets] == [True, False, True]
    assert [f.target for f in q.facets(loop)] == [0, 0]
    assert signed_boundary(q, loop) == {}
    assert signed_boundary(q, triangle) == {loop: -1}
    assert q.cell(triangle).dimension == 2


@pytest.mark.parametrize("dimension", [2, 3, 4])
@pytest.mark.parametrize("word_index", [False, True])
def test_hollow_cells_use_slot_arity_across_dimension_skips(dimension, word_index):
    k = FlagComplex.from_graph(dimension + 1, list(combinations(range(dimension + 1), 2)), max_dim=None)
    a = k.subcomplex([len(s) <= dimension for s in k.simplices()])
    assert not _actual_flag(s for s, chosen in zip(k.simplices(), a.mask) if chosen)
    q = k.quotient(a, word_index=word_index)
    explicit = k.quotient(a, compact=False, word_index=word_index)
    assert q.has_compact_storage and not q.has_flag_pair_certificate
    assert not q.is_strictly_graded()
    assert q.betti_numbers() == [1] + [0] * (dimension - 1) + [1]
    top = q.find_by_source(range(dimension + 1))
    assert q.cell_dimension(top) == dimension
    assert [f.target for f in q.facets(top)] == [0] * (dimension + 1)
    assert q.face(top, [0] * dimension) == 0
    assert q.word(top) == (0,) * (dimension + 1)
    assert q.storage_statistics()["materialized_dimension_bytes"] == 0
    assert explicit.nbytes() - q.nbytes() == 4 * len(q)
    _assert_same_tree(q, explicit)
    _assert_same_tree(k.quotient(a, compact=True), explicit)
    _assert_same_tree(explicit.with_compact_storage(), q)


def test_nonflag_ambient_defaults_to_compact_without_false_certificate():
    # Its graph has a 4-clique but the tetrahedron was discarded by max_dim=2.
    k = FlagComplex.from_graph(4, list(combinations(range(4), 2)), max_dim=2)
    assert not _actual_flag(k.simplices())
    for a in (None, k.induced_subcomplex([]), k.induced_subcomplex(range(4))):
        compact = k.quotient(a)
        assert compact.has_compact_storage and not compact.has_flag_pair_certificate
        _assert_same_tree(compact, k.quotient(a, compact=False))
        _assert_same_tree(k.quotient(a, compact=True), compact)
    assert k.to_qf_tree().has_compact_storage


@pytest.mark.parametrize("n", [0, 1, 4])
def test_zero_dimensional_and_empty_flag_pairs(n):
    k = FlagComplex.from_graph(n, [], max_dim=None)
    for a in (None, k.induced_subcomplex([]), k.induced_subcomplex(range(n))):
        q, explicit = k.quotient(a), k.quotient(a, compact=False)
        assert q.has_compact_storage
        _assert_same_tree(q, explicit)
    assert k.to_qf_tree().has_compact_storage
    assert not k.to_qf_tree(compact=False).has_compact_storage


def test_all_pairs_default_to_compact_across_exhaustive_flag_classification():
    rng = random.Random(120026)
    saw = set()
    for trial in range(42):
        n = 4 + trial % 3
        edges = [e for e in combinations(range(n), 2) if rng.random() < .7]
        k = FlagComplex.from_graph(n, edges, max_dim=None if trial % 2 else 2)
        cells = list(k.simplices())
        # A generated by arbitrary chosen simplices, retaining their closure.
        generators = [set(s) for s in cells if rng.random() < .2]
        mask = [any(set(s) <= g for g in generators) for s in cells]
        a = k.subcomplex(mask)
        flag_pair = _actual_flag(cells) and _actual_flag(s for s, chosen in zip(cells, mask) if chosen)
        actual = k.quotient(a, word_index=False)
        assert actual.has_compact_storage and not actual.has_flag_pair_certificate
        saw.add(flag_pair)
        _assert_same_tree(actual, k.quotient(a, compact=False, word_index=False))
    assert saw == {False, True}


@pytest.mark.parametrize("case", ["flag", "nonflag_ambient", "nonflag_subcomplex"])
def test_compact_roundtrip_and_source_archive(tmp_path, case):
    if case == "flag":
        k = _octahedron()
        a = k.induced_subcomplex([0, 1, 2, 3])
    elif case == "nonflag_ambient":
        k = FlagComplex.from_graph(4, list(combinations(range(4), 2)), max_dim=2)
        a = k.induced_subcomplex([0])
    else:
        k = _triangle()
        a = k.subcomplex([len(s) <= 2 for s in k.simplices()])
    for keep_source in (False, True):
        q = k.quotient(a, keep_source=keep_source)
        filename = tmp_path / f"sphere-{keep_source}.qft"
        q.save(filename)
        explicit_file = tmp_path / f"explicit-{keep_source}.qft"
        q.with_compact_storage(False).save(explicit_file)
        assert explicit_file.stat().st_size - filename.stat().st_size == 4 * len(q)
        assert int.from_bytes(filename.read_bytes()[8:12], "little") == 3
        assert struct.unpack_from("<I", filename.read_bytes(), 12)[0] & 12 == 4
        for word_index in (None, False, True):
            loaded = QFTree.load(filename, word_index=word_index)
            assert loaded.has_compact_storage
            assert not loaded.has_flag_pair_certificate
            assert loaded.has_source_archive == keep_source
            assert loaded.has_word_index == (True if word_index is None else word_index)
            _assert_same_tree(loaded, q)
            if keep_source:
                source, sub = loaded.source_pair()
                assert list(source.simplices()) == list(k.simplices())
                np.testing.assert_array_equal(sub.mask, a.mask)
            else:
                with pytest.raises(RuntimeError, match="source archive"):
                    loaded.source_pair()


def test_real_version_1_fixture_loads_explicit_and_preserves_archive(tmp_path):
    filename = DATA / "v1_flag_nonfull_archived.qft"
    meta = json.loads(filename.with_suffix(".json").read_text())
    assert hashlib.sha256(filename.read_bytes()).hexdigest() == meta["sha256"]
    assert meta["producer_version"] == "1.1.0"
    assert int.from_bytes(filename.read_bytes()[8:12], "little") == 1
    old = QFTree.load(filename)
    assert not old.has_compact_storage
    assert old.betti_numbers() == meta["expected_betti"]
    k, a = old.source_pair()
    _assert_same_tree(old, k.quotient(a, compact=False, keep_source=True))
    saved = tmp_path / "resaved-v1.qft"
    old.save(saved)
    _assert_same_tree(QFTree.load(saved), old)


# Produced by the released 1.2.0 extension before general compact storage.
# Both include the source archive; the second collapses the triangle boundary.
_LEGACY_V2 = {
    "flag_compact": (
        "UUZUUkVFMDQCAAAADwAAAAcAAAAAAAAAAgAAAAEAAAAAAAAAAAAAAAMAAAAAAAAA//////////8E"
        "AAAAAAAAAAYAAAAAAAAABQAAAAAAAAAAAAAAAgAAAAAAAAABAAAAAgAAAAQAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAIAAAAAAAAABQAAAAAAAAAFAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAABAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAFAAAAAAAAAAMAAAAAAAAAAAAAAAEAAAACAAAA"
        "AgAAAAAAAAAAAAAAAAAAAAMAAAAAAAAADAAAAAAAAAAAAAAAAQAAAAIAAAAAAAAAAQAAAAAAAAAC"
        "AAAAAQAAAAIAAAAAAAAAAQAAAAIAAAAIAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAACAAAAAAAAAAMA"
        "AAAAAAAABQAAAAAAAAAHAAAAAAAAAAkAAAAAAAAADAAAAAAAAAAHAAAAAAAAAAEBAQEAAQAk0JaD"
        "5clK6Q=="
    ),
    "nonflag_explicit": (
        "UUZUUkVFMDQCAAAAAwAAAAcAAAAAAAAAAgAAAAEAAAACAAAAAAAAAAAAAAACAAAAAgAAAAAAAAD/"
        "/////////wYAAAAAAAAAAwAAAAAAAAAAAAAAAQAAAAIAAAADAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAADAAAAAAAAAAMAAAAAAAAAAAAAAAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAwAA"
        "AAAAAAADAAAAAAAAAAAAAAABAAAAAgAAAAIAAAAAAAAAAAAAAAAAAAADAAAAAAAAAAwAAAAAAAAA"
        "AAAAAAEAAAACAAAAAAAAAAEAAAAAAAAAAgAAAAEAAAACAAAAAAAAAAEAAAACAAAACAAAAAAAAAAA"
        "AAAAAAAAAAEAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAUAAAAAAAAABwAAAAAAAAAJAAAAAAAAAAwA"
        "AAAAAAAABwAAAAAAAAABAQEBAQEAjU9kV08++JI="
    ),
}


@pytest.mark.parametrize("name", _LEGACY_V2)
def test_legacy_schema2_compact_certificate_and_explicit_nonflag_load(name, tmp_path):
    filename = tmp_path / f"{name}.qft"
    filename.write_bytes(base64.b64decode(_LEGACY_V2[name]))
    old = QFTree.load(filename)
    certified = name == "flag_compact"
    assert old.has_compact_storage == certified
    assert old.has_flag_pair_certificate == certified
    source, sub = old.source_pair()
    _assert_same_tree(old, source.quotient(sub, compact=False, keep_source=True))
    compact = old.with_compact_storage()
    assert compact.has_compact_storage and compact.has_flag_pair_certificate == certified
    _assert_same_tree(compact, old)
    for tree in (old, compact, compact.with_compact_storage(False)):
        saved = tree.save(tmp_path / "resaved.qft")
        assert struct.unpack_from("<I", saved.read_bytes(), 8)[0] == 3
        loaded = QFTree.load(saved)
        assert loaded.has_compact_storage == tree.has_compact_storage
        assert loaded.has_flag_pair_certificate == certified
        _assert_same_tree(loaded, tree)
    if certified:
        assert old.collapse([]).has_flag_pair_certificate
        collapsed = old.collapse(old.cell_ids(1), close=True)
        assert collapsed.has_compact_storage and not collapsed.has_flag_pair_certificate
        assert collapsed.betti_numbers() == [1, 0, 1]


def test_legacy_schema2_still_requires_its_compact_certificate(tmp_path):
    data = bytearray(base64.b64decode(_LEGACY_V2["flag_compact"]))
    flags = struct.unpack_from("<I", data, 12)[0]
    struct.pack_into("<I", data, 12, flags & ~8)
    _rewrite_checksum(data)
    filename = tmp_path / "invalid-v2.qft"
    filename.write_bytes(data)
    with pytest.raises(ValueError, match="schema 2"):
        QFTree.load(filename)


@pytest.mark.parametrize("schema", [2, 3])
@pytest.mark.parametrize("compact", [False, True])
def test_hollow_table_rejects_false_flag_certificate_without_archive(tmp_path, schema, compact):
    k = _triangle()
    boundary = k.subcomplex([len(s) <= 2 for s in k.simplices()])
    q = k.quotient(boundary, compact=compact)
    assert not q.has_source_archive and not q.has_flag_pair_certificate
    assert not q.is_strictly_graded()
    filename = q.save(tmp_path / "false-certificate.qft")
    data = bytearray(filename.read_bytes())
    flags = struct.unpack_from("<I", data, 12)[0]
    struct.pack_into("<I", data, 8, schema)
    struct.pack_into("<I", data, 12, flags | 8)
    _rewrite_checksum(data)
    filename.write_bytes(data)
    with pytest.raises(ValueError, match="certified flag-pair.*not strictly graded"):
        QFTree.load(filename)


def test_storage_conversion_and_index_clones_preserve_representation():
    k = _triangle()
    a = k.flag_subcomplex([(0, 1), (1, 2)])
    explicit = k.quotient(a, compact=False)
    compact = explicit.with_compact_storage(True)
    restored = compact.with_compact_storage(False)
    assert compact.has_compact_storage
    assert not explicit.has_compact_storage and not restored.has_compact_storage
    _assert_same_tree(compact, explicit)
    _assert_same_tree(restored, explicit)
    assert explicit.nbytes() == restored.nbytes()
    for enabled in (False, True):
        clone = compact.with_word_index(enabled)
        assert clone.has_compact_storage and clone.has_word_index == enabled
        _assert_same_tree(clone, compact)


def test_traversal_does_not_silently_recreate_the_dimension_array():
    k = _octahedron()
    q = k.quotient(k.induced_subcomplex([0, 1, 2, 3]), compact=True)
    initial = q.storage_statistics()
    assert initial["dimension_bytes"] == initial["materialized_dimension_bytes"] == 0
    assert initial["avoided_dimension_bytes"] == 4 * len(q)
    assert not initial["flag_pair_certified"] and initial["mode"] == "compact"
    for cell in q.cell_ids():
        q.cell(cell)
        q.facets(cell)
        q.closure([cell])
        q.cofaces(cell)
    q.vertex_map()
    q.betti_numbers()
    assert q.storage_statistics()["materialized_dimension_bytes"] == 0
    # The legacy vector is available on explicit request, and honestly counted.
    dimensions = q.dims
    assert not dimensions.flags.writeable
    assert q.storage_statistics()["materialized_dimension_bytes"] == 4 * len(q)
    assert q.storage_statistics()["dimension_bytes"] == 0
    assert q.nbytes() == initial["native_payload_bytes"]
    np.testing.assert_array_equal(dimensions, [q.cell(i).dimension for i in q.cell_ids()])


def test_public_compact_arrays_own_their_lifetime_and_are_readonly():
    import gc

    k = _triangle()
    q = k.quotient(k.flag_subcomplex([(0, 1), (1, 2)]))
    arrays = [q.dims, q.source_vertices, q.source_offsets, q.facet_targets, q.facet_offsets]
    before = [a.copy() for a in arrays]
    del q, k
    gc.collect()
    for array, expected in zip(arrays, before):
        np.testing.assert_array_equal(array, expected)
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.flags.writeable = True
        if len(array):
            with pytest.raises(ValueError):
                array[0] = 99


def _rewrite_checksum(data):
    """Recompute the documented FNV checksum to exercise semantic validation."""
    checksum = 14695981039346656037
    for byte in data[:-8]:
        checksum = ((checksum ^ byte) * 1099511628211) & ((1 << 64) - 1)
    struct.pack_into("<Q", data, len(data) - 8, checksum)


@pytest.mark.parametrize("damage", ["unknown_flags", "wrong_mode", "false_archive_certificate",
                                   "one_facet", "unsorted_offsets", "invalid_target"])
def test_schema3_rejects_structural_corruption_with_valid_checksum(tmp_path, damage):
    filename = tmp_path / "compact.qft"
    k = _triangle()
    q = (k.quotient(k.subcomplex([len(s) <= 2 for s in k.simplices()]), keep_source=True)
         if damage == "false_archive_certificate" else k.to_qf_tree())
    q.save(filename)
    data = bytearray(filename.read_bytes())
    # Header: magic[8], schema, flags, source-size, source-dimension, components.
    flags = struct.unpack_from("<I", data, 12)[0]
    positions = {}
    cursor = 32
    for name, width in (("dims", 4), ("source_ids", 8), ("supports", 4),
                        ("support_offsets", 8), ("facets", 4), ("facet_offsets", 8),
                        ("component_vertices", 4), ("component_offsets", 8)):
        count = struct.unpack_from("<Q", data, cursor)[0]
        positions[name] = (cursor + 8, count)
        cursor += 8 + width * count
    assert positions["dims"][1] == 0
    if damage == "unknown_flags":
        struct.pack_into("<I", data, 12, flags | 16)
    elif damage == "false_archive_certificate":
        struct.pack_into("<I", data, 12, flags | 8)
    elif damage == "wrong_mode":
        struct.pack_into("<I", data, 12, flags & ~4)
    elif damage == "one_facet":
        # Three vertices precede the first edge; its interval must have arity2.
        struct.pack_into("<q", data, positions["facet_offsets"][0] + 4 * 8, 1)
    elif damage == "unsorted_offsets":
        struct.pack_into("<q", data, positions["facet_offsets"][0] + 8, 100)
    else:
        struct.pack_into("<I", data, positions["facets"][0], len(q) + 100)
    _rewrite_checksum(data)
    filename.write_bytes(data)
    with pytest.raises(ValueError):
        QFTree.load(filename)


def test_collapse_preserves_storage_and_face_morphisms_across_dimension_skip():
    k = _triangle()
    compact, explicit = k.to_qf_tree(), k.to_qf_tree(compact=False)
    identity = QFMap(compact, explicit, np.arange(len(compact)))
    assert identity.validate()
    # Collapsing all edges creates a hollow 2-cell; flagness is no longer true.
    edges = list(compact.cell_ids(1))
    target, morphism = compact.collapse(edges, close=True, return_map=True)
    expected, other = explicit.collapse(edges, close=True, return_map=True)
    assert target.has_compact_storage and not target.is_strictly_graded()
    assert not expected.has_compact_storage
    assert target.betti_numbers() == [1, 0, 1]
    _assert_same_tree(target, expected)
    np.testing.assert_array_equal(morphism.image, other.image)
    assert morphism.validate() and other.validate()
    for dimension in range(3):
        assert morphism.chain_images(dimension) == other.chain_images(dimension)
    _assert_same_tree(target.with_compact_storage(True), expected)
    noop, no_map = compact.collapse([], return_map=True)
    assert noop.has_compact_storage
    _assert_same_tree(noop, compact)
    np.testing.assert_array_equal(no_map.image, np.arange(len(compact)))


@pytest.mark.parametrize("keep_source", [False, True])
def test_repeated_nonflag_quotients_keep_compact_storage_and_compose_maps(tmp_path, keep_source):
    k = FlagComplex.from_graph(4, list(combinations(range(4), 2)), max_dim=None)
    a = k.subcomplex([len(s) <= 2 for s in k.simplices()])
    compact = k.quotient(a, keep_source=keep_source)
    explicit = k.quotient(a, compact=False, keep_source=keep_source)
    assert not compact.is_strictly_graded()
    assert compact.count(1) == 0 and compact.count(2) == 4 and compact.count(3) == 1
    hollow, first = compact.collapse(compact.cell_ids(2), close=True, return_map=True)
    hollow_explicit, first_explicit = explicit.collapse(explicit.cell_ids(2), close=True, return_map=True)
    assert hollow.has_compact_storage and not hollow_explicit.has_compact_storage
    assert [hollow.cell_dimension(i) for i in hollow.cell_ids()] == [0, 3]
    assert hollow.betti_numbers() == [1, 0, 0, 1]
    assert first.chain_images(2) == (-1,) * 4
    assert first.chain_images(3) == (0,)
    _assert_same_tree(hollow, hollow_explicit)
    point, second = hollow.collapse(hollow.cell_ids(3), close=True, return_map=True)
    point_explicit, second_explicit = hollow_explicit.collapse(
        hollow_explicit.cell_ids(3), close=True, return_map=True)
    assert point.has_compact_storage and point.betti_numbers() == [1, 0, 0, 0]
    _assert_same_tree(point, point_explicit)
    composed = first.then(second)
    composed_explicit = first_explicit.then(second_explicit)
    np.testing.assert_array_equal(composed.image, composed_explicit.image)
    for degree in range(4):
        assert composed.chain_images(degree) == composed_explicit.chain_images(degree)
    for tree in (hollow, point):
        path = tree.save(tmp_path / "repeated.qft")
        loaded = QFTree.load(path)
        assert loaded.has_compact_storage and loaded.has_source_archive == keep_source
        assert not loaded.has_flag_pair_certificate
        _assert_same_tree(loaded, tree)
        if keep_source:
            source, sub = loaded.source_pair()
            _assert_same_tree(loaded, source.quotient(sub, keep_source=True))


def test_editable_consumer_preserves_the_ordered_cell_structure():
    k = _octahedron()
    a = k.induced_subcomplex([0, 1, 2, 3])
    compact = k.quotient(a)
    editable = EditableQF.from_qft(compact)
    assert editable.validate()
    for cell in compact.cell_ids():
        assert editable.cell(cell).dimension == compact.cell(cell).dimension
        assert editable.cell(cell).facets == [f.target for f in compact.facets(cell)]
        assert dict(editable.boundary(cell, signed=True)) == signed_boundary(compact, cell)
    assert list(editable.homology().betti) == compact.betti_numbers()


@pytest.mark.parametrize("invalid", [0, 1, "auto", [], np.bool_(True)])
def test_compact_mode_rejects_non_boolean_arguments(invalid):
    k = _triangle()
    with pytest.raises(TypeError):
        k.quotient(None, compact=invalid)
    with pytest.raises(TypeError):
        k.to_qf_tree(compact=invalid)
    with pytest.raises(TypeError):
        k.to_qf_tree().with_compact_storage(invalid)
