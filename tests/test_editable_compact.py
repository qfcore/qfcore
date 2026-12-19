"""Lossless compact editable records and source-free quotient archives."""
from pathlib import Path
import hashlib
import numpy as np
import pytest
from qfnext import EditableQF, CellMap, orbit_space
from qfnext import _native
from qfnext.controls import simplicial_complex, presentation_space, triangulated_torus

DATA = Path(__file__).parent / 'data'


def records(q):
    return [(i, q.cell(i).dimension, q.cell(i).kind, tuple(q.cell(i).facets),
             q.cell(i).base, tuple(q.cell(i).word), q.boundary(i, signed=True))
            for i in q.cell_ids()]


def save_arrays(path, arrays):
    digest = hashlib.sha256()
    for key in sorted(set(arrays) - {'sha256'}):
        digest.update(key.encode('ascii')); digest.update(arrays[key].tobytes())
    arrays['sha256'] = np.frombuffer(digest.digest(), dtype='u1')
    with path.open('wb') as f:
        np.savez(f, **arrays)


@pytest.mark.parametrize('dimension', [2, 3, 5])
def test_repeated_quotients_preserve_hollow_cell_and_induced_map(dimension, tmp_path):
    q, ids = simplicial_complex([tuple(range(dimension + 1))])
    top = ids[tuple(range(dimension + 1))]
    boundary = q.cell(top).facets
    first = q.collapse([boundary[0]])
    before = q.clone()
    second = q.collapse(q.cell(top).facets)
    assert q.validate() and len(q) == 2
    p, = q.cell_ids(0)
    assert q.cell(top).dimension == dimension
    assert q.cell(top).facets == [p] * (dimension + 1)
    assert q.homology().betti == (1,) + (0,) * (dimension - 1) + (1,)
    assert CellMap(before, q, second.image).homology()['target'].betti == q.homology().betti
    q.save(tmp_path/'q.qfe')
    r = EditableQF.load(tmp_path/'q.qfe')
    assert records(r) == records(q)
    assert r.storage_statistics()['stored_dimension_entries'] == 0
    assert r.storage_statistics()['stored_kind_entries'] == 0
    r.collapse([top])
    assert r.validate() and r.homology().betti == (1,)


@pytest.mark.parametrize('name', ['v1_polygon.qfe', 'v1_hollow.qfe'])
def test_authentic_v1_files_and_both_writer_modes(name, tmp_path):
    q = EditableQF.load(DATA/name)
    for compact in [False, True]:
        path = tmp_path/f'{compact}.qfe'
        q.save(path, compact=compact)
        r = EditableQF.load(path)
        assert records(q) == records(r)
        assert q.cohomology().table() == r.cohomology().table()
        with np.load(path, allow_pickle=False) as z:
            assert z['format'].tolist() == ([2] if compact else [1])
            assert ('dims' in z.files) is not compact
            assert ('kinds' in z.files) is not compact
    explicit = q._arrays(compact=False); compact = q._arrays(compact=True)
    assert sum(x.nbytes for x in explicit.values()) - sum(x.nbytes for x in compact.values()) == 16 * len(q)


def test_polygon_type_and_dimension_survive_word_becoming_empty(tmp_path):
    q, v, edges, disk = presentation_space()
    q.collapse(edges)
    assert q.cell(disk).kind == 2 and q.cell(disk).dimension == 2
    assert q.cell(disk).word == [] and q.cell(disk).facets == []
    q.save(tmp_path/'polygon.qfe')
    r = EditableQF.load(tmp_path/'polygon.qfe')
    assert records(q) == records(r)
    assert r.homology().betti == (1, 0, 1)


def test_orbit_output_is_compact_then_quotient_and_roundtrip(tmp_path):
    result = orbit_space([(0, 1), (1, 2), (0, 2)], [{0:1, 1:2, 2:0}])
    q = result.space
    assert q.homology().betti == (1, 1)
    assert q.storage_statistics()['stored_dimension_entries'] == 0
    q.save(tmp_path/'orbit.qfe'); r = EditableQF.load(tmp_path/'orbit.qfe')
    assert records(q) == records(r)
    r.collapse(r.cell_ids(1))
    assert r.homology().betti == (1,)


@pytest.mark.parametrize('corruption', ['base', 'arity', 'format', 'negative_offset', 'kind'])
def test_authenticated_malformed_records_are_rejected(corruption, tmp_path):
    q, _, _, _ = presentation_space()
    a = q._arrays()
    if corruption == 'base': a['bases'][0] = -2
    elif corruption == 'arity': a['facet_offsets'][1] = 1
    elif corruption == 'format': a['format'][0] = 1
    elif corruption == 'negative_offset': a['facet_offsets'][1] = -1
    else:
        a = q._arrays(compact=False); a['kinds'][-1] = 5
    path = tmp_path/'bad.qfe'; save_arrays(path, a)
    with pytest.raises((ValueError, IndexError)):
        EditableQF.load(path)


def test_constructor_validates_declared_dimension_before_discarding_it():
    with pytest.raises(ValueError, match='facets'):
        _native.Cell(4, 3, 0, [0, 0, 0])
    with pytest.raises(ValueError, match='polygon'):
        _native.Cell(4, 3, 2, [], 0, [])
    with pytest.raises(ValueError, match='kind'):
        _native.Cell(4, 2, 1, [0, 0, 0])
