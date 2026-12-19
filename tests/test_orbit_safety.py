"""Regressions for audit A1 (snapshot ownership) and A4 (bounded expansion)."""
import importlib

import numpy as np
import pytest

from qfcore import FlagComplex
from qfnext import orbit_space


def test_foreign_subcomplex_with_same_mask_length_is_rejected():
    K = FlagComplex.from_graph(3, [(0, 1), (1, 2)], max_dim=None)
    L = FlagComplex.from_graph(3, [(0, 2), (1, 2)], max_dim=None)
    A = L.induced_subcomplex([0, 2])
    assert len(K) == len(A)
    with pytest.raises(ValueError, match='another complex'):
        orbit_space(K, [], invariant=A)


def test_stale_subcomplex_is_rejected_and_original_snapshot_still_works():
    K = FlagComplex.from_graph(3, [(0, 1), (1, 2)], max_dim=None)
    A = K.induced_subcomplex([0, 1])
    assert orbit_space(K, [], invariant=A).space.homology().betti == (1, 0)
    K.insert([0, 2])
    with pytest.raises(ValueError, match='earlier snapshot'):
        orbit_space(K, [], invariant=A)
    current = K.induced_subcomplex([0, 1])
    assert orbit_space(K, [], invariant=current).space.homology().betti == (1, 1)


def test_subcomplex_requires_its_native_complex():
    K = FlagComplex.from_graph(2, [(0, 1)])
    with pytest.raises(TypeError, match='FlagComplex'):
        orbit_space([(0, 1)], [], invariant=K.induced_subcomplex([0]))


@pytest.mark.parametrize('limit', [-1, 1.5, True, np.bool_(False), None, '10', float('inf')])
def test_invalid_limit_rejected_before_input_is_consumed(limit):
    def unused():
        raise AssertionError('invalid limit must be checked before consuming the input')
        yield
    with pytest.raises(ValueError, match='max_simplices'):
        orbit_space(unused(), [], max_simplices=limit)


def test_single_large_facet_is_rejected_without_enumerating_faces(monkeypatch):
    module = importlib.import_module('qfnext.orbits')
    def forbidden(*args):
        raise AssertionError('must reject the facet before enumerating faces')
    monkeypatch.setattr(module, 'combinations', forbidden)
    with pytest.raises(ValueError, match='max_simplices'):
        orbit_space([tuple(range(100))], [], max_simplices=10)


def test_closure_stops_consuming_input_at_limit():
    seen = []
    def vertices():
        for v in range(100):
            seen.append(v)
            yield (v,)
    with pytest.raises(ValueError, match='max_simplices'):
        orbit_space(vertices(), [], max_simplices=3)
    assert seen == [0, 1, 2, 3]


def test_closure_and_subdivision_exact_boundaries():
    assert orbit_space([], [], max_simplices=0).source_simplices == 0
    with pytest.raises(ValueError, match='max_simplices'):
        orbit_space([(0,)], [], max_simplices=0)
    triangle = [(0, 1, 2)]
    assert orbit_space(triangle * 2, [], max_simplices=np.int64(7)).source_simplices == 7
    with pytest.raises(ValueError, match='max_simplices'):
        orbit_space(triangle, [], max_simplices=6)
    assert orbit_space(triangle, [], subdivide=True, max_simplices=25).source_simplices == 25
    with pytest.raises(ValueError, match='subdivision exceeds'):
        orbit_space(triangle, [], subdivide=True, max_simplices=24)


def test_invariant_face_expansion_is_bounded():
    with pytest.raises(ValueError, match='max_simplices'):
        orbit_space([(0,)], [], invariant=[tuple(range(100))], max_simplices=10)
