"""Exercise the public qfcore API with constructed spaces and file round trips."""
import numpy as np
import pytest
import qfcore as qf
from qfcore import (
    QFTree, QFCell, QFFacet, QFMap, FlagComplex, Subcomplex,
    ChainComplex, BoundaryMatrix, LocalQuotient, CompactLocalQuotient,
    RipsComplex, HomologyCheck, validate_homology, backend_status,
    native_available, gudhi_available, self_test, visualize_dag,
    EditableQF, HomologyResult, CohomologyRing, CellMap, glue_points,
    ZigzagSession, map_zigzag, OrbitSpace, orbit_space, HomologyMapResult,
    induced_homology_map, freeze_matrices, GroupPresentation, free_reduce,
    inverse, cyclic_reduce, substitute, simplicial_complex, triangulated_torus,
    bouquet, presentation_space, fan_subdivide_polygons,
    triangle_chain_model_equal, compare_polygon_cups, chain_complex,
    betti_numbers, boundary_matrix, signed_boundary,
)


def test_public_names_and_backend(capsys):
    assert len(qf.__all__) == len(set(qf.__all__))
    assert set(qf.__all__) <= set(dir(qf))
    assert all(globals()[name] is getattr(qf, name) for name in qf.__all__)
    with pytest.raises(AttributeError):
        getattr(qf, 'no_such_qfcore_object')
    assert native_available() is True
    assert isinstance(gudhi_available(), bool)
    assert 'fallback=disabled' in backend_status()
    assert self_test(verbose=True)
    assert 'PASS' in capsys.readouterr().out


@pytest.fixture
def marked_square():
    # Opposite corners give two marked points in one connected component.
    points = np.array([[0,0], [1,0], [1,1], [0,1]], dtype=float)
    k = RipsComplex(points=points, max_edge_length=1.1).create_complex(max_dimension=2)
    assert isinstance(k, FlagComplex) and (k.count(0), k.count(1), k.count(2)) == (4,4,0)
    a = k.induced_subcomplex([0, 2])
    assert isinstance(a, Subcomplex) and a.n_components == 2
    return k, a, k.quotient(a)


def test_absolute_relative_and_local(marked_square):
    k, a, q = marked_square
    assert isinstance(q, QFTree)
    # Construction through a factory is a public invariant of these two types.
    for kind in QFTree, Subcomplex:
        with pytest.raises(TypeError):
            kind()
    assert betti_numbers(q) == [1, 1]
    assert betti_numbers(q, relative=True) == [0, 2]
    relative = chain_complex(q, relative=True)
    assert isinstance(relative, ChainComplex) and relative.num_cells() == 6
    assert relative.betti_numbers() == [0, 2]
    m = boundary_matrix(q, 1, relative=True)
    assert isinstance(m, BoundaryMatrix) and m.shape == (2,4) and m.rank() == 2
    np.testing.assert_array_equal(np.diff(m.indptr), np.ones(4, dtype=int))
    cone = dict(enumerate(k.cone_model(a).betti_numbers()))
    check = validate_homology(k, a, k.relative_betti(a), k.quotient_betti(a), cone)
    assert check == HomologyCheck(True, True, 1, 2) and check.agree
    assert not validate_homology(k, a, cone, cone, cone).agree
    local = LocalQuotient(k, a)
    assert local.verify() and local.counts == (0,2,4,2)
    compact = CompactLocalQuotient(local)
    assert compact.betti_numbers() == [1, 1]
    assert compact.betti_numbers(quotient=False) == [0, 2]


def test_signed_order_and_identity_map(marked_square):
    k, _, q = marked_square
    i = q.find_by_source((0,1))
    source = list(k.simplices()).index((0,1))
    assert q.cell(i) == QFCell(i, 1, source, (0,1), False)
    head, tail = q.facets(i)
    assert head == QFFacet(0, head.target, False, (1,), 1)
    assert tail == QFFacet(1, tail.target, True, (0,), -1)
    assert q.cell(tail.target).component_vertices == (0,)
    assert signed_boundary(q, i) == {head.target: 1, tail.target: -1}
    assert signed_boundary(q, i, relative=True) == {head.target: 1}
    assert visualize_dag(q, root_cells=[i]).count(' -> ') == 2

    ids = np.arange(len(q), dtype=np.uint32)
    identity = QFMap(q, q, ids)
    ids[:] = 0
    assert identity(i) == i and identity.validate()
    h = induced_homology_map(identity)
    assert isinstance(h, HomologyMapResult)
    assert h.ranks == h.source_betti == h.target_betti == (1,1)
    assert h.kernel_dimensions == h.cokernel_dimensions == (0,0)
    raw = [[[np.int64(0)]], [[0]]]
    frozen = freeze_matrices(raw)
    raw[0][0].append(42)
    assert frozen == h.matrices == (((0,),), ((0,),))
    editable = EditableQF.from_qft(q)
    assert editable.validate() and editable.homology().betti == (1,1)


def test_ordered_parallel_edges_and_cell_map():
    q = EditableQF()
    a, b = q.add_vertex(), q.add_vertex()
    e = q.add_edge(a, b)
    f = q.add_simplex(1, [b, a])
    assert e != f and q.cell(e).facets == q.cell(f).facets
    assert q.homology().betti == (1,1)
    before = q.epoch
    disk = q.attach_disk([(e, 1), (f, -1)], basepoint=a)
    assert q.epoch > before and q.validate()
    assert len(q) == 5 and q.dimension() == 2
    assert set(q.closure([disk])) == {a,b,e,f,disk}
    assert set(q.cofaces(e)) == {e, disk}
    assert set(q.boundary(disk)) == {e,f}
    assert dict(q.boundary(disk, signed=True)) == {e:1, f:-1}
    assert q.homology().betti == (1,0,0)
    q.delete(disk)
    source = q.clone()
    receipt = q.collapse([e])
    assert q.cell_ids(1) == (f,) and source.cell_ids(1) == (e,f)
    assert CellMap(source, q, receipt.image).homology()['ranks'] == (1,1)
    # Identifying endpoints only leaves both edges in place.
    record = source.identify_vertices([(a,b)])
    assert record.image[a] == record.image[b]
    assert source.cell_ids(1) == (e,f) and source.homology().betti == (1,2)


@pytest.mark.parametrize('compact', [True, False])
def test_saved_torus_word_and_drawing(tmp_path, compact):
    t, v, (a,b), disk = presentation_space()
    path = tmp_path / 'torus.qfe'
    t.save(path, compact=compact)
    t = EditableQF.load(path)
    assert t.cell_ids(0) == (v,)
    assert tuple(t.cell(disk).word) == (a+1, b+1, -a-1, -b-1)
    assert t.boundary(disk, signed=True) == ()
    stats = t.storage_statistics()
    assert stats['cells'] == 4
    assert stats['stored_dimension_entries'] == stats['stored_kind_entries'] == 0
    h = t.homology()
    assert isinstance(h, HomologyResult) and h.betti == (1,2,1)
    assert h.cycles[2] == ((disk,),)
    dot = t.visualize_dag(tmp_path / 'torus', render=False).read_text()
    assert dot.count('step ') == 4 and dot.count('sign -1') == 2
    assert dot.count(f'c{disk} -> c{a} ') == 2


def test_controls_and_fan_comparison():
    simplex, ids = simplicial_complex([(2,1,0)])
    assert len(ids) == 7 and simplex.homology().betti == (1,0,0)
    assert simplex.cell(ids[0,1,2]).facets == [ids[1,2], ids[0,2], ids[0,1]]
    grid = triangulated_torus(side=4)
    assert tuple(len(grid.cell_ids(i)) for i in range(3)) == (16,48,32)
    t, _, _, face = presentation_space()
    wedge, _, _, other = presentation_space(word=())
    assert t.boundary(face, signed=True) == wedge.boundary(other, signed=True) == ()
    ring = CohomologyRing(t)
    assert ring.betti == grid.cohomology().betti == wedge.cohomology().betti == (1,2,1)
    assert ring.cup(1,0,1,1) == (0,)
    assert not any(wedge.cohomology().table().values())
    for space, cell, n in [(t,face,4), (wedge,other,1)]:
        fan, images = fan_subdivide_polygons(space)
        assert len(images[cell]) == n
        assert triangle_chain_model_equal(space, fan, images)
        assert compare_polygon_cups(space) == 11
        if n == 4:
            # One missing triangle leaves a visible boundary in the fan.
            altered = {**images, cell: images[cell][1:]}
            assert not triangle_chain_model_equal(space, fan, altered)


def test_generators_and_relations():
    assert free_reduce([1,2,-2,-1,3]) == (3,)
    assert inverse([1,-2,3]) == (-3,2,-1)
    assert cyclic_reduce([2,3,1,-3,-2]) == (1,)
    assert substitute([1,-2,-1], 1, (2,3), 8) == (2,3,-2,-3,-2)
    with pytest.raises(ValueError):
        free_reduce([0])
    with pytest.raises(RuntimeError):
        substitute([1], 1, (2,3), 1)
    t, v, edges, face = presentation_space()
    group, = t.fundamental_group()
    assert group == GroupPresentation(v, tuple(edges), ((1,2,-1,-2),), (), (face,))
    assert group.simplify()['generators'] == (1,2)
    simple, = presentation_space(word=(1,-2))[0].fundamental_group()
    reduced = simple.simplify()
    assert reduced['generators'] == (2,) and reduced['relators'] == ()


def test_gluing_orbits_and_zigzag():
    c, base, (edge,) = bouquet(rank=1)
    d, point, _ = bouquet(rank=1)
    glued, maps = glue_points([c,d], [(0,base,1,point)])
    assert glued.homology().betti == (1,2)
    assert [f.homology()['ranks'] for f in maps] == [(1,1), (1,1)]
    square = [(i,(i+1)%4) for i in range(4)]
    result = orbit_space(square, [{i:(i+1)%4 for i in range(4)}])
    assert isinstance(result, OrbitSpace) and result.space.homology().betti == (1,1)
    assert len({result.cell_of(e) for e in square}) == 1
    z = ZigzagSession(c)
    face = z.attach_disk([(edge,1)], basepoint=base)
    assert z.delete(face) == (face,)
    h1 = {(b,e) for dim,b,e in z.barcode() if dim==1}
    assert h1 == {(0,1), (2,np.inf)}
    assert map_zigzag([1,0,1], [[[]],[[]]], [1,-1]) == ((0,1,1),(2,3,1))


@pytest.mark.parametrize('letter', [0, 3, -3, np.int64(0), np.uint64(3)])
def test_presentation_rejects_missing_generators(letter):
    with pytest.raises(ValueError, match='generator'):
        presentation_space(word=(letter,), rank=2)


@pytest.mark.parametrize('letter', [True, np.bool_(False), 1.0, '1'])
def test_presentation_rejects_noninteger_letters(letter):
    with pytest.raises(TypeError, match='generator'):
        presentation_space(word=(letter,), rank=2)


@pytest.mark.parametrize('rank, error', [(-1, ValueError), (True, TypeError),
                                         (np.bool_(False), TypeError), (1.0, TypeError)])
def test_invalid_bouquet_rank(rank, error):
    with pytest.raises(error, match='rank'):
        bouquet(rank)
    with pytest.raises(error, match='rank'):
        presentation_space(word=(), rank=rank)


def test_presentation_word_signed_numpy_letters_and_empty():
    word = iter([np.uint64(1), np.int64(-2)])
    t, _, (a,b), disk = presentation_space(word=word, rank=np.int64(2))
    assert tuple(t.cell(disk).word) == (a+1, -b-1)
    assert dict(t.boundary(disk, signed=True)) == {a:1, b:-1}
    q, _, edges, disk = presentation_space(word=(), rank=0)
    assert not edges and not q.cell(disk).word
    assert q.validate() and q.homology().betti == (1,0,1)


def test_numpy_boolean_subdivision_matches_builtin():
    edge = [(0,1)]
    for flag in (True, np.bool_(True)):
        out = orbit_space(edge, [], subdivide=flag)
        assert out.subdivided and out.source_simplices == 5
    for flag in (False, np.bool_(False)):
        with pytest.raises(ValueError, match='no local vertex order'):
            orbit_space(edge, [[1,0]], subdivide=flag)
        assert not orbit_space(edge, [], subdivide=flag).subdivided
    assert orbit_space(edge, [[1,0]], subdivide='auto').subdivided


@pytest.mark.parametrize('arg', [0, 1, 1.0, np.int64(0), np.array([False]), 'false', None])
def test_subdivision_request_has_unambiguous_type(arg):
    with pytest.raises(ValueError, match='subdivide'):
        orbit_space([(0,1)], [], subdivide=arg)


def test_editable_dimension_padding_and_product_shape():
    t = presentation_space()[0]
    for operation in t.homology, t.cohomology:
        assert operation(max_dimension=0).betti == (1,2,1)
        assert operation(max_dimension=3).betti == (1,2,1,0)
    ring = t.cohomology()
    assert ring.cup(1,0,1,1) == (0,)
    with pytest.raises(ValueError, match='product limit'):
        ring.table(max_products=3)


@pytest.mark.parametrize('vertex', [1.1, np.float64(1.2), True, np.bool_(True), '1'])
def test_simplex_input_never_coerces_distinct_labels(vertex):
    with pytest.raises(TypeError, match='vertex'):
        simplicial_complex([(vertex, 2), (1, 3)])
    space, ids = simplicial_complex([(np.int32(1), 2), (3, np.uint64(4))])
    assert space.homology().betti == (2, 0)
    assert (3, 4) in ids


def test_orbit_lookup_with_iterables_and_chains():
    r = orbit_space([(0,1)], [], subdivide=True)
    for cell, chain in r.representatives.items():
        assert r.cell_of(chain) == r.cell_of(iter(chain)) == cell
        assert r.cell_of((iter(simplex) for simplex in chain)) == cell
        if len(chain) == 1:
            simplex, = chain
            assert r.cell_of(iter(simplex)) == r.cell_of(np.array(simplex)) == cell
    with pytest.raises(KeyError):
        r.cell_of(iter(()))


def test_last_signed_generator_is_distinct_from_zero():
    for letter in (-2, 2, np.int64(-2), np.uint64(2)):
        q, _, (_, b), disk = presentation_space((letter,), rank=2)
        sign = 1 if letter > 0 else -1
        assert tuple(q.cell(disk).word) == (sign * (b+1),)
        assert q.fundamental_group()[0].relators == ((int(letter),),)
        assert q.homology().betti == (1, 1, 0)
    with pytest.raises(ValueError, match='generator'):
        presentation_space((0,), rank=2)


def test_default_subdivision_selects_auto_for_both_actions():
    for action, expected in [([], False), ([{0:1, 1:0}], True)]:
        edge = [(0,1)]
        default = orbit_space(edge, action)
        auto = orbit_space(edge, action, subdivide='auto')
        assert default.subdivided is auto.subdivided is expected
        assert default.representatives == auto.representatives
        assert default.space.homology().betti == auto.space.homology().betti
