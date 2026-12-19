"""Opt in to exact facet compression; use bool values, not strings."""
from itertools import combinations
from qfcore import FlagComplex

# Disjoint filled triangles, each collapsed along a two-edge path.
count = 100
K = FlagComplex.from_graph(
    3 * count,
    [(3 * i + a, 3 * i + b) for i in range(count)
     for a, b in combinations(range(3), 2)], max_dim=None)
A = K.flag_subcomplex([(3 * i + j, 3 * i + j + 1)
                      for i in range(count) for j in range(2)])
ordinary = K.quotient(A, word_index=False)  # additional_compression=False
compressed = K.quotient(A, word_index=False, additional_compression=True)
assert compressed.has_additional_compression
assert ordinary.betti_numbers() == compressed.betti_numbers()
assert all(ordinary.facets(c) == compressed.facets(c) for c in ordinary.cell_ids())
print('Ordinary / compressed native payload:', ordinary.nbytes(), compressed.nbytes())
print('Additional encoding:', compressed.storage_statistics())

# The boundary of a filled triangle is nonflag. The opt-in emits a warning,
# disables additional compression and still constructs the valid quotient.
triangle = FlagComplex.from_graph(3, list(combinations(range(3), 2)), max_dim=None)
boundary = triangle.subcomplex([len(s) <= 2 for s in triangle.simplices()])
fallback = triangle.quotient(boundary, additional_compression=True)
assert not fallback.has_additional_compression
assert fallback.betti_numbers() == [1, 0, 1]
