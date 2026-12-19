"""Compact quotients, explicit comparison and a nongraded hollow cell."""
from qfcore import FlagComplex
from qfnext import EditableQF

K = FlagComplex.from_graph(3, [(0, 1), (1, 2), (0, 2)], max_dim=2)
# The path is flag but not full: its edge {0,2} is absent.
A = K.subcomplex([1, 1, 1, 1, 0, 1, 0])
Q = K.quotient(A)
R = K.quotient(A, compact=False)
assert Q.has_compact_storage and not R.has_compact_storage
assert R.nbytes() - Q.nbytes() == 4 * len(Q)
assert [Q.facets(i) for i in Q.cell_ids()] == [R.facets(i) for i in R.cell_ids()]
assert Q.betti_numbers() == [1, 0, 0]
assert EditableQF.from_qft(Q).homology().betti == (1, 0, 0)
print(Q.storage_statistics())

# Collapse the entire triangle boundary instead: A is nonflag, and the result
# has a point and a hollow two-cell. Ordered facet arity still gives its dimension.
B = K.subcomplex([1, 1, 1, 1, 1, 1, 0])
S = K.quotient(B)
assert S.has_compact_storage and not S.is_strictly_graded()
assert S.betti_numbers() == [1, 0, 1]
assert S.with_compact_storage(False).nbytes() - S.nbytes() == 4 * len(S)
assert EditableQF.from_qft(S).homology().betti == (1, 0, 1)
print(S.storage_statistics())
