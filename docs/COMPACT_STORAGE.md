# Compact storage

QFcore 1.3.2 retains the storage rules introduced in 1.3.0. The measurements
below identify the release used for each experiment.

`K.quotient(A)` uses a compact native QF table for every valid simplex-type
input. The default `compact=None` and explicit `compact=True` both remove the
redundant dimension vector; `compact=False` keeps it. The same choice applies
to `K.to_qf_tree(...)` and `K.local_quotient(A, ...)`. Further quotients also use
compact storage by default. No flag-pair certification is needed or performed
for this choice.

This includes explicit nonflag simplicial inputs, dimension-capped clique
complexes, hollow cells and rank skips. Editable complexes also derive
dimension and kind from their attaching records, including polygonal 2-cells.

## What becomes smaller

Every positive-dimensional simplex-type cell keeps exactly d+1 ordered local
facet occurrences. Zero-cells keep no facets. The dimension is therefore zero
for an empty facet interval, and otherwise its interval length minus one.
The offsets are already needed by the facet table; dimension access requires
constant time and no new per-cell field.

Compact tables omit the native `int32` dimension vector. This saves exactly
4N bytes of array payload for N quotient cells against an otherwise identical
explicit table. The same saving occurs in schema-3 files, whose dimension
vector has length zero in compact mode. Array capacities, allocator overhead,
the source archive and Python objects are separate costs; this is not an RSS
claim.

All local positions, repeated facet occurrences, component targets, source
supports and cell IDs remain present. The table can still distinguish
attachments that have equal cellular boundary matrices. No homology is
computed during construction or compaction.

Strict gradedness makes dimensions recoverable from the realized cover order.
Facet arity is an independent, simpler reconstruction: it works even for
nongraded simplex-type records. It counts local occurrences, including repeated
or constant targets, rather than distinct facets or realized cover relations.
The asymptotic storage bound is unchanged: linear in the cell inventory for
bounded dimension and linear retained provenance.

## Optional compression of constant facet targets

`additional_compression=False` is the default and keeps every facet target
explicit. Set it to `True` on `quotient`, `local_quotient` or `to_qf_tree` to
request a second, independent encoding:

```python
Q = K.quotient(A, additional_compression=True)
print(Q.has_additional_compression)
print(Q.storage_statistics())
```

Only an opted-in construction checks flagness of `A`. The ambient `K`, or the
local closed star, need not be flag. A nonflag `A` emits `UserWarning` and
resets the option to `False`; the general quotient is still constructed.
Declining this mode is an eligibility rule, not a claim that every nonflag
quotient is incompressible. General dimension omission still applies.

For flag `A`, a surviving cell of dimension at least two has at most two
constant facets and at least one genuine facet. The encoding retains all
genuine targets and all edge endpoints. It packs the positions of the omitted
constant targets, whose component labels are recovered from the face maps of
a genuine facet. The semisimplicial identities force the same label, and each
recursive query lowers dimension. This recovers the complete ordered attaching
presentation and its realization, preserving all topology, not only homology.

A cell of logical arity `r >= 3` uses
`ceil(log2(1 + r + r*(r-1)/2))` pattern bits, even when it has no omitted
targets. A checkpoint before each block of up to 64 cells after the first stores two
64-bit values.
Let `R` be the number of omitted targets, `P` the total packed pattern bytes,
and `J` the checkpoint bytes. The native array saving is `4*R - P - J`.
Two additional vector-length fields cost 16 bytes in the file, so packing is
used only when `4*R > P + J + 16`. A requested mode may therefore remain
inactive on an eligible pair. `storage_statistics()` includes all this native
metadata and reports the actual saving.

Access scans at most 63 preceding patterns and may recurse through lower
dimensions. This trades direct target access for storage; it does not promise
faster traversal or lower process memory. Explicitly reading `Q.facet_targets`
materializes the full logical target array in Python, reported as
`materialized_facet_target_bytes`. Native consumers decode targets as needed.
`Q.collapse(...)` consumes encoded input and returns ordinary facet targets;
dimension omission remains enabled. The extra option is available at
construction from a simplicial pair, where `A` can be checked.

The measured cost can be substantial. In the version 1.3.0 experiment on an
11-simplex with a flag subcomplex missing one edge, total native payload fell
from 82,224 to 74,962 bytes (8.83%), while median construction rose from 2.52
to 62.60 ms and loading from 1.67 to 64.66 ms. These are 11-repeat measurements
on Python 3.13.3/macOS arm64 with the word trie and source archive disabled;
the numbers describe native payload and elapsed time. Other inputs in that
study saved fewer bytes or declined packing. Additional compression remains
opt-in.

## Local closed-star quotients

`K.local_quotient(A, compact=None)` derives dimensions in the local tree,
where `C` consists of the collapsed, star and frontier simplices. The rule
applies even when `C` or `A` is nonflag. A flag global pair `(K,A)` can have a
nonflag closed star, but that distinction does not affect arity-based storage.

```python
L = K.local_quotient(A)               # compact local table by default
R = K.local_quotient(A, compact=False)
print(L.has_compact_storage, L.storage_statistics())
assert R.tree.nbytes() - L.tree.nbytes() == 4 * len(L.tree)
H = L.compact()                      # separate operation: discard K,A
print(H.tree.has_compact_storage)
print(H.betti_numbers())
```

The `compact=` option removes a dimension array; `L.compact()` creates the
source-free hybrid presentation. These are separate optimizations. That hybrid
keeps the untouched-plus-frontier simplicial complex `U` and the local tree
`D(C,A)`, joined along their common frontier. It does not retain the full
original `K` or `A`. The frontier is stored in both parts, so this is not the
ideal record-sharing budget. Native-tree statistics exclude the retained
source complex, subcomplex, partition and Python objects; local statistics
report the source-complex payload separately. `storage_units()` is a logical
record budget, not a byte or RSS measurement.

Ordinary hybrid homology and storage-unit queries do not materialize the local
`dims` array. Source IDs and size bounds still refer to the global source.
Saving only `H.tree` saves the local quotient, not the full hybrid: the
untouched part `H.untouched` is also needed to recover the whole quotient.

## Editable records and archives

Native `EditableQF` cells have no stored dimension or kind field. The existing
basepoint field distinguishes the supported record types: `-1` marks a
simplex-type cell, and a nonnegative basepoint marks a polygonal 2-cell. A
simplex-type dimension is zero for no facets and otherwise facet count minus
one; a polygon's dimension is always two. An empty polygon word is therefore
still a 2-cell with a constant attaching map. The public cell view continues
to provide `dimension` and `kind` with the same values.

The stable IDs, ordered facets, signed polygon words, basepoints and reverse
incidences are preserved. Insertions, deletions, collapses, gluing and orbit
construction use the same records. Importing a `QFTree` preserves its complete
attaching data without introducing a native dimension vector.

`EditableQF.save(path)` writes archive version 2 without `dims` or `kinds`
arrays. `EditableQF.load(path)` reads both versions 1 and 2;
`EditableQF.save(path, compact=False)` writes version 1 for older readers.
This option changes the archive only: native editable records remain compact.
The omitted arrays save 16N bytes of logical array payload for N editable
cells. Archive size also includes file headers, and native object size depends
on platform alignment; neither is an exact per-cell RSS claim.

`EditableQF.storage_statistics()` reports the native record size and total
record bytes, facet and word capacities, and zero stored dimension and kind
entries. It excludes hash tables, reverse-incidence indexes and allocator
overhead.

## Why topology is preserved

Dimension removal is lossless within the supported simplex-type presentation;
for editable polygons the basepoint sentinel also recovers the type and its
fixed dimension. The two layouts have identical cell IDs, component points,
ordered facet occurrences, constant targets and source coordinates. The identity on each
standard cell therefore commutes with every gluing map and descends to a
homeomorphism of the prescribed pointed realizations. Encoded face morphisms
and polygon words are unchanged. In the local case the same identity extends
across the exact frontier pushout `U union_F D(C,A)`.

Thus compaction preserves the homotopy type and all invariants of that
represented quotient, including higher homotopy groups, rather than only its
boundary matrices. This is an encoding argument; it is not an algorithm for
computing every invariant, and it does not assert that collapsing an arbitrary
`A` preserves the homotopy type of `K`.

The regressions compare complete ordered records, integral boundary
coefficients and homology over several primes. The new richer controls use a
flag torus and a flag `S1 vee S1 vee S2`: both have Betti vector `(1,2,1)`, but
the torus has a nonzero degree-one cup pairing and a commutator relator,
whereas the wedge has zero positive-degree products and a free group. Tests
check these distinctions, identity-map cup naturality and file roundtrips in
both layouts, and independently reconstruct the local frontier pushout
without the original pair. The implemented native cup products are over F2;
fundamental groups are finite presentations with limited Tietze simplification,
not a general group-isomorphism decision procedure.

## API and compatibility

```python
Q = K.quotient(A)
print(Q.has_compact_storage)
print(Q.storage_statistics())
R = Q.with_compact_storage(False)
assert R.nbytes() - Q.nbytes() == 4 * len(Q)
assert R.with_compact_storage(True).has_compact_storage
```

Any valid legacy simplex-type tree can be converted with
`Q.with_compact_storage(True)`. The optional `has_flag_pair_certificate`
property preserves historical certification metadata: `False` means
unchecked, not a failed flagness test. New constructors do not compute this
certificate, and conversion does not change an existing certificate. Ordinary
cell access and native topology algorithms use derived dimensions directly. Reading
`Q.dims` explicitly creates a read-only NumPy array, so a caller retaining that
array spends the omitted 4N bytes in its Python view. Other array properties
do not implicitly create it.

Schema-1 and schema-2 QFT files remain readable. QFcore 1.3.2 writes schema 3,
which separates dimension omission from the historical flag-pair certificate,
or schema 4 when additional target compression is active. Loading preserves
the file's storage mode. Versions up to 1.2.0 cannot read schemas 3 and 4. See
[QFT_FORMAT.md](QFT_FORMAT.md).

## Reproduction

Run the correctness suite with `python -m pytest -q`. To inspect the current
native storage layouts and verify the ordered facets, run these examples
from the checkout after installing the package.

```bash
python examples/compact_quotient.py
python examples/additional_compression.py
```

## Historical measurements

Version 1.3.0 removed the construction-time flag check for dimension omission.
The archived 1.2.0 timings below include that check. Measure construction
separately on the version you use.

The historical 1.2.0 local run (CPython 3.13, macOS arm64, 21 repetitions)
measured the following native payloads with the optional word trie disabled. Necessary
dimension-range and vertex-image indexes are included; allocator overhead,
source archives and an explicitly requested Python dimension view are excluded.

| Input and collapsed subcomplex | Quotient cells | Explicit bytes | Compact bytes | Reduction |
| --- | ---: | ---: | ---: | ---: |
| 5,000-cycle, induced quarter-path | 7,502 | 330,128 | 300,120 | 9.09% |
| 40×40 triangulated grid, central induced patch | 7,041 | 328,412 | 300,248 | 8.58% |
| 9-simplex, induced 4-face | 993 | 68,324 | 64,352 | 5.81% |
| Nonflag 2-skeleton of a 4-simplex, edge | 23 | 1,152 | 1,152 | historical explicit fallback |

Against 1.1.0 on these three flag examples, construction medians increased from
3.44/4.46/1.17 ms to 6.20/7.14/2.02 ms, including the new exact certification.
Reading 256 individual cells decreased from roughly 0.48–0.52 ms to
0.28–0.29 ms because that release also avoids the former array-based Python
cell assembly. These are small local measurements, not universal performance
bounds. Both `compact=False` and automatic mode performed certification in
that 1.2.0 run. These measurements are retained as historical evidence; the
nonflag fallback no longer describes the current storage policy.
