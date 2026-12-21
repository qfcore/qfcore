# QFTREE04 binary format, schemas 1–4

A `.qft` file stores one QF-tree: a source-labelled quotient of a simplicial complex
by componentwise collapse. All integers are fixed-width little-endian; signed
integers use two's complement. The file consists only of the header, integer
vectors and a checksum described below. The implementation is in
`src/qfcore/qftree.hpp`, namespace `qfio`.

Each cell of the quotient is either a *genuine* cell, which comes from a simplex
of the original complex, or a *component point*, which replaces one connected
component of the collapsed subcomplex.

## Header (32 bytes)

| Offset | Type | Meaning |
|---:|---|---|
| 0 | 8 bytes | ASCII `QFTREE04` |
| 8 | uint32 | Schema version: 1 (legacy), 2 (written by 1.2.0), 3 (ordinary targets since 1.3.0) or 4 (additional target compression since 1.3.0) |
| 12 | uint32 | Feature flags: bit 0 word index, bit 1 source archive; schemas 2–4 also use bit 2 compact dimensions and bit 3 legacy flag-pair certification; schema 4 requires bit 4 additional target compression |
| 16 | uint64 | Number of simplices in the original source |
| 24 | int32 | Dimension of the original complex; -1 if it is empty |
| 28 | uint32 | Number of distinguished component points |

Files with any other feature bit set are rejected. Schema 1 permits only bits
0 and 1. Schema 2 requires the certification flag when compact storage is set.
Schema 3 makes those flags independent: compact storage is valid for every
valid simplex-type table. New constructors leave the certification flag unset;
an unset flag means unchecked. The dimension at offset 24 is that of the
original complex and can differ from the dimension of the
quotient.
Schema 4 permits bits 0–4 and requires bit 4 (value 16). Earlier schemas reject
that bit. Additional target compression is independent of dimension omission
and the legacy flag-pair certificate.

## Vectors, in this order

Every vector is stored as a uint64 element count followed by its fixed-width
elements, with no alignment padding.

| Vector | Type | Length / content |
|---|---|---|
| dims | int32 | Dimension of each quotient cell; zero elements when compact dimensions are enabled |
| source_ids | int64 | Original simplex index; -1 for a component point |
| supports | uint32 | Concatenated ordered original supports of genuine cells |
| support_off | int64 | Cell count + 1 offsets; empty support for component points |
| facets | uint32 | Ordered target IDs; schema 4 omits the marked constant targets |
| facet_off | int64 | Cell count + 1 logical facet offsets; empty for all zero-cells |
| component_vertices | uint32 | Concatenated sorted original vertices per component |
| component_off | int64 | Component count + 1 offsets |

In compact tables the dimension-vector length prefix is still stored,
but its payload is absent. A zero-length facet interval denotes a zero-cell;
an interval of length m > 0 denotes dimension m-1. This preserves every local
facet slot, including constant and repeated targets. The other vectors use the
same layout in schemas 1–3. A compact-dimension table with N cells saves 4N bytes
versus the corresponding explicit table of the same schema. Recovering the
dimension from arity also works for hollow cells and rank skips; it does not
require strict gradedness or a flag-pair certificate.

Schema 4 appends two vectors after `component_off`, before any source archive:

| Vector | Type | Content |
|---|---|---|
| facet_patterns | uint8 | Packed ranks of omitted-slot subsets, in cell order |
| facet_block_index | uint64 | Pairs of pattern bit offset and prior omitted-target count, before cells 64, 128, … |

The first block checkpoint is implicitly `(0, 0)`. There are
`floor((N-1)/64)` stored checkpoint pairs for `N > 0`, and none for an empty
table. The facet offsets still count every logical occurrence, so
`facet_off[-1]` may exceed the length of `facets`.

For arity `r < 3` no pattern bits are stored and all targets are explicit. For
`r >= 3`, the pattern uses `ceil(log2(1 + r + r*(r-1)/2))` bits. Rank 0 means
no omission, rank `1+i` omits slot `i`, and rank
`1+r+j*(j-1)/2+i` omits slots `i < j`. Each rank is written least-significant
bit first into a continuous stream, also using the low bit first within each
byte; unused final bits are zero. Ranks outside the stated possibilities are
invalid. Retained targets occur in their original order.

Each omitted slot must recover a component point through a retained genuine
facet. For omitted position `i`, choose a genuine position `j`; its target's
face at position `i` if `i < j`, or `i-1` otherwise, gives the component label.
The semisimplicial identities make the result independent of `j`. Recursive
decoding decreases dimension and ends at retained edge endpoints. The reader
validates the patterns, checkpoints, decoded targets and ordinary face
identities without requiring the original simplicial pair.

Construction requests this mode only after checking that `A` is flag, and
selects it only if the omitted target payload exceeds pattern bytes,
checkpoint bytes and the two additional 8-byte vector-length fields.
Flagness of the ambient complex is not required. A schema-4 file describes
the resulting presentation, not a retained certificate of the discarded `A`.

The legacy certification flag records the construction-time exact check of the
construction pair: `(K,A)` for a global tree, `(C,A)` for a local closed-star
tree. The source count, source dimension and provenance IDs of a local tree
still refer to global `K`; they need not be the inventory or dimension of `C`.
The flag is not a claim that this global source is flag. Local constructors do
not retain a source archive. A roundtrip preserves the local mode
and certificate, but the format does not encode a separate certificate-scope
tag or the untouched simplicial part of a hybrid quotient.

Since 1.3.0, constructors have stopped issuing legacy flag-pair certificates. An
existing true certificate is retained when loading or changing storage layout.
The opt-in check of `A` for additional compression does not assert the legacy
flag-pair certificate.
Without a retained source archive the construction pair cannot be independently
rechecked on load; local structural validation still applies. The checksum does
not authenticate this flag. With an archive the actual archived pair is
rechecked when the certificate is claimed. Legacy schema-1 files load as
explicit tables without a retained flag-pair certification.

If feature bit 1 is set, append:

| Vector | Type | Content |
|---|---|---|
| original_verts | uint32 | Concatenated source simplex supports |
| original_off | int64 | Source simplex count + 1 offsets |
| original_mask | uint8 | One 0/1 membership flag in cumulative A per source simplex |

With the source archive, the complete original pair (K, A) can be
reconstructed. Without it, the file still describes the quotient completely,
including the original supports of the surviving cells, but the simplices that
were collapsed are lost.

## Footer

Append the uint64 FNV-1a hash of every preceding byte. Offset basis is
14695981039346656037, multiplier 1099511628211, arithmetic modulo 2^64. The footer
itself is not hashed. No trailing bytes are permitted.

The checksum detects accidental corruption. It is not a cryptographic hash:
anyone who edits a file can recompute it. The reader also validates lengths,
IDs, dimensions, supports, constant faces and the codimension-two face
identities, but it has not been hardened against deliberately malformed input.
Do not load `.qft` files from untrusted sources.

## Reconstruction and determinism

Dimension ranges, images of the original vertices and the word trie are
rebuilt from the stored topology on load. The word-index flag decides whether
the trie is rebuilt, unless `QFTree.load` overrides it. Genuine cells with the
same word go into the same trie bucket and are not merged. Cell IDs, including
those of component points, are the same after loading. The in-memory layout of
the trie is not part of the file format.

Saving, loading and saving again with the same options produces identical
bytes in schema 3 or 4, according to whether additional compression is active.
Loading a schema-1 or schema-2 file and saving it upgrades it to schema 3
without changing its dimension-storage mode. Version 1.2.0 and older readers
cannot read schemas 3 or 4. The format does not store filtration values, chain complexes or ranks,
`QFMap` objects, permutation data or point coordinates. An F₂ chain
object cannot be converted into a QF-tree, because the attaching data is lost
when a complex is reduced to its chain complex.

## Reader limits and writing

By default `QFTree.load` accepts at most 10,000,000 cells and 2 GiB of file
data; both limits are parameters. The cell limit also applies to the source
archive. Cell IDs are uint32. Peak memory during loading can exceed the file
size, because validation and trie reconstruction allocate extra storage.

`QFTree.save` writes a temporary file in the target directory and atomically
renames it. The parent directory must exist. The file is not fsynced, so a
power failure right after saving can still lose it. The C++ function
`qf::save_qftree` writes directly to the given path and assumes that the table
is valid; tables created from Python always are, since they cannot be modified
from Python.
