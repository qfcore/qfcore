# Changelog

## 1.3.2

- Consolidate the existing algorithms in a single Python package.
  Import the complete public API from `qfcore`. This includes `EditableQF`,
  `OrbitSpace`, `orbit_space`, cellular maps, cohomology, zigzags, gluing,
  group presentations and induced homology maps.
- **Import migration required.** The `qfnext` and `qfops` import packages have been
  retired without aliases. Update imports using the [migration guide](docs/API.md#upgrading-from-130).
  Restart running Python kernels after upgrading. Migrate any pickles that
  reference the retired modules before switching environments. Install
  pytest explicitly for development. The former test extra is retired.
- Reject invalid ranks and presentation letters, including the zero letter
  that previously selected the inverse of the last generator.
- Normalize integer word letters before inversion, reduction and substitution.
  This avoids NumPy wraparound and rejects lossy conversions of invalid letters.
- Reject noninteger simplex labels instead of merging them by conversion.
  Preserve the first item of an iterator passed to a subdivided orbit lookup.
- Respect NumPy boolean scalars for orbit subdivision and reject numeric or
  array arguments. Clarify the degree padding of editable homology results,
  orbit lookup snapshots, editable access and incidence semantics.
- Add CPython 3.15 to the Intel and Apple Silicon macOS and both Linux
  wheel targets. Check all 24 wheels and the source archive before release.
- Check that wheel filenames and embedded compatibility tags agree.
- Keep the native implementations private inside `qfcore`. The QFT and QFE
  file formats and the ordered attachment conventions are unchanged.

## 1.3.0

- Add `additional_compression=False` to `quotient`, `local_quotient` and
  `to_qf_tree`. The default avoids flag recognition and the extra encoding pass.
- With `True`, verify the collapsed subcomplex is flag and encode recoverable
  constant facet targets. A nonflag subcomplex emits a warning and resets the
  option to `False`; quotient construction proceeds normally.
- Keep the ordinary target layout when the encoded targets plus metadata do
  not save space. Report the active mode, omitted targets and exact payload
  accounting. Explicit logical target exports are accounted for separately.
- Preserve the full ordered attaching presentation, including repeated targets
  and every local slot. Additional compression trades facet access time for
  memory; general arity-derived dimensions remain the independent default.
- Save compressed trees as QFT schema 4; ordinary trees still use schema 3.
  Read all four schemas. Editable import and subsequent collapse decode the
  targets into the existing ordinary editable/rebuilt representation.
- Add native compression regressions, reproducible native measurements and a
  mathematical appendix describing the encoding, recovery and storage bounds.

## 1.2.1 — prepared locally

- Default to dimension-free storage for every supported simplex-type QF table,
  including nonflag, dimension-capped, local and repeated quotients. Flag
  certification is no longer required or performed to choose a storage layout.
- Preserve compact/explicit choice through subsequent collapses. Keep all
  ordered facet occurrences, including repeated and constant targets.
- Remove redundant dimension and kind scalars from editable native records.
  Simplex dimension comes from arity; polygonal cells remain dimension two,
  with their type encoded by the existing basepoint field. Orbit outputs
  and successive editable quotients use this layout automatically.
- Write QFT schema 3 while reading schemas 1 and 2; write compact QFE version 2
  while reading version 1. `EditableQF.save(compact=False)` writes version 1
  for older readers. Old QFT readers need upgrading for schema 3 files.
- Add exact-record, legacy-file, dimension-skip and repeated-quotient tests,
  with homology, induced maps, fundamental groups, cup products and orbit tests.
- Add experimental strict-grading byte codecs and measured comparisons against
  both raw and generically packed target IDs. These are repository experiments;
  they do not change the runtime storage format or its access complexity.


## 1.2.0 - 2026-10-09

- Use compact native storage by default for verified flag-by-flag quotients.
  Both actual source complexes are checked; a capped clique complex is not
  assumed flag. Other quotients retain the explicit representation.
- Omit the native dimension array in compact QF-trees. Dimensions are derived
  in constant time from the ordered facet offsets, saving four bytes per cell
  in the native topology payload. All attaching occurrences, component targets
  and source provenance remain available.
- Add `compact=None/True/False`, `has_compact_storage`, representation
  conversion and detailed storage statistics. The public `dims` array is
  materialized only when explicitly requested on a compact tree.
- Extend the same storage option to local quotients, certifying the actual
  closed-star pair `(C,A)` independently of global flagness. Preserve the
  source-free frontier pushout and avoid materializing local dimensions in its
  homology and logical storage queries.
- Write versioned schema-2 QFT files while continuing to read schema-1 files.
- Preserve the editable, orbit-space, homology, cup-product and zigzag APIs;
  adapt the editable importer to derived dimensions.
- Add compact/explicit equivalence, exact flag-detection, malformed-file,
  legacy-file and native-memory regression tests. Check ordered attachments,
  fundamental-group presentations, nontrivial cup products, map naturality and
  independently reconstructed source-free local pushouts.

The storage bound is still linear for bounded dimension and controlled
provenance. This is a constant-factor reduction. Higher collapsed-component
targets are kept explicitly: an equally wide sentinel would save no bytes.

## 1.1.0 - 2026-10-06

Based on the published 1.0.0 package, with the newer reproducibility material
from the supplied 0.7.4 working repository and fixes from its September 29 audit.
The working archive's version label does not determine its chronological order.

- Reject foreign and stale `Subcomplex` objects in `orbit_space`, using the
  existing native snapshot ownership check before reading the mask.
- Enforce `max_simplices` during face closure and before subdivision expansion;
  validate its type and range before consuming input.
- Add regression tests for both API defects.
- Add the Skeleton-Blocker comparison and historical measurements to the Git
  repository. Its runner now requires an explicit task manifest, fails on
  missing/duplicate/inconsistent results, checks safe operation outcomes, retries
  failures, verifies resume provenance, and writes results atomically.
- Record raw repetition timings and independently measured homology totals.
  Historical sums of stage medians retain an explicit proxy label.
- Add native controls for non-full, nonflag and disconnected subcomplexes;
  store arbitrary subcomplex membership explicitly in the pair comparator.
- Support the standalone benchmark's heap measurements on macOS as well as
  glibc Linux, and identify the allocator measurement in its output.
- Add the independent 7,413-pair homology oracle, preprint example/census scripts,
  closed-star tools, audit disposition and reproducibility CI.

The three-package core wheel layout and NumPy-only runtime dependency of 1.0.0
are retained. Benchmark scripts, raw data and their additional GUDHI headers
are repository materials; they are not installed by the core wheel.

## 1.0.0 - 2026-09-29

Published baseline for this update: core packages `qfcore`, `qfnext` and
`qfops`, three C++ extensions, core-only distributions and release CI.
